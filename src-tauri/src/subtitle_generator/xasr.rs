//! Experimental local X-ASR backend built on sherpa-onnx's zipformer transducer.
//!
//! Hotwords only take effect when all of these hold: `modified_beam_search`
//! decoding, the `bpe` modeling unit, and a two-column `vocab.txt`
//! (token + score) next to the model. A plain `bpe.model` is not accepted by
//! `bpe_vocab`; it has to be exported first.

use std::io::Write;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig};

use crate::{
    progress::progress_reporter::ProgressReporterTrait,
    subtitle_generator::{GenerateResult, SubtitleGeneratorType},
};

use super::SubtitleGenerator;

const SUBTITLE_MAX_CHARS: usize = 15;
const HOTWORDS_SCORE: f32 = 1.5;
const MAX_ACTIVE_PATHS: i32 = 4;
const NUM_THREADS: i32 = 4;
const EXPECTED_SAMPLE_RATE: i32 = 16_000;
const FALLBACK_TOKEN_SECONDS: f32 = 0.2;

pub struct XAsr {
    recognizer: OfflineRecognizer,
    // Kept alive so the hotwords file outlives the recognizer that read it.
    _hotwords_file: Option<tempfile::NamedTempFile>,
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn file_name_matches(path: &Path, keyword: &str) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".onnx") && name.contains(keyword))
}

fn is_int8(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.contains("int8"))
}

fn find_model_file(dir: &Path, keyword: &str, prefer_int8: bool) -> Option<PathBuf> {
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && file_name_matches(path, keyword))
        .collect();
    matches.sort();
    let preferred = matches
        .iter()
        .find(|path| is_int8(path) == prefer_int8)
        .cloned();
    preferred.or_else(|| matches.into_iter().next())
}

fn required_model_file(dir: &Path, keyword: &str, prefer_int8: bool) -> Result<PathBuf, String> {
    find_model_file(dir, keyword, prefer_int8)
        .ok_or_else(|| format!("X-ASR 模型目录缺少 {keyword}*.onnx：{}", dir.display()))
}

pub fn new(model_dir: &Path, hotwords: &[String]) -> Result<XAsr, String> {
    if !model_dir.is_dir() {
        return Err(format!("X-ASR 模型目录不存在：{}", model_dir.display()));
    }
    let encoder = required_model_file(model_dir, "encoder", true)?;
    let decoder = required_model_file(model_dir, "decoder", false)?;
    let joiner = required_model_file(model_dir, "joiner", true)?;
    let tokens = model_dir.join("tokens.txt");
    if !tokens.is_file() {
        return Err(format!(
            "X-ASR 模型目录缺少 tokens.txt：{}",
            model_dir.display()
        ));
    }

    let mut config = OfflineRecognizerConfig::default();
    config.model_config.transducer = OfflineTransducerModelConfig {
        encoder: Some(path_string(&encoder)),
        decoder: Some(path_string(&decoder)),
        joiner: Some(path_string(&joiner)),
    };
    config.model_config.tokens = Some(path_string(&tokens));
    config.model_config.num_threads = NUM_THREADS;
    config.model_config.provider = Some("cpu".to_string());

    let words: Vec<&str> = hotwords
        .iter()
        .map(|word| word.trim())
        .filter(|word| !word.is_empty())
        .collect();
    let vocab = model_dir.join("vocab.txt");
    let mut hotwords_file = None;
    if words.is_empty() {
        config.decoding_method = Some("greedy_search".to_string());
    } else if !vocab.is_file() {
        log::warn!(
            "X-ASR 热词需要两列格式的 vocab.txt，当前目录缺失，已忽略热词：{}",
            model_dir.display()
        );
        config.decoding_method = Some("greedy_search".to_string());
    } else {
        let mut file = tempfile::NamedTempFile::new()
            .map_err(|error| format!("Failed to create hotwords file: {error}"))?;
        for word in &words {
            writeln!(file, "{word}")
                .map_err(|error| format!("Failed to write hotwords: {error}"))?;
        }
        file.flush()
            .map_err(|error| format!("Failed to flush hotwords: {error}"))?;
        config.model_config.modeling_unit = Some("bpe".to_string());
        config.model_config.bpe_vocab = Some(path_string(&vocab));
        config.decoding_method = Some("modified_beam_search".to_string());
        config.max_active_paths = MAX_ACTIVE_PATHS;
        config.hotwords_file = Some(path_string(file.path()));
        config.hotwords_score = HOTWORDS_SCORE;
        hotwords_file = Some(file);
    }

    let recognizer = OfflineRecognizer::create(&config)
        .ok_or_else(|| "Failed to create X-ASR recognizer".to_string())?;
    Ok(XAsr {
        recognizer,
        _hotwords_file: hotwords_file,
    })
}

fn time_from_millis(total_ms: u64) -> srtparse::Time {
    srtparse::Time {
        hours: total_ms / 3_600_000,
        minutes: total_ms % 3_600_000 / 60_000,
        seconds: total_ms % 60_000 / 1000,
        milliseconds: total_ms % 1000,
    }
}

fn build_item(pos: usize, start_ms: u64, end_ms: u64, text: &str) -> srtparse::Item {
    srtparse::Item {
        pos,
        start_time: time_from_millis(start_ms),
        end_time: time_from_millis(end_ms),
        text: text.to_string(),
    }
}

/// Build subtitle lines from token timestamps so line boundaries follow speech.
fn items_from_result(
    result: &sherpa_onnx::OfflineRecognizerResult,
    fallback_duration_ms: u64,
) -> Vec<srtparse::Item> {
    let tokens = &result.tokens;
    let timestamps = result.timestamps.as_deref().unwrap_or(&[]);
    let durations = result.durations.as_deref().unwrap_or(&[]);
    if tokens.is_empty() || timestamps.len() != tokens.len() {
        let text = result.text.trim();
        if text.is_empty() {
            return Vec::new();
        }
        return vec![build_item(1, 0, fallback_duration_ms.max(1), text)];
    }

    let mut items: Vec<srtparse::Item> = Vec::new();
    let mut line = String::new();
    let mut line_start_ms: Option<u64> = None;
    let mut line_end_ms = 0_u64;
    for (index, token) in tokens.iter().enumerate() {
        let piece = token.trim_start_matches('\u{2581}').trim();
        if piece.is_empty() {
            continue;
        }
        let start = timestamps.get(index).copied().unwrap_or_default().max(0.0);
        let end = durations
            .get(index)
            .map(|duration| start + *duration)
            .unwrap_or(start + FALLBACK_TOKEN_SECONDS)
            .max(start);
        let start_ms = (start * 1000.0) as u64;
        let end_ms = (end * 1000.0) as u64;
        if !line.is_empty() && line.chars().count() + piece.chars().count() > SUBTITLE_MAX_CHARS {
            let from = line_start_ms.unwrap_or(start_ms);
            items.push(build_item(
                items.len() + 1,
                from,
                line_end_ms.max(from + 1),
                &line,
            ));
            line.clear();
            line_start_ms = None;
        }
        if line_start_ms.is_none() {
            line_start_ms = Some(start_ms);
        }
        line.push_str(piece);
        line_end_ms = end_ms;
    }
    if !line.is_empty() {
        let from = line_start_ms.unwrap_or(0);
        items.push(build_item(
            items.len() + 1,
            from,
            line_end_ms.max(from + 1),
            &line,
        ));
    }
    items
}

impl XAsr {
    pub fn transcribe_samples(
        &self,
        samples: &[f32],
        sample_rate: i32,
    ) -> Result<Vec<srtparse::Item>, String> {
        if sample_rate != EXPECTED_SAMPLE_RATE {
            return Err(format!(
                "X-ASR expects 16000 Hz audio, got {sample_rate} Hz"
            ));
        }
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(sample_rate, samples);
        self.recognizer.decode(&stream);
        let result = stream
            .get_result()
            .ok_or_else(|| "X-ASR 未返回识别结果".to_string())?;
        let duration_ms = (samples.len() as u64 * 1000) / sample_rate.max(1) as u64;
        Ok(items_from_result(&result, duration_ms))
    }
}

#[async_trait]
impl SubtitleGenerator for XAsr {
    async fn generate_subtitle(
        &self,
        reporter: Option<&(impl ProgressReporterTrait + 'static)>,
        audio_path: &Path,
        _language_hint: &str,
    ) -> Result<GenerateResult, String> {
        if let Some(reporter) = reporter {
            reporter.update("读取音频中").await;
        }
        let path = path_string(audio_path);
        // `sherpa_onnx::Wave` holds a raw pointer and is not `Send`, so read the
        // samples into owned buffers before the next await point.
        let (samples, sample_rate) = {
            let wave = sherpa_onnx::Wave::read(&path)
                .ok_or_else(|| format!("Failed to read audio: {}", audio_path.display()))?;
            (wave.samples().to_vec(), wave.sample_rate())
        };
        if let Some(reporter) = reporter {
            reporter.update("生成字幕中").await;
        }
        let subtitle_content = self.transcribe_samples(&samples, sample_rate)?;
        Ok(GenerateResult {
            generator_type: SubtitleGeneratorType::XAsr,
            subtitle_id: String::new(),
            subtitle_content,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_from_millis_splits_units() {
        let time = time_from_millis(3_723_456);
        assert_eq!(time.hours, 1);
        assert_eq!(time.minutes, 2);
        assert_eq!(time.seconds, 3);
        assert_eq!(time.milliseconds, 456);
    }

    #[test]
    fn items_from_result_falls_back_without_timestamps() {
        let result = sherpa_onnx::OfflineRecognizerResult {
            text: "没有时间戳".to_string(),
            tokens: vec!["没有".to_string(), "时间戳".to_string()],
            timestamps: None,
            durations: None,
        };
        let items = items_from_result(&result, 2_000);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "没有时间戳");
        assert_eq!(items[0].end_time.milliseconds, 0);
        assert_eq!(items[0].end_time.seconds, 2);
    }

    #[test]
    fn items_from_result_splits_on_token_timestamps() {
        let result = sherpa_onnx::OfflineRecognizerResult {
            text: "一二三四五六七八九十一二三四五".to_string(),
            tokens: vec!["一".to_string(); 15],
            timestamps: Some((0..15).map(|index| index as f32 * 0.2).collect()),
            durations: Some(vec![0.2; 15]),
        };
        let items = items_from_result(&result, 3_000);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text.chars().count(), 15);
        assert_eq!(items[0].pos, 1);
    }

    #[test]
    fn items_from_result_skips_empty_text() {
        let result = sherpa_onnx::OfflineRecognizerResult {
            text: "  ".to_string(),
            tokens: Vec::new(),
            timestamps: None,
            durations: None,
        };
        assert!(items_from_result(&result, 1_000).is_empty());
    }
}
