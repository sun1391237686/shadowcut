//! GUI-only helper for clearing WebView2's persisted blob storage.
//!
//! Frontend code creates object URLs for avatars and covers. WebView2 keeps
//! those blobs under `EBWebView/Default/blob_storage` across restarts, so a
//! long-running installation can accumulate several gigabytes. The app can
//! safely drop that directory: the images are re-fetched on the next render.

use serde::Serialize;
use std::fs;
use std::path::Path;
use tauri::Manager;

#[derive(Debug, Serialize)]
pub struct WebviewCacheClearResult {
    pub removed_files: usize,
    pub removed_bytes: u64,
    pub failed: usize,
}

fn measure(path: &Path, files: &mut usize, bytes: &mut u64) {
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.is_dir() {
            measure(&path, files, bytes);
        } else {
            *files += 1;
            *bytes += metadata.len();
        }
    }
}

/// Removes the WebView2 blob cache for this app. Files still held open by the
/// renderer are reported in `failed` instead of aborting the whole cleanup.
#[cfg_attr(feature = "gui", tauri::command)]
pub fn clear_webview_blob_cache(app: tauri::AppHandle) -> Result<WebviewCacheClearResult, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|error| error.to_string())?;
    let dir = base.join("EBWebView").join("Default").join("blob_storage");
    let mut result = WebviewCacheClearResult {
        removed_files: 0,
        removed_bytes: 0,
        failed: 0,
    };
    if !dir.exists() {
        return Ok(result);
    }
    let entries = fs::read_dir(&dir).map_err(|error| error.to_string())?;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => {
                result.failed += 1;
                continue;
            }
        };
        let path = entry.path();
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(_) => {
                result.failed += 1;
                continue;
            }
        };
        let mut files = 0;
        let mut bytes = 0;
        if metadata.is_dir() {
            measure(&path, &mut files, &mut bytes);
            if fs::remove_dir_all(&path).is_err() {
                result.failed += 1;
                continue;
            }
        } else {
            files = 1;
            bytes = metadata.len();
            if fs::remove_file(&path).is_err() {
                result.failed += 1;
                continue;
            }
        }
        result.removed_files += files;
        result.removed_bytes += bytes;
    }
    Ok(result)
}
