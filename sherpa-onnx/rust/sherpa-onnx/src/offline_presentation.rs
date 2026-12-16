//! Declarative post-ASR transcript presentation restoration.
//!
//! Applies a declarative JSON pipeline (`present.json`: Unicode NFC, whitespace
//! normalization, script/spelling rewrites, transcript style gating, and an
//! optional ONNX token classifier for casing and punctuation) to raw ASR text.

use crate::utils::to_c_ptr;
use serde::{Deserialize, Serialize};
use sherpa_onnx_sys as sys;
use std::ffi::{CStr, CString};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Configuration for [`OfflinePresentation`].
pub struct OfflinePresentationConfig {
    pub config_path: Option<String>,
    pub num_threads: i32,
    pub provider: Option<String>,
    pub debug: bool,
}

impl Default for OfflinePresentationConfig {
    fn default() -> Self {
        Self {
            config_path: None,
            num_threads: 1,
            provider: Some("cpu".to_string()),
            debug: false,
        }
    }
}

impl OfflinePresentationConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflinePresentationConfig {
        sys::OfflinePresentationConfig {
            config_path: to_c_ptr(&self.config_path, cstrings),
            num_threads: self.num_threads,
            provider: to_c_ptr(&self.provider, cstrings),
            debug: self.debug as i32,
        }
    }
}

/// Declarative post-ASR transcript presentation restorer.
pub struct OfflinePresentation {
    ptr: *const sys::OfflinePresentation,
}

// SAFETY: The sherpa-onnx C library is thread-safe for concurrent Present calls
// on an initialized OfflinePresentation instance.
unsafe impl Send for OfflinePresentation {}
unsafe impl Sync for OfflinePresentation {}

impl OfflinePresentation {
    /// Create an offline presentation restorer from [`OfflinePresentationConfig`].
    pub fn create(config: &OfflinePresentationConfig) -> Option<Self> {
        let mut cstrings = Vec::new();
        let sys_config = config.to_sys(&mut cstrings);
        let ptr = unsafe { sys::SherpaOnnxCreateOfflinePresentation(&sys_config) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    /// Format raw transcript `text` into presentation-restored display text.
    pub fn present(&self, text: &str) -> Option<String> {
        let text = CString::new(text).ok()?;
        unsafe {
            let p = sys::SherpaOnnxOfflinePresentationPresent(self.ptr, text.as_ptr());
            if p.is_null() {
                return None;
            }
            let ans = CStr::from_ptr(p).to_string_lossy().into_owned();
            sys::SherpaOnnxOfflinePresentationFreeText(p);
            Some(ans)
        }
    }
}

impl Drop for OfflinePresentation {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                sys::SherpaOnnxDestroyOfflinePresentation(self.ptr);
            }
        }
    }
}
