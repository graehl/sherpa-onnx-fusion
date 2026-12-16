//! Offline machine translation (MADLAD-400 ONNX and Gemma 4 LiteRT-LM).
//!
//! Supports both stock MADLAD-400 ONNX exports (`Main69` v3) and
//! decoder-conditioned (`tgt_lang_cond`) CPT exports via auto-detected
//! `tgt_lang_id` input + ONNX metadata, as well as Gemma 4 E2B/E4B `.litertlm`
//! bundles via dynamically loaded `liblitert-lm.so`.

use crate::utils::to_c_ptr;
use serde::{Deserialize, Serialize};
use sherpa_onnx_sys as sys;
use std::ffi::{CStr, CString};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Configuration for a MADLAD-400 ONNX translation model.
pub struct OfflineMadladModelConfig {
    pub encoder: Option<String>,
    pub decoder: Option<String>,
    pub tokenizer: Option<String>,
    pub max_new_tokens: i32,
    pub second_token_cross: Option<String>,
    pub use_draft: bool,
}

impl Default for OfflineMadladModelConfig {
    fn default() -> Self {
        Self {
            encoder: None,
            decoder: None,
            tokenizer: None,
            max_new_tokens: 256,
            second_token_cross: None,
            use_draft: true,
        }
    }
}

impl OfflineMadladModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflineMadladModelConfig {
        sys::OfflineMadladModelConfig {
            encoder: to_c_ptr(&self.encoder, cstrings),
            decoder: to_c_ptr(&self.decoder, cstrings),
            tokenizer: to_c_ptr(&self.tokenizer, cstrings),
            max_new_tokens: self.max_new_tokens,
            second_token_cross: to_c_ptr(&self.second_token_cross, cstrings),
            disable_draft: if self.use_draft { 0 } else { 1 },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Configuration for a Gemma 4 E2B/E4B LiteRT-LM translation model.
pub struct OfflineGemmaMtModelConfig {
    pub model: Option<String>,
    pub litert_lm_lib: Option<String>,
    pub backend: Option<String>,
    pub dispatch_dir: Option<String>,
    pub max_num_tokens: i32,
    pub max_new_tokens: i32,
    pub top_k: i32,
    pub top_p: f32,
    pub temperature: f32,
    pub enable_thinking: bool,
    pub prompt_template: Option<String>,
}

impl Default for OfflineGemmaMtModelConfig {
    fn default() -> Self {
        Self {
            model: None,
            litert_lm_lib: None,
            backend: Some("cpu".to_string()),
            dispatch_dir: None,
            max_num_tokens: 1024,
            max_new_tokens: 256,
            top_k: 1,
            top_p: 0.95,
            temperature: 0.0,
            enable_thinking: false,
            prompt_template: None,
        }
    }
}

impl OfflineGemmaMtModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflineGemmaMtModelConfig {
        sys::OfflineGemmaMtModelConfig {
            model: to_c_ptr(&self.model, cstrings),
            litert_lm_lib: to_c_ptr(&self.litert_lm_lib, cstrings),
            backend: to_c_ptr(&self.backend, cstrings),
            dispatch_dir: to_c_ptr(&self.dispatch_dir, cstrings),
            max_num_tokens: self.max_num_tokens,
            max_new_tokens: self.max_new_tokens,
            top_k: self.top_k,
            top_p: self.top_p,
            temperature: self.temperature,
            enable_thinking: self.enable_thinking as i32,
            prompt_template: to_c_ptr(&self.prompt_template, cstrings),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
/// Model configuration for offline machine translation.
pub struct OfflineTranslatorModelConfig {
    pub madlad: OfflineMadladModelConfig,
    pub gemma: OfflineGemmaMtModelConfig,
    pub num_threads: i32,
    pub debug: bool,
    pub provider: Option<String>,
}

impl Default for OfflineTranslatorModelConfig {
    fn default() -> Self {
        Self {
            madlad: OfflineMadladModelConfig::default(),
            gemma: OfflineGemmaMtModelConfig::default(),
            num_threads: 4,
            debug: false,
            provider: Some("cpu".to_string()),
        }
    }
}

impl OfflineTranslatorModelConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflineTranslatorModelConfig {
        sys::OfflineTranslatorModelConfig {
            madlad: self
                .madlad
                .to_sys(cstrings),
            gemma: self
                .gemma
                .to_sys(cstrings),
            num_threads: self.num_threads,
            debug: self.debug as i32,
            provider: to_c_ptr(&self.provider, cstrings),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
/// Top-level configuration for [`OfflineTranslator`].
pub struct OfflineTranslatorConfig {
    pub model: OfflineTranslatorModelConfig,
}

impl OfflineTranslatorConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::OfflineTranslatorConfig {
        sys::OfflineTranslatorConfig {
            model: self
                .model
                .to_sys(cstrings),
        }
    }
}

/// Offline machine translator.
pub struct OfflineTranslator {
    ptr: *const sys::OfflineTranslator,
}

// SAFETY: The underlying C++ implementation serializes inference calls with a mutex.
unsafe impl Send for OfflineTranslator {}
unsafe impl Sync for OfflineTranslator {}

impl OfflineTranslator {
    /// Create an offline translator from [`OfflineTranslatorConfig`].
    pub fn create(config: &OfflineTranslatorConfig) -> Option<Self> {
        let mut cstrings = Vec::new();
        let sys_config = config.to_sys(&mut cstrings);
        let ptr = unsafe { sys::SherpaOnnxCreateOfflineTranslator(&sys_config) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    /// Translate `text` from `src_lang` (optional for MADLAD) to `tgt_lang`.
    pub fn translate(&self, text: &str, src_lang: &str, tgt_lang: &str) -> Option<String> {
        let text = CString::new(text).ok()?;
        let src_lang = CString::new(src_lang).ok()?;
        let tgt_lang = CString::new(tgt_lang).ok()?;

        unsafe {
            let p = sys::SherpaOnnxOfflineTranslatorTranslate(
                self.ptr,
                text.as_ptr(),
                src_lang.as_ptr(),
                tgt_lang.as_ptr(),
            );
            if p.is_null() {
                return None;
            }
            let ans = CStr::from_ptr(p)
                .to_string_lossy()
                .into_owned();
            sys::SherpaOnnxOfflineTranslatorFreeText(p);
            Some(ans)
        }
    }
}

impl Drop for OfflineTranslator {
    fn drop(&mut self) {
        unsafe {
            if !self
                .ptr
                .is_null()
            {
                sys::SherpaOnnxDestroyOfflineTranslator(self.ptr);
            }
        }
    }
}
