#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

use std::os::raw::c_char;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineMadladModelConfig {
    pub encoder: *const c_char,
    pub decoder: *const c_char,
    pub tokenizer: *const c_char,
    pub max_new_tokens: i32,
    pub second_token_cross: *const c_char,
    pub disable_draft: i32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineGemmaMtModelConfig {
    pub model: *const c_char,
    pub litert_lm_lib: *const c_char,
    pub backend: *const c_char,
    pub dispatch_dir: *const c_char,
    pub max_num_tokens: i32,
    pub max_new_tokens: i32,
    pub top_k: i32,
    pub top_p: f32,
    pub temperature: f32,
    pub enable_thinking: i32,
    pub prompt_template: *const c_char,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineTranslatorModelConfig {
    pub madlad: OfflineMadladModelConfig,
    pub gemma: OfflineGemmaMtModelConfig,
    pub num_threads: i32,
    pub debug: i32,
    pub provider: *const c_char,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflineTranslatorConfig {
    pub model: OfflineTranslatorModelConfig,
}

#[repr(C)]
pub struct OfflineTranslator {
    _private: [u8; 0],
}

extern "C" {
    pub fn SherpaOnnxCreateOfflineTranslator(
        config: *const OfflineTranslatorConfig,
    ) -> *const OfflineTranslator;

    pub fn SherpaOnnxDestroyOfflineTranslator(translator: *const OfflineTranslator);

    pub fn SherpaOnnxOfflineTranslatorTranslate(
        translator: *const OfflineTranslator,
        text: *const c_char,
        src_lang: *const c_char,
        tgt_lang: *const c_char,
    ) -> *const c_char;

    pub fn SherpaOnnxOfflineTranslatorFreeText(text: *const c_char);
}
