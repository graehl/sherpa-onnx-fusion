#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

use std::os::raw::c_char;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct OfflinePresentationConfig {
    pub config_path: *const c_char,
    pub num_threads: i32,
    pub provider: *const c_char,
    pub debug: i32,
}

#[repr(C)]
pub struct OfflinePresentation {
    _private: [u8; 0],
}

extern "C" {
    pub fn SherpaOnnxCreateOfflinePresentation(
        config: *const OfflinePresentationConfig,
    ) -> *const OfflinePresentation;

    pub fn SherpaOnnxDestroyOfflinePresentation(pres: *const OfflinePresentation);

    pub fn SherpaOnnxOfflinePresentationPresent(
        pres: *const OfflinePresentation,
        text: *const c_char,
    ) -> *const c_char;

    pub fn SherpaOnnxOfflinePresentationFreeText(text: *const c_char);
}
