//! Scorers, such as language models, fused into `prefix_beam_search`.
//!
//! Set [`FusionConfig`] as the `fusion` field of an offline or online
//! recognizer config and choose `decoding_method = "prefix_beam_search"`.
//!
//! ```no_run
//! use sherpa_onnx::{OfflineRecognizerConfig, ScorerConfig};
//!
//! let mut config = OfflineRecognizerConfig::default();
//! config.decoding_method = Some("prefix_beam_search".into());
//! config.fusion.scorers.push(ScorerConfig {
//!     r#type: Some("kenlm".into()),
//!     model: Some("./lm.bin".into()),
//!     weight: 0.6,
//!     ..Default::default()
//! });
//! ```

use crate::utils::to_c_ptr;
use serde::{Deserialize, Serialize};
use sherpa_onnx_sys as sys;
use std::ffi::CString;

#[derive(Clone, Debug, Serialize, Deserialize)]
/// One scorer, such as a language model, fused into `prefix_beam_search`.
///
/// [`Default`] gives the real defaults, and every numeric field is passed
/// as given: a 0 means 0. A `None` string takes the core default.
pub struct ScorerConfig {
    /// Registered scorer type: `kenlm` or `onnx-rnn`.
    pub r#type: Option<String>,
    /// Path to the scorer's model.
    pub model: Option<String>,
    /// What the scorer reads: `char` or `token`.
    pub unit: Option<String>,
    /// The scorer's word-boundary unit for character scorers.
    pub space: Option<String>,
    /// Threads for the scorer's own model.
    pub num_threads: i32,
    /// Execution provider for the scorer's model.
    pub provider: Option<String>,
    /// Search weight of the scorer's log score.
    pub weight: f32,
    /// JSON object of type-specific options.
    pub extra: Option<String>,
    /// Apply the scorer only to the hypotheses that survive the search, as
    /// n-best rescoring does, instead of during the search.
    pub rescore: bool,
    /// When the scorer is destroyed, log what it measured of its own work
    /// and memory (`onnx-rnn`: its widest model step and peak memory).
    pub stats: bool,
}

impl Default for ScorerConfig {
    fn default() -> Self {
        Self {
            r#type: None,
            model: None,
            unit: Some("char".into()),
            space: Some("▁".into()),
            num_threads: 1,
            provider: Some("cpu".into()),
            weight: 1.0,
            extra: Some("{}".into()),
            rescore: false,
            stats: true,
        }
    }
}

impl ScorerConfig {
    fn to_sys(&self, cstrings: &mut Vec<CString>) -> sys::ScorerConfig {
        sys::ScorerConfig {
            type_: to_c_ptr(&self.r#type, cstrings),
            model: to_c_ptr(&self.model, cstrings),
            unit: to_c_ptr(&self.unit, cstrings),
            space: to_c_ptr(&self.space, cstrings),
            num_threads: self.num_threads,
            provider: to_c_ptr(&self.provider, cstrings),
            weight: self.weight,
            extra: to_c_ptr(&self.extra, cstrings),
            rescore: self.rescore as i32,
            stats: self.stats as i32,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Scorers and search settings for `prefix_beam_search`.
///
/// The default searches with no scorer. Every numeric field, here and in
/// `scorers`, is passed as given: a 0 means 0. A `None` string takes the
/// core default.
pub struct FusionConfig {
    /// Scorers fused with independent weights.
    pub scorers: Vec<ScorerConfig>,
    /// Added to a hypothesis's score per `length_bonus_unit` of output.
    pub length_bonus: f32,
    /// What `length_bonus` counts: `token` or `word`.
    pub length_bonus_unit: Option<String>,
    /// CTC models: score an output by `sum` or `max` alignment.
    pub ctc_alignment: Option<String>,
    /// Most probable tokens per frame that may extend a hypothesis.
    pub token_candidates: i32,
    /// A hypothesis survives a frame only within this score of the best.
    /// 0 or less: no limit.
    pub score_beam: f32,
    /// Case of the text character scorers are given: `keep` or `lower`. The
    /// recognizer's output is unchanged.
    pub scorer_text_case: Option<String>,
    /// Transducers: rank results by score divided by output length, as
    /// `modified_beam_search` does.
    pub length_normalize: bool,
    /// Stateless-decoder transducers: search as `modified_beam_search` does,
    /// so that its results are reproduced, with or without scorers.
    pub modified_beam_search_rules: bool,
    /// CTC models: a text file of `token-id log-prior` lines. Each listed
    /// token other than blank has `ctc_prior_weight` times its log prior
    /// subtracted from its log probability in every frame.
    pub ctc_prior: Option<String>,
    /// Weight of `ctc_prior`.
    pub ctc_prior_weight: f32,
    /// Offline transducers: log at the end what pruning each result needed
    /// and what cutting the lists waiting for later frames would cost.
    pub trace_survival: bool,
    /// TDT: at every round's end also cut each list of arrivals
    /// waiting past the next frame to its best `waiting_max_active` within
    /// `waiting_score_beam` of its best.
    pub prune_waiting: bool,
    /// Entries each waiting list keeps; 0: twice the max active paths.
    pub waiting_max_active: i32,
    /// Score gap a waiting list keeps; 0: half of `score_beam`.
    pub waiting_score_beam: f32,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            scorers: Vec::new(),
            length_bonus: 0.0,
            length_bonus_unit: Some("token".into()),
            ctc_alignment: Some("sum".into()),
            token_candidates: 8,
            score_beam: 12.0,
            scorer_text_case: Some("keep".into()),
            length_normalize: false,
            modified_beam_search_rules: false,
            ctc_prior: None,
            ctc_prior_weight: 1.0,
            trace_survival: false,
            prune_waiting: true,
            waiting_max_active: 0,
            waiting_score_beam: 0.0,
        }
    }
}

impl FusionConfig {
    /// Convert to the sys struct. Its scorer array is pushed onto `scorers`,
    /// which, like `cstrings`, must outlive the returned struct.
    pub(crate) fn to_sys(
        &self,
        cstrings: &mut Vec<CString>,
        scorers: &mut Vec<Vec<sys::ScorerConfig>>,
    ) -> sys::FusionConfig {
        let array: Vec<sys::ScorerConfig> = self
            .scorers
            .iter()
            .map(|s| s.to_sys(cstrings))
            .collect();
        let ptr = if array.is_empty() {
            std::ptr::null()
        } else {
            array.as_ptr()
        };
        let num_scorers = array.len() as i32;
        // Moving the Vec into `scorers` does not move its heap buffer.
        scorers.push(array);
        sys::FusionConfig {
            scorers: ptr,
            num_scorers,
            length_bonus: self.length_bonus,
            length_bonus_unit: to_c_ptr(&self.length_bonus_unit, cstrings),
            ctc_alignment: to_c_ptr(&self.ctc_alignment, cstrings),
            token_candidates: self.token_candidates,
            score_beam: self.score_beam,
            scorer_text_case: to_c_ptr(&self.scorer_text_case, cstrings),
            length_normalize: self.length_normalize as i32,
            modified_beam_search_rules: self.modified_beam_search_rules as i32,
            ctc_prior: to_c_ptr(&self.ctc_prior, cstrings),
            ctc_prior_weight: self.ctc_prior_weight,
            // Every numeric field holds its real value.
            literal_zeros: 1,
            trace_survival: self.trace_survival as i32,
            prune_waiting: self.prune_waiting as i32,
            waiting_max_active: self.waiting_max_active,
            waiting_score_beam: self.waiting_score_beam,
        }
    }
}
