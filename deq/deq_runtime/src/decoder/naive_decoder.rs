//! Naive decoder
//!
//! A decoder that does nothing but returning zero error;
//!

use crate::decoder::backend::{DecodeError, DecodeRequest, DecoderInstance, ExecutorConfig};
use crate::decoder::blackbox_decoder::{DecodingHypergraph, ParityFactor};
use crate::decoder::decoder_features::DecoderFeatures;
use serde::{Deserialize, Serialize};
#[cfg(feature = "cli")]
use structdoc::StructDoc;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct NaiveDecoderConfig {
    /// Where its solvers run; they do no work.
    #[serde(flatten)]
    pub executor: ExecutorConfig,
}

/// The naive decoder's solver: every correction is empty.
pub struct NaiveDecoderInstance;

impl DecoderInstance for NaiveDecoderInstance {
    fn supported_features(_config: &serde_json::Value) -> DecoderFeatures {
        DecoderFeatures::REWEIGHTS | DecoderFeatures::LOSS
    }

    fn validate_hypergraph(_hypergraph: &DecodingHypergraph, config: &serde_json::Value) -> Result<(), String> {
        serde_json::from_value::<NaiveDecoderConfig>(config.clone())
            .map(drop)
            .map_err(|error| error.to_string())
    }

    fn new(_hypergraph: &DecodingHypergraph, _config: &serde_json::Value) -> Self {
        Self
    }

    fn decode(&mut self, _request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        Ok(ParityFactor { subgraph: vec![] })
    }

    fn reset(&mut self) {}
}
