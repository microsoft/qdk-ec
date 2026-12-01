use super::frame::FrameType;
use crate::bin;
use crate::coordinator::reweight_handler::{deduplicate_decoder_input, edge_isolated_vertices};
use crate::decoder::SharedDecodingHypergraph;
use crate::decoder::blackbox_decoder::{DecodingHypergraph, Hyperedge};
use crate::misc::index::ErrorIndex;
use hashbrown::HashMap;
use std::sync::{Arc, OnceLock};
