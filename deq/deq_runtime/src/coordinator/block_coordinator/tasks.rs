//! The syndrome, window, and frame tasks of a streamed epoch.
//!
//! The [`StreamEpoch`] supplies each gadget's immutable plan and its write-once results.
//! A window that needs the decoder returns a [`PendingDecode`] rather than
//! waiting for it, so CPU workers never block on a solver.

use super::plan::{CheckType, WINDOW};
use super::runtime::{Correction, Frame, Syndrome};
use super::stream::{Live, Resolved, StreamEpoch};
use crate::decoder::blackbox_decoder;
use crate::misc::bit_vector;
use crate::util::BitVector;
use binar::{BitVec, Bitwise, BitwiseMut, BitwisePairMut};
use std::sync::Arc;
use tonic::Status;
