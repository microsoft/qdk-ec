//! Pauli-frame propagation through one gadget.
//!
//! A gadget's frame is its outgoing Pauli frame (`residual`, one bit per logical
//! observable of its output ports) and its logical readout values. Both are XORs
//! of the incoming frame, the gadget's measurements, its decoded correction,
//! and remote readouts, each through one of the gadget type's GF(2) matrices.

use crate::bin;
use crate::misc::frame_matrix::FrameMatrix;

/// The frame matrices of one gadget type and modifier. Input-side matrices
/// take the concatenated input frames plus a final constant-1 column (bit
/// `input_bits`), which adds the gadget's fixed flips.
pub(super) struct FrameType {
    pub input_bits: usize,
    pub output_bits: usize,
    /// The measurements whose parity forms each raw readout.
    pub readouts: Vec<Vec<usize>>,
    pub input_to_output: FrameMatrix,
    pub input_to_readout: FrameMatrix,
    pub readout_to_output: FrameMatrix,
    /// Physical measurements to the output frame, read from the measurement store.
    pub physical_to_output: FrameMatrix,
    /// Remote readouts of a conditional correction to the output frame.
    pub remote_to_output: FrameMatrix,
}

impl FrameType {
    pub(super) fn compile(
        kind: &bin::GadgetType,
        modifier: Option<&bin::GadgetModifier>,
        input_bits: usize,
        output_bits: usize,
    ) -> Result<Self, String> {
        let remote = modifier.and_then(|value| value.remote_conditional_correction.as_ref());
        let mut readouts = Vec::new();
        for readout in &kind.readouts {
            let mut indices = Vec::new();
            for &index in &readout.measurement_indices {
                let index = usize::try_from(index).map_err(|_| "readout index exceeds usize")?;
                if index >= kind.measurements.len() {
                    return Err("readout measurement is out of range".into());
                }
                indices.push(index);
            }
            readouts.push(indices);
        }
        Ok(Self {
            input_bits,
            output_bits,
            readouts,
            input_to_output: FrameMatrix::compile(
                kind.correction_propagation.as_ref(),
                modifier.and_then(|value| value.correction_propagation_mod.as_ref()),
                output_bits,
                input_bits + 1,
            )?,
            input_to_readout: FrameMatrix::compile(
                kind.readout_propagation.as_ref(),
                modifier.and_then(|value| value.readout_propagation_mod.as_ref()),
                kind.readouts.len(),
                input_bits + 1,
            )?,
            readout_to_output: FrameMatrix::compile(
                kind.logical_correction.as_ref(),
                modifier.and_then(|value| value.logical_correction_mod.as_ref()),
                output_bits,
                kind.readouts.len(),
            )?,
            physical_to_output: FrameMatrix::compile(
                kind.physical_correction.as_ref(),
                modifier.and_then(|value| value.physical_correction_mod.as_ref()),
                output_bits,
                kind.measurements.len(),
            )?,
            remote_to_output: if let Some(remote) = remote {
                FrameMatrix::compile(remote.correction.as_ref(), None, output_bits, remote.remote_readouts.len())?
            } else {
                FrameMatrix::compile(None, None, output_bits, 0)?
            },
        })
    }
}
