//! The syndrome, window, and frame tasks of a gadget, and their results.
//!
//! Each task reads the gadget's plans and measurements from its slot, and sets
//! one write-once result there.
//! A window that needs the decoder returns a [`PendingDecode`] rather than
//! waiting for it, so CPU workers never block on a solver.

use super::constants::{WINDOW, task};
use super::frame::FrameType;
use super::slots::{ResolvedWindow, Slots};
use super::types::CompiledCheckType;
use crate::decoder::blackbox_decoder;
use crate::decoder::blackbox_util::warn_of_failure_after_missing;
use crate::misc::bit_vector;
use crate::util::BitVector;
use binar::{BitVec, Bitwise, BitwiseMut, BitwisePairMut};
use std::sync::Arc;
use tonic::Status;

pub(super) struct Syndrome {
    pub bits: Vec<u8>,
    pub count: u64,
}

pub(super) struct Correction {
    pub residual: BitVec,
    pub readouts: BitVec,
    pub flips: Vec<(usize, usize)>,
    pub count: u64,
    pub weight: f64,
    pub required_input: usize,
    /// Whether checks of the window stay violated, since the decoder gave up on it or on one before it.
    pub missing: bool,
    /// Whether this window or one before it is missing a correction. Its violated checks may then be handed on from
    /// window to window, until one cannot explain them.
    pub follows_missing: bool,
}

impl Correction {
    /// No correction yet for a gadget of frame type `frame`.
    pub fn empty(frame: &FrameType, required_input: usize) -> Self {
        Self {
            residual: BitVec::zeros(frame.output_bits),
            readouts: BitVec::zeros(frame.readouts.len()),
            flips: Vec::new(),
            count: 0,
            weight: 0.0,
            required_input,
            missing: false,
            follows_missing: false,
        }
    }
}

pub(super) struct Frame {
    pub residual: BitVec,
    pub readouts: BitVec,
    pub required_input: usize,
    /// When the frame was set.
    #[cfg(feature = "cli")]
    pub ready: std::time::Instant,
}

/// A frame's `readouts` in the protocol's bit vector format.
pub(super) fn readout_bits(readouts: &BitVec) -> BitVector {
    let mut bits = BitVector {
        size: u64::try_from(readouts.len()).unwrap(),
        data: vec![0; readouts.len().div_ceil(8)],
    };
    for bit in readouts.support() {
        bit_vector::set_bit(&mut bits, u64::try_from(bit).unwrap(), true);
    }
    bits
}

/// A window's decoding problem, to be completed by [`finish_window`].
pub(super) struct PendingDecode {
    slot: usize,
    hypergraph_id: u64,
    seed: Option<u64>,
    syndrome: BitVector,
    correction: Correction,
}

impl PendingDecode {
    /// The window task this decode completes.
    pub(super) fn task(&self) -> usize {
        task(self.slot, WINDOW)
    }

    pub(super) fn problem(&self) -> blackbox_decoder::LoadedDecodingProblem {
        blackbox_decoder::LoadedDecodingProblem {
            hid: self.hypergraph_id,
            syndrome: Some(self.syndrome.clone()),
            decoder_seed: self.seed,
            ..Default::default()
        }
    }
}

#[cfg(test)]
impl PendingDecode {
    /// An empty decode of the window task of `slot`, for tests of its callers.
    pub(super) fn for_slot(slot: usize) -> Self {
        Self {
            slot,
            hypergraph_id: 0,
            seed: None,
            syndrome: BitVector::default(),
            correction: Correction {
                residual: BitVec::zeros(0),
                readouts: BitVec::zeros(0),
                flips: Vec::new(),
                count: 0,
                weight: 0.0,
                required_input: 0,
                missing: false,
                follows_missing: false,
            },
        }
    }
}

/// Transpose an 8x8 bit matrix: bit `8 * row + column` moves to `8 * column + row`.
fn transpose8(mut word: u64) -> u64 {
    let swap = (word ^ (word >> 7)) & 0x00AA_00AA_00AA_00AA;
    word ^= swap;
    word ^= swap << 7;
    let swap = (word ^ (word >> 14)) & 0x0000_CCCC_0000_CCCC;
    word ^= swap;
    word ^= swap << 14;
    let swap = (word ^ (word >> 28)) & 0x0000_0000_F0F0_F0F0;
    word ^= swap;
    word ^ (swap << 28)
}

/// Run the syndrome tasks of the gadgets in `batch`, up to
/// [`SYNDROME_BATCH`](super::constants::SYNDROME_BATCH) gadgets of one check
/// type, together.
///
/// # Errors
/// Fails when a gadget is not live or its syndrome task already ran.
pub(super) fn syndromes(slots: &Slots, batch: &[usize]) -> Result<(), Status> {
    let gadgets = batch.iter().map(|&slot| slots.gadget(slot)).collect::<Result<Vec<_>, _>>()?;
    debug_assert!(
        gadgets
            .iter()
            .all(|gadget| Arc::ptr_eq(&gadget.check_plan.kind, &gadgets[0].check_plan.kind))
    );
    let starts: Vec<&[usize]> = gadgets.iter().map(|gadget| gadget.source_starts.as_slice()).collect();
    let computed = compute_syndromes(&gadgets[0].check_plan.kind, &starts, |index| slots.measurement_byte(index));
    for (gadget, syndrome) in gadgets.iter().zip(computed) {
        gadget
            .syndrome
            .set(syndrome)
            .map_err(|_| Status::internal("syndrome task ran twice"))?;
    }
    Ok(())
}

/// Compute the syndromes of up to
/// [`SYNDROME_BATCH`](super::constants::SYNDROME_BATCH) gadgets of one check type at once,
/// gadget `j` reading source `s` from measurement `bases[j][s]` on: lay out
/// each gadget's measurements in bit `j` of one word per position, so that
/// each check is one XOR of words per term. The word is as narrow as the
/// group allows, keeping the layout in the first-level cache.
pub(super) fn compute_syndromes(
    kind: &CompiledCheckType,
    bases: &[&[usize]],
    raw_byte: impl Fn(usize) -> u8,
) -> Vec<Syndrome> {
    match bases.len() {
        1 => vec![single_syndrome(kind, bases[0], &raw_byte)],
        0 | 2..=8 => lane_syndromes::<u8>(kind, bases, raw_byte),
        9.. => lane_syndromes::<u16>(kind, bases, raw_byte),
    }
}

/// A word holding one measurement position of up to its bit width of gadgets.
trait Lane: Copy + Default + std::ops::BitXorAssign + std::ops::BitAnd<Output = Self> {
    const BYTES: usize;
    fn ones(count: usize) -> Self;
    fn read(bytes: &[u8]) -> Self;
    fn into_u64(self) -> u64;
}

macro_rules! lane {
    ($type:ty) => {
        impl Lane for $type {
            const BYTES: usize = std::mem::size_of::<$type>();

            fn ones(count: usize) -> Self {
                if count == 8 * <Self as Lane>::BYTES {
                    Self::MAX
                } else {
                    (1 << count) - 1
                }
            }

            fn read(bytes: &[u8]) -> Self {
                Self::from_le_bytes(bytes[..<Self as Lane>::BYTES].try_into().unwrap())
            }

            fn into_u64(self) -> u64 {
                u64::from(self)
            }
        }
    };
}

lane!(u8);
lane!(u16);

/// Copy `count` measurements from bit `start` on into whole bytes, the first in
/// the most significant bit; bits past `count` in the last byte are unspecified.
fn copy_bits(target: &mut [u8], start: usize, count: usize, raw_byte: &impl Fn(usize) -> u8) {
    let first = start / 8;
    let shift = start % 8;
    let bytes = count.div_ceil(8);
    if shift == 0 {
        for (index, byte) in target[..bytes].iter_mut().enumerate() {
            *byte = raw_byte(first + index);
        }
        return;
    }
    // Read only the bytes holding the span's measurements: a byte past them may
    // belong to a gadget whose measurements are still being written.
    let last = (start + count - 1) / 8;
    let mut current = raw_byte(first);
    for (index, byte) in target[..bytes].iter_mut().enumerate() {
        let next = if first + index < last {
            raw_byte(first + index + 1)
        } else {
            0
        };
        *byte = (u16::from_be_bytes([current, next]) << shift).to_be_bytes()[0];
        current = next;
    }
}

/// One gadget's syndrome, evaluating each check from a copy of its measurements.
fn single_syndrome(kind: &CompiledCheckType, bases: &[usize], raw_byte: &impl Fn(usize) -> u8) -> Syndrome {
    let mut local = vec![0_u8; kind.positions / 8];
    for &(source, count, position) in &kind.spans {
        copy_bits(&mut local[position / 8..], bases[source], count, raw_byte);
    }
    let mut syndrome = Syndrome {
        bits: vec![0; kind.row_ends.len().div_ceil(8)],
        count: 0,
    };
    let mut start = 0;
    for (row, (&end, &flipped)) in kind.row_ends.iter().zip(&kind.bias).enumerate() {
        let end = end as usize;
        let value = kind.terms[start..end].iter().fold(u8::from(flipped), |value, &term| {
            value ^ (local[term as usize / 8] >> (7 - (term & 7)))
        });
        start = end;
        if value & 1 != 0 {
            syndrome.bits[row / 8] |= 0x80 >> (row & 7);
            syndrome.count += 1;
        }
    }
    syndrome
}

fn lane_syndromes<L: Lane>(kind: &CompiledCheckType, bases: &[&[usize]], raw_byte: impl Fn(usize) -> u8) -> Vec<Syndrome> {
    assert!(bases.len() <= 8 * L::BYTES);
    let padded = kind.positions / 8;
    let mut local = vec![0_u8; padded * bases.len()];
    for (gadget, buffer) in bases.iter().zip(local.chunks_mut(padded.max(1))) {
        for &(source, count, position) in &kind.spans {
            copy_bits(&mut buffer[position / 8..], gadget[source], count, &raw_byte);
        }
    }
    // Byte `group` of position `p`'s word holds that position of the group's gadgets.
    let mut lanes = vec![0_u8; kind.positions * L::BYTES + 8];
    for (group, gadgets) in bases.chunks(8).enumerate() {
        let first = 8 * group;
        for byte in 0..padded {
            let mut word = 0_u64;
            for lane in 0..gadgets.len() {
                word |= u64::from(local[(first + lane) * padded + byte]) << (8 * lane);
            }
            let columns = transpose8(word);
            for offset in 0..8 {
                #[allow(clippy::cast_possible_truncation, reason = "one byte of the transposed word")]
                let column = (columns >> (8 * (7 - offset))) as u8;
                lanes[(8 * byte + offset) * L::BYTES + group] = column;
            }
        }
    }
    let used = L::ones(bases.len());
    let mut syndromes: Vec<Syndrome> = bases
        .iter()
        .map(|_| Syndrome {
            bits: vec![0; kind.row_ends.len().div_ceil(8)],
            count: 0,
        })
        .collect();
    let mut start = 0;
    for (row, (&end, &flipped)) in kind.row_ends.iter().zip(&kind.bias).enumerate() {
        let end = end as usize;
        let mut value = if flipped { used } else { L::default() };
        for &term in &kind.terms[start..end] {
            value ^= L::read(&lanes[term as usize * L::BYTES..]);
        }
        start = end;
        let mut value = (value & used).into_u64();
        while value != 0 {
            let syndrome = &mut syndromes[value.trailing_zeros() as usize];
            syndrome.bits[row / 8] |= 0x80 >> (row & 7);
            syndrome.count += 1;
            value &= value - 1;
        }
    }
    syndromes
}

/// Whether a ready window has no active check and inherits no flipped check,
/// so its decoding problem is trivially solved by no correction.
pub(super) fn window_is_quiet(slots: &Slots, resolved: &ResolvedWindow) -> Result<bool, Status> {
    for &slot in &resolved.check_slots {
        let check = slots.gadget(slot)?;
        let quiet = check
            .syndrome
            .get()
            .map_or(check.check_plan.kind.row_ends.is_empty(), |syndrome| syndrome.count == 0);
        if !quiet {
            return Ok(false);
        }
    }
    for &slot in &resolved.predecessor_slots {
        let previous = slots.gadget(slot)?;
        let quiet = match previous.correction.get() {
            Some(correction) => correction.flips.is_empty(),
            None => previous.window_plan()?.is_none(),
        };
        if !quiet {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Run the window task of the gadget in `slot`, returning its decoding problem
/// when it needs the decoder.
///
/// # Errors
/// Fails on an internal readiness violation or an active check without a
/// modelled error in its window.
pub(super) fn window(slots: &Slots, slot: usize, seed: Option<u64>) -> Result<Option<PendingDecode>, Status> {
    let this = slots.gadget(slot)?;
    let resolved = this.resolved_window()?;
    let plan = this
        .window_plan()?
        .ok_or_else(|| Status::internal("window task without a window"))?;
    let template = &plan.template;
    if window_is_quiet(slots, resolved)? {
        let mut required_input = plan.last_input;
        for &predecessor in &resolved.predecessor_slots {
            if let Some(previous) = slots.gadget(predecessor)?.correction.get() {
                required_input = required_input.max(previous.required_input);
            }
        }
        return this
            .correction
            .set(Correction::empty(&this.plan.frame, required_input))
            .map(|()| None)
            .map_err(|_| Status::internal("window task ran twice"));
    }
    let mut syndrome = BitVector {
        size: template.graph.vertex_num,
        data: vec![0; usize::try_from(template.graph.vertex_num).unwrap().div_ceil(8)],
    };
    for (local, &check_slot) in resolved.check_slots.iter().enumerate() {
        let check = slots.gadget(check_slot)?;
        if let Some(source) = check.syndrome.get() {
            for bit in 0..check.check_plan.kind.row_ends.len() {
                if source.bits[bit / 8] & (0x80 >> (bit & 7)) != 0 {
                    bit_vector::flip_bit(&mut syndrome, u64::try_from(template.starts[local] + bit).unwrap());
                }
            }
        } else if !check.check_plan.kind.row_ends.is_empty() {
            return Err(Status::internal("window ran before syndrome readiness"));
        }
    }
    let mut correction = Correction::empty(&this.plan.frame, plan.last_input);
    for &predecessor in &resolved.predecessor_slots {
        let previous_gadget = slots.gadget(predecessor)?;
        if let Some(previous) = previous_gadget.correction.get() {
            correction.required_input = correction.required_input.max(previous.required_input);
            correction.follows_missing |= previous.follows_missing;
            for &(cid, bit) in &previous.flips {
                if let Ok(local) = plan.checks.binary_search(&cid) {
                    bit_vector::flip_bit(&mut syndrome, u64::try_from(template.starts[local] + bit).unwrap());
                }
            }
        } else if previous_gadget.window_plan()?.is_some() {
            return Err(Status::internal("window ran before correction readiness"));
        }
    }
    for &vertex in &template.isolated {
        if bit_vector::get_bit(&syndrome, u64::try_from(vertex).unwrap()) {
            if !correction.follows_missing {
                return Err(Status::failed_precondition(
                    "active syndrome has no modelled error in its block window",
                ));
            }
            correction.missing = true;
        }
        bit_vector::set_bit(&mut syndrome, u64::try_from(vertex).unwrap(), false);
    }
    if bit_vector::is_zero(&syndrome) {
        return this
            .correction
            .set(correction)
            .map(|()| None)
            .map_err(|_| Status::internal("window task ran twice"));
    }
    Ok(Some(PendingDecode {
        slot,
        hypergraph_id: *template
            .hypergraph_id
            .get()
            .ok_or_else(|| Status::internal("decoder template not loaded"))?,
        seed,
        syndrome,
        correction,
    }))
}

/// Complete a window from the decoder's answer to its [`PendingDecode`].
///
/// If the decoder gave up, the window counts as free of errors, and later
/// windows see the checks that its errors flipped. They may have no error that
/// explains these checks. So after such a window, a decoder that fails or
/// returns another correction has found none, as if it had given up, too.
///
/// # Errors
/// Fails when the decoder fails or its correction is invalid for the window.
pub(super) fn finish_window(
    slots: &Slots,
    pending: PendingDecode,
    answer: Result<blackbox_decoder::ParityFactor, Status>,
) -> Result<(), Status> {
    let PendingDecode {
        slot,
        syndrome,
        mut correction,
        ..
    } = pending;
    let this = slots.gadget(slot)?;
    let gid = this.gid;
    let template = &this
        .window_plan()?
        .ok_or_else(|| Status::internal("window task without a window"))?
        .template;
    let mut verified = BitVector {
        size: syndrome.size,
        data: vec![0; syndrome.data.len()],
    };
    let result = match answer {
        Err(status) if correction.follows_missing && status.code() == tonic::Code::Internal => {
            warn_of_failure_after_missing(&status);
            None
        }
        answer => Some(answer?).filter(|result| !result.gave_up),
    };
    for &edge in result.iter().flat_map(|result| &result.subgraph) {
        let edge = usize::try_from(edge).map_err(|_| Status::internal("decoder edge overflow"))?;
        let hyperedge = template
            .graph
            .hyperedges
            .get(edge)
            .ok_or_else(|| Status::internal("decoder returned an invalid edge"))?;
        for &vertex in &hyperedge.vertices {
            bit_vector::flip_bit(&mut verified, vertex);
        }
    }
    let result = result.filter(|_| verified == syndrome || !correction.follows_missing);
    if result.is_some() && verified != syndrome {
        return Err(Status::internal("decoder correction does not match the compiled syndrome"));
    }
    correction.missing |= result.is_none();
    correction.follows_missing |= correction.missing;
    let source = this.error_plan()?;
    for &edge in result.iter().flat_map(|result| &result.subgraph) {
        let edge = usize::try_from(edge).unwrap();
        let hyperedge = &template.graph.hyperedges[edge];
        if let Some(error) = template.edge_errors[edge] {
            let error = &source.kind.errors[error];
            correction.count += 1;
            correction.weight += crate::misc::util::weight_of(hyperedge.probability);
            for &bit in &error.residual {
                correction
                    .residual
                    .negate_index(usize::try_from(bit).map_err(|_| Status::internal("frame bit overflow"))?);
            }
            for &bit in &error.readout_flips {
                correction
                    .readouts
                    .negate_index(usize::try_from(bit).map_err(|_| Status::internal("frame bit overflow"))?);
            }
            for check in &error.checks {
                let (cid, bias) = check
                    .remote_check_model
                    .map_or(Some((gid, 0)), |remote| source.remotes[usize::try_from(remote).unwrap()])
                    .ok_or_else(|| Status::internal("committed correction escaped its block window"))?;
                correction
                    .flips
                    .push((cid, bias + usize::try_from(check.check_index).unwrap()));
            }
        }
    }
    this.correction
        .set(correction)
        .map_err(|_| Status::internal("window task ran twice"))
}

/// Run the frame task of the gadget in `slot`.
///
/// # Errors
/// Fails on an internal readiness violation.
pub(super) fn frame(slots: &Slots, slot: usize) -> Result<(), Status> {
    let this = slots.gadget(slot)?;
    let plan = &this.plan;
    let kind = &plan.frame;
    let mut required_input = this.gid;
    let mut input = BitVec::zeros(kind.input_bits + 1);
    let mut offset = 0;
    for (connection, &parent) in plan.inputs.iter().zip(&this.input_slots) {
        let parent = slots.gadget(parent)?;
        let frame = parent.frame.get().ok_or_else(|| Status::internal("frame input not ready"))?;
        required_input = required_input.max(frame.required_input);
        for bit in 0..connection.bits {
            input.assign_index(offset + bit, frame.residual.index(connection.offset + bit));
        }
        offset += connection.bits;
    }
    input.assign_index(kind.input_bits, true);
    let mut remote = BitVec::zeros(plan.remote_readouts.len());
    for (index, readout) in plan.remote_readouts.iter().enumerate() {
        required_input = required_input.max(slots.readout_input(readout.start));
        remote.assign_index(index, slots.readout(readout.index));
    }
    let mut readouts = BitVec::zeros(kind.readouts.len());
    for (index, measurements) in kind.readouts.iter().enumerate() {
        if measurements
            .iter()
            .fold(false, |value, &bit| value ^ slots.measurement(this.measurement_start + bit))
        {
            readouts.assign_index(index, true);
        }
    }
    let mut residual = BitVec::zeros(kind.output_bits);
    kind.input_to_output.xor_into(&mut residual, &input);
    kind.physical_to_output
        .xor_into_with(&mut residual, |bit| slots.measurement(this.measurement_start + bit));
    if let Some(correction) = this.correction.get() {
        required_input = required_input.max(correction.required_input);
        residual.bitxor_assign(&correction.residual);
        readouts.bitxor_assign(&correction.readouts);
    } else if this.window_plan()?.is_some() {
        return Err(Status::internal("frame correction not ready"));
    }
    kind.input_to_readout.xor_into(&mut readouts, &input);
    kind.readout_to_output.xor_into(&mut residual, &readouts);
    kind.remote_to_output.xor_into(&mut residual, &remote);
    this.frame
        .set(Frame {
            residual,
            readouts,
            required_input,
            #[cfg(feature = "cli")]
            ready: std::time::Instant::now(),
        })
        .map_err(|_| Status::internal("frame task ran twice"))?;
    if !kind.readouts.is_empty() {
        let frame = this.frame.get().unwrap();
        slots.record_readouts(plan.readout_start, &frame.readouts, frame.required_input);
        slots.trace_readouts(this.gid, frame, kind.readouts.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_are_copied_from_only_the_bytes_holding_them() {
        let raw = [0b1010_0110_u8, 0b1100_1011, 0b0111_0001, 0b1001_1110];
        let bit = |index: usize| raw[index / 8] & (0x80 >> (index % 8)) != 0;
        for start in 0..16 {
            for count in 1..=raw.len() * 8 - start {
                let last = (start + count - 1) / 8;
                let mut target = vec![0_u8; count.div_ceil(8)];
                copy_bits(&mut target, start, count, &|index| {
                    assert!(index <= last, "bits {start}..{} read byte {index}", start + count);
                    raw[index]
                });
                for offset in 0..count {
                    assert_eq!(
                        target[offset / 8] & (0x80 >> (offset % 8)) != 0,
                        bit(start + offset),
                        "bits {start}..{}, offset {offset}",
                        start + count
                    );
                }
            }
        }
    }
}
