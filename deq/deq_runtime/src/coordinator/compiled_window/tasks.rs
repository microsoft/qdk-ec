//! The syndrome, window, and frame tasks, shared by finite and streamed epochs.
//!
//! A [`Store`] supplies each gadget's immutable plan and its write-once results;
//! the tasks are identical whether the program is fully compiled up front or
//! planned and retired while it streams.

use super::frame::bit_mask;
use super::plan::{CheckPlan, ErrorPlan, FRAME, GadgetPlan, SYNDROME, WINDOW, WindowPlan};
use super::runtime::{Correction, Frame, Syndrome};
use crate::decoder::{DynDecoder, blackbox_decoder};
use crate::misc::bit_vector;
use crate::util::BitVector;
use std::sync::OnceLock;
use tonic::Status;

/// One gadget's plan and results.
pub(super) trait GadgetView {
    fn gadget(&self) -> &GadgetPlan;
    fn check(&self) -> &CheckPlan;
    fn error(&self) -> &ErrorPlan;
    fn window(&self) -> Option<&WindowPlan>;
    fn syndrome(&self) -> &OnceLock<Syndrome>;
    fn correction(&self) -> &OnceLock<Correction>;
    fn frame(&self) -> &OnceLock<Frame>;
}

pub(super) trait Store {
    type View<'a>: GadgetView
    where
        Self: 'a;

    /// The gadget at zero-based program position `gid`.
    ///
    /// # Errors
    /// Fails when the gadget is not available to this epoch.
    fn view(&self, gid: usize) -> Result<Self::View<'_>, Status>;

    /// Measurement `index` of the shot, counted over the whole program.
    fn raw_bit(&self, index: usize) -> bool;

    /// Observe a frame that carries readouts once it is published.
    fn frame_ready(&self, _gid: usize, _frame: &Frame, _readout_count: usize) {}
}

/// Run dataflow task `task` (`3 * gid + kind`).
///
/// # Errors
/// Fails on an internal readiness violation, a decoder failure, or an
/// active check without a modelled error in its window.
pub(super) fn run<S: Store>(
    store: &S,
    task: usize,
    decoder: &DynDecoder,
    runtime: &tokio::runtime::Handle,
    seed: Option<u64>,
) -> Result<(), Status> {
    let gid = task / 3;
    match task % 3 {
        SYNDROME => syndrome(store, gid),
        WINDOW => window(store, gid, decoder, runtime, seed),
        FRAME => frame(store, gid),
        _ => unreachable!(),
    }
}

fn syndrome<S: Store>(store: &S, gid: usize) -> Result<(), Status> {
    let this = store.view(gid)?;
    let plan = this.check();
    let mut bits = vec![0; plan.kind.rows.len().div_ceil(8)];
    let mut count = 0;
    for (index, (bias, terms)) in plan.kind.rows.iter().enumerate() {
        let value = terms
            .iter()
            .fold(*bias, |value, &(source, bit)| value ^ store.raw_bit(plan.bases[source] + bit));
        if value {
            bits[index / 8] |= 0x80 >> (index % 8);
            count += 1;
        }
    }
    this.syndrome()
        .set(Syndrome { bits, count })
        .map_err(|_| Status::internal("syndrome task ran twice"))
}

/// Whether a ready window has no active check and inherits no flipped check,
/// so its decoding problem is trivially solved by no correction.
fn window_is_quiet<S: Store>(store: &S, plan: &WindowPlan) -> Result<bool, Status> {
    for &cid in &plan.checks {
        let check = store.view(cid)?;
        let quiet = check
            .syndrome()
            .get()
            .map_or(check.check().kind.rows.is_empty(), |syndrome| syndrome.count == 0);
        if !quiet {
            return Ok(false);
        }
    }
    for &predecessor in &plan.predecessors {
        let previous = store.view(predecessor)?;
        let quiet = previous
            .correction()
            .get()
            .map_or(previous.window().is_none(), |correction| correction.flips.is_empty());
        if !quiet {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(
    clippy::too_many_lines,
    reason = "Syndrome assembly, decoding, and verification share one window's local state."
)]
fn window<S: Store>(
    store: &S,
    gid: usize,
    decoder: &DynDecoder,
    runtime: &tokio::runtime::Handle,
    seed: Option<u64>,
) -> Result<(), Status> {
    let this = store.view(gid)?;
    let plan = this
        .window()
        .ok_or_else(|| Status::internal("window task without a window"))?;
    let template = &plan.template;
    if window_is_quiet(store, plan)? {
        let mut required_input = plan.last_input;
        for &predecessor in &plan.predecessors {
            if let Some(previous) = store.view(predecessor)?.correction().get() {
                required_input = required_input.max(previous.required_input);
            }
        }
        return this
            .correction()
            .set(Correction {
                required_input,
                ..Default::default()
            })
            .map_err(|_| Status::internal("window task ran twice"));
    }
    let mut syndrome = BitVector {
        size: template.graph.vertex_num,
        data: vec![0; usize::try_from(template.graph.vertex_num).unwrap().div_ceil(8)],
    };
    for (local, &cid) in plan.checks.iter().enumerate() {
        let check = store.view(cid)?;
        if let Some(source) = check.syndrome().get() {
            for bit in 0..check.check().kind.rows.len() {
                if source.bits[bit / 8] & (0x80 >> (bit % 8)) != 0 {
                    bit_vector::flip_bit(&mut syndrome, u64::try_from(template.starts[local] + bit).unwrap());
                }
            }
        } else if !check.check().kind.rows.is_empty() {
            return Err(Status::internal("window ran before syndrome readiness"));
        }
    }
    let mut correction = Correction {
        required_input: plan.last_input,
        ..Default::default()
    };
    for &predecessor in &plan.predecessors {
        let previous_gadget = store.view(predecessor)?;
        if let Some(previous) = previous_gadget.correction().get() {
            correction.required_input = correction.required_input.max(previous.required_input);
            for &(cid, bit) in &previous.flips {
                if let Ok(local) = plan.checks.binary_search(&cid) {
                    bit_vector::flip_bit(&mut syndrome, u64::try_from(template.starts[local] + bit).unwrap());
                }
            }
        } else if previous_gadget.window().is_some() {
            return Err(Status::internal("window ran before correction readiness"));
        }
    }
    for &vertex in &template.isolated {
        let owner = template.starts.partition_point(|&start| start <= vertex).saturating_sub(1);
        if plan.checks[owner] >= gid && bit_vector::get_bit(&syndrome, u64::try_from(vertex).unwrap()) {
            return Err(Status::failed_precondition(
                "active syndrome has no modelled error in its compiled window",
            ));
        }
        bit_vector::set_bit(&mut syndrome, u64::try_from(vertex).unwrap(), false);
    }
    if !bit_vector::is_zero(&syndrome) {
        let result = runtime.block_on(
            decoder.decode_loaded(blackbox_decoder::LoadedDecodingProblem {
                hid: *template
                    .hid
                    .get()
                    .ok_or_else(|| Status::internal("decoder template not loaded"))?,
                syndrome: Some(syndrome.clone()),
                decoder_seed: seed,
                ..Default::default()
            }),
        )?;
        let mut verified = BitVector {
            size: syndrome.size,
            data: vec![0; syndrome.data.len()],
        };
        let source = this.error();
        for &edge in &result.subgraph {
            let edge = usize::try_from(edge).map_err(|_| Status::internal("decoder edge overflow"))?;
            let hyperedge = template
                .graph
                .hyperedges
                .get(edge)
                .ok_or_else(|| Status::internal("decoder returned an invalid edge"))?;
            for &vertex in &hyperedge.vertices {
                bit_vector::flip_bit(&mut verified, vertex);
            }
            if let Some(error) = template.edge_errors[edge] {
                let error = &source.kind.errors[error];
                correction.count += 1;
                correction.weight += crate::misc::util::weight_of(hyperedge.probability);
                for &bit in &error.residual {
                    correction.residual ^= 1_u128 << bit;
                }
                for &bit in &error.readout_flips {
                    correction.readouts ^= 1_u128 << bit;
                }
                for check in &error.checks {
                    let (cid, bias) = check
                        .remote_check_model
                        .map_or(Some((gid, 0)), |remote| source.remotes[usize::try_from(remote).unwrap()])
                        .ok_or_else(|| Status::internal("committed correction escaped its compiled window"))?;
                    correction
                        .flips
                        .push((cid, bias + usize::try_from(check.check_index).unwrap()));
                }
            }
        }
        if verified != syndrome {
            return Err(Status::internal("decoder correction does not match the compiled syndrome"));
        }
    }
    this.correction()
        .set(correction)
        .map_err(|_| Status::internal("window task ran twice"))
}

fn frame<S: Store>(store: &S, gid: usize) -> Result<(), Status> {
    let this = store.view(gid)?;
    let plan = this.gadget();
    let kind = &plan.frame;
    let mut required_input = gid;
    let mut input = 0_u128;
    let mut offset = 0;
    for connection in &plan.inputs {
        let parent = store.view(connection.gid)?;
        let frame = parent
            .frame()
            .get()
            .ok_or_else(|| Status::internal("frame input not ready"))?;
        required_input = required_input.max(frame.required_input);
        input |= ((frame.residual >> connection.offset) & bit_mask(connection.bits)) << offset;
        offset += connection.bits;
    }
    input |= 1_u128 << kind.input_bits;
    let mut remote = 0_u128;
    for (index, &(parent, bit)) in plan.remote_readouts.iter().enumerate() {
        let parent = store.view(parent)?;
        let frame = parent
            .frame()
            .get()
            .ok_or_else(|| Status::internal("remote frame input not ready"))?;
        required_input = required_input.max(frame.required_input);
        remote |= ((frame.readouts >> bit) & 1) << index;
    }
    let mut readouts = 0_u128;
    for (index, measurements) in kind.readouts.iter().enumerate() {
        if measurements
            .iter()
            .fold(false, |value, &bit| value ^ store.raw_bit(plan.measurement_start + bit))
        {
            readouts |= 1_u128 << index;
        }
    }
    let mut residual = kind.input_to_output.apply(input)
        ^ kind
            .physical_to_output
            .apply_raw(|bit| store.raw_bit(plan.measurement_start + bit));
    if let Some(correction) = this.correction().get() {
        required_input = required_input.max(correction.required_input);
        residual ^= correction.residual;
        readouts ^= correction.readouts;
    } else if this.window().is_some() {
        return Err(Status::internal("frame correction not ready"));
    }
    readouts ^= kind.input_to_readout.apply(input);
    residual ^= kind.readout_to_output.apply(readouts) ^ kind.remote_to_output.apply(remote);
    this.frame()
        .set(Frame {
            residual,
            readouts,
            required_input,
            #[cfg(feature = "cli")]
            ready: std::time::Instant::now(),
        })
        .map_err(|_| Status::internal("frame task ran twice"))?;
    if !kind.readouts.is_empty() {
        store.frame_ready(gid, this.frame().get().unwrap(), kind.readouts.len());
    }
    Ok(())
}
