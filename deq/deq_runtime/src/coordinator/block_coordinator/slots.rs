//! The slots that hold a shot's live gadgets.
//!
//! A gadget occupies a slot from its block's registration until nothing keeps
//! it: not the planner, its own tasks, or other gadgets' tasks reading it. Each
//! slot holds the gadget's plans, its measurements, its tasks' graph nodes and
//! write-once results, and its decode reply. The slots, and a history of the
//! shot's readouts for conditional corrections, are allocated once and reused
//! by every shot.

use super::dataflow::TaskNode;
use super::planner::WindowPlans;
use super::plans::{CheckPlan, ErrorPlan, GadgetPlan, WindowPlan};
use super::shot::Reply;
use super::tasks::{Correction, Frame, SYNDROME, Syndrome, WINDOW, readout_bits};
use crate::coordinator;
use crate::util::BitVector;
use binar::{BitVec, Bitwise};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use tonic::Status;

/// The slots a live gadget's window and frame tasks read, resolved when its
/// window is registered.
pub(super) struct ResolvedWindow {
    pub plans: WindowPlans,
    /// The slot of each gadget whose checks the window reads, in `WindowPlan::checks` order.
    pub check_slots: Vec<usize>,
    /// The slot of each predecessor, in `WindowPlan::predecessors` order.
    pub predecessor_slots: Vec<usize>,
}

/// A live gadget: its plans, where the gadgets it reads live, and its tasks'
/// write-once results.
pub(super) struct LiveGadget {
    pub gid: usize,
    pub plan: Arc<GadgetPlan>,
    pub check_plan: Arc<CheckPlan>,
    /// The bit index of its first measurement in the slots' measurement memory.
    pub measurement_start: usize,
    /// Where each check source's measurements start; [`NO_SOURCE`] for a source without a gadget.
    pub source_starts: Vec<usize>,
    /// The slot of each input's producer.
    pub input_slots: Vec<usize>,
    pub window: OnceLock<ResolvedWindow>,
    pub syndrome: OnceLock<Syndrome>,
    pub correction: OnceLock<Correction>,
    pub frame: OnceLock<Frame>,
}

impl LiveGadget {
    /// The window plans; fails before the gadget's window is registered.
    pub fn resolved_window(&self) -> Result<&ResolvedWindow, Status> {
        self.window
            .get()
            .ok_or_else(|| Status::internal(format!("gadget {} has no planned window yet", self.gid + 1)))
    }

    /// The error plan; fails before the gadget's window is registered.
    pub fn error_plan(&self) -> Result<&ErrorPlan, Status> {
        Ok(&self.resolved_window()?.plans.error)
    }

    /// The window plan, `None` without errors; fails before it is registered.
    pub fn window_plan(&self) -> Result<Option<&WindowPlan>, Status> {
        Ok(self.resolved_window()?.plans.window.as_ref())
    }
}

/// The address of a check source without a gadget, which no check reads.
pub(super) const NO_SOURCE: usize = usize::MAX;

/// A slot's reasons to keep its gadget, on a cache line of its own: the owner
/// and the workers update the counts of consecutive slots concurrently.
#[repr(align(64))]
#[derive(Default)]
struct Holds(AtomicUsize);

/// The slots of a shot, reused by every shot of a coordinator; the owner
/// clears what it used before it stops.
pub(super) struct Slots {
    gadgets: Box<[RwLock<Option<Arc<LiveGadget>>>]>,
    /// Each slot's measurements, `stride` bytes per slot.
    measurements: Box<[AtomicU8]>,
    stride: usize,
    /// Decoded readouts by their place in the program, read by conditional corrections.
    readouts: Box<[AtomicU64]>,
    /// The latest input each gadget's readouts depended on, at the place of its first readout.
    readout_inputs: Box<[AtomicUsize]>,
    readout_mask: usize,
    /// Whether the last owner cleared the slots; a new shot claims them.
    clean: AtomicBool,
    /// Each slot's syndrome, window, and frame task in the shot's graph.
    pub task_nodes: Box<[[TaskNode; 3]]>,
    /// Each slot's decode reply, until its frame finishes.
    pub replies: Box<[Mutex<Option<Reply>>]>,
    /// Reasons to keep each slot's gadget: the planner's, its own unfinished
    /// tasks, and the unfinished tasks of other gadgets reading it.
    holds: Box<[Holds]>,
    /// Slots nothing keeps any more, for the owner to reuse, and how many,
    /// which the owner checks on every pass without taking the lock.
    freed: Mutex<Vec<usize>>,
    freed_count: AtomicUsize,
}

impl Slots {
    /// Allocate `slots` slots of `stride` measurement bytes and a history of
    /// `history` readouts (a power of two), faulting every page in now rather
    /// than during timed publication.
    pub fn new(slots: usize, stride: usize, history: usize) -> Self {
        let epoch = Self {
            gadgets: (0..slots).map(|_| RwLock::new(None)).collect(),
            measurements: (0..slots * stride).map(|_| AtomicU8::new(0)).collect(),
            stride,
            readouts: (0..history.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            readout_inputs: (0..history).map(|_| AtomicUsize::new(0)).collect(),
            readout_mask: history - 1,
            clean: AtomicBool::new(true),
            task_nodes: (0..slots).map(|_| Default::default()).collect(),
            replies: (0..slots).map(|_| Mutex::new(None)).collect(),
            holds: (0..slots).map(|_| Holds::default()).collect(),
            freed: Mutex::new(Vec::new()),
            freed_count: AtomicUsize::new(0),
        };
        for byte in epoch.measurements.iter().step_by(4096) {
            byte.store(0, Ordering::Relaxed);
        }
        epoch
    }

    /// The gadget in `slot`.
    ///
    /// # Errors
    /// Fails when the slot holds no gadget.
    pub fn gadget(&self, slot: usize) -> Result<Arc<LiveGadget>, Status> {
        self.gadgets[slot]
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| Status::internal(format!("slot {slot} holds no live gadget")))
    }

    /// Where the measurements of the gadget in `slot` start.
    pub fn measurement_start(&self, slot: usize) -> usize {
        slot * self.stride * 8
    }

    /// Measurement bit `index` of the slots' measurement memory.
    pub fn measurement(&self, index: usize) -> bool {
        self.measurements[index >> 3].load(Ordering::Relaxed) & (0x80 >> (index & 7)) != 0
    }

    /// The eight measurements from `8 * index` on, the first in the most significant bit.
    pub fn measurement_byte(&self, index: usize) -> u8 {
        self.measurements[index].load(Ordering::Relaxed)
    }

    /// Store `length` measurements of `bits`, from bit `offset` on, in `slot`.
    /// Nothing reads them before they are released to the tasks waiting for them.
    pub(super) fn write_measurements(&self, slot: usize, bits: &BitVector, offset: usize, length: usize) {
        let bytes = length.div_ceil(8);
        if bytes == 0 {
            return;
        }
        // SAFETY: the slot's bytes lie within `measurements`, and no other thread reads
        // or writes them until they are released, so plain writes do not race.
        let region = &self.measurements[slot * self.stride..][..bytes];
        let target = unsafe { std::slice::from_raw_parts_mut(region.as_ptr().cast::<u8>().cast_mut(), bytes) };
        let source = &bits.data[offset / 8..];
        let shift = offset % 8;
        if shift == 0 {
            target.copy_from_slice(&source[..bytes]);
            return;
        }
        let paired = bytes.min(source.len() - 1);
        for ((byte, &high), &low) in target[..paired].iter_mut().zip(source).zip(&source[1..]) {
            *byte = (high << shift) | (low >> (8 - shift));
        }
        if paired < bytes {
            target[paired] = source[paired] << shift;
        }
    }

    /// Decoded readout `index` of the shot.
    pub fn readout(&self, index: usize) -> bool {
        let index = index & self.readout_mask;
        self.readouts[index / 64].load(Ordering::Relaxed) & (1 << (index % 64)) != 0
    }

    /// The latest input the readouts from `start` on depended on.
    pub fn readout_input(&self, start: usize) -> usize {
        self.readout_inputs[start & self.readout_mask].load(Ordering::Relaxed)
    }

    /// Record a frame's decoded readouts, from place `start` on, for later conditional corrections.
    pub fn record_readouts(&self, start: usize, readouts: &BitVec, required_input: usize) {
        for bit in 0..readouts.len() {
            let index = (start + bit) & self.readout_mask;
            let mask = 1 << (index % 64);
            let word = &self.readouts[index / 64];
            if readouts.index(bit) {
                word.fetch_or(mask, Ordering::Relaxed);
            } else {
                word.fetch_and(!mask, Ordering::Relaxed);
            }
        }
        self.readout_inputs[start & self.readout_mask].store(required_input, Ordering::Relaxed);
    }

    /// Trace a frame that carries readouts once it is set.
    #[cfg_attr(not(feature = "cli"), allow(unused_variables))]
    pub fn trace_readouts(&self, gid: usize, frame: &Frame, readout_count: usize) {
        #[cfg(feature = "cli")]
        if let Some(mut trace) = crate::misc::fastrace::LatencySpan::new("block_readout") {
            trace.property("gid", (gid + 1).to_string());
            trace.property("input_gid", (frame.required_input + 1).to_string());
            trace.property("readout_count", readout_count.to_string());
            trace.event_at("ready", frame.ready);
        }
    }

    /// An identifier of the check type of the gadget in `slot`, equal for gadgets sharing it.
    pub fn check_type_id(&self, slot: usize) -> usize {
        self.gadget(slot)
            .map_or(0, |live| Arc::as_ptr(&live.check_plan.kind) as usize)
    }

    /// Names a task in errors.
    pub fn describe_task(&self, task: usize) -> String {
        self.gadget(task / 3).map_or_else(
            |_| format!("task {} of slot {}", task % 3, task / 3),
            |live| format!("task {} of gadget {}", task % 3, live.gid + 1),
        )
    }

    /// The readouts message of the finished frame in `slot`, its readout
    /// count, and the latest gadget whose measurements they depend on.
    pub fn readouts_message(&self, slot: usize) -> Result<(coordinator::Readouts, usize, usize), String> {
        let live = self.gadget(slot).map_err(|status| status.message().to_string())?;
        let frame = live.frame.get().ok_or("frame missing after its task")?;
        let correction = live.correction.get();
        let readouts = coordinator::Readouts {
            gid: u64::try_from(live.gid + 1).unwrap(),
            readouts: Some(readout_bits(&frame.readouts)),
            syndrome_count: live.syndrome.get().map_or(0, |value| value.count),
            correction_count: correction.map_or(0, |value| value.count),
            correction_weight: correction.map_or(0.0, |value| value.weight),
            latest_input_gid: u64::try_from(frame.required_input + 1).unwrap(),
            ..Default::default()
        };
        Ok((readouts, live.plan.frame.readouts.len(), frame.required_input))
    }

    /// The slot holding the measurement at `address`.
    fn slot_at(&self, address: usize) -> usize {
        address / (self.stride * 8)
    }

    /// Add `count` reasons to keep the gadget in `slot`.
    pub fn hold(&self, slot: usize, count: usize) {
        self.holds[slot].0.fetch_add(count, Ordering::Relaxed);
    }

    /// Drop one reason to keep the gadget in `slot`, freeing the slot once none is left.
    pub fn release(&self, slot: usize) {
        if self.holds[slot].0.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.freed.lock().unwrap().push(slot);
            self.freed_count.fetch_add(1, Ordering::Release);
        }
    }

    /// Drop what a finished task kept: its own gadget and the other gadgets it
    /// read, as registered by the owner.
    pub fn release_task(&self, task: usize) -> Result<(), String> {
        let slot = task / 3;
        {
            let live = self.gadgets[slot].read().unwrap();
            let live = live.as_ref().ok_or("a finished task's slot holds no gadget")?;
            match task % 3 {
                SYNDROME => {
                    for &source in &live.source_starts {
                        if source != NO_SOURCE && self.slot_at(source) != slot {
                            self.release(self.slot_at(source));
                        }
                    }
                }
                WINDOW => {
                    let resolved = live.window.get().ok_or("a finished window has no plan")?;
                    for &read in resolved.check_slots.iter().chain(&resolved.predecessor_slots) {
                        if read != slot {
                            self.release(read);
                        }
                    }
                }
                _ => {
                    for &input in &live.input_slots {
                        self.release(input);
                    }
                }
            }
        }
        self.release(slot);
        Ok(())
    }

    /// Put a newly registered gadget in `slot`.
    pub fn place(&self, slot: usize, gadget: LiveGadget) {
        *self.gadgets[slot].write().unwrap() = Some(Arc::new(gadget));
    }

    /// Take the gadget out of a freed `slot`.
    pub fn vacate(&self, slot: usize) -> Option<Arc<LiveGadget>> {
        self.gadgets[slot].write().unwrap().take()
    }

    /// The slots freed since the last call; cheap when there are none.
    pub fn take_freed(&self) -> Vec<usize> {
        if self.freed_count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let freed = std::mem::take(&mut *self.freed.lock().unwrap());
        self.freed_count.fetch_sub(freed.len(), Ordering::Relaxed);
        freed
    }

    /// Claim clean slots for a new shot.
    pub fn claim(&self) -> bool {
        self.clean.swap(false, Ordering::AcqRel)
    }

    /// Empty every slot, then release the slots for the next shot.
    pub fn clear(&self) {
        for (slot, holds) in self.gadgets.iter().zip(&self.holds) {
            slot.write().unwrap().take();
            holds.0.store(0, Ordering::Relaxed);
        }
        self.freed.lock().unwrap().clear();
        self.freed_count.store(0, Ordering::Relaxed);
        self.clean.store(true, Ordering::Release);
    }
}
