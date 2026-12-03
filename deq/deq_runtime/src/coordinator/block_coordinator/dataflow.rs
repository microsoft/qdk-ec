//! The shot's task graph, shared by the owner and the CPU workers.
//!
//! The owner registers each task with its prerequisites and satisfies the tasks
//! waiting for each gadget's measurements as they arrive; whichever thread
//! completes a task satisfies the tasks waiting for it, so no task waits for the
//! owner. Ready tasks wait in queues by kind, and up to one job per worker
//! drains them, taking frames, then windows, then a batch of syndromes of one
//! check type, which it computes together. Tasks a readout waits for (the
//! window and frame of a gadget with readouts, and the syndromes and windows
//! that window waits for) are taken before all others. The owner keeps
//! registration, measurement input, decoder calls, and slot reuse.

use super::constants::{FRAME, SYNDROME, SYNDROME_BATCH, WINDOW};
use super::executor::Executor;
use super::profile::{Cause, Profile};
use super::shot::ShotState;
use super::slots::Slots;
use super::tasks::{self, PendingDecode};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

/// One task's place in the graph, reused by the later gadgets of its slot.
#[derive(Default)]
pub(super) struct TaskNode {
    /// Unmet prerequisites, plus one while the owner registers the task.
    remaining: AtomicU32,
    waiting: Mutex<Waiting>,
    /// Whether a readout waits for the task, so it runs before other ready work.
    urgent: AtomicBool,
}

#[derive(Default)]
struct Waiting {
    done: bool,
    dependents: Vec<usize>,
}

/// Ready syndrome tasks of one urgency and check type.
struct SyndromeQueue {
    urgent: bool,
    kind: usize,
    tasks: VecDeque<usize>,
}

pub(super) struct Dataflow {
    slots: Arc<Slots>,
    state: Arc<ShotState>,
    executor: Arc<Executor>,
    workers: usize,
    /// Ready frame and window tasks, urgent ones first.
    ready: [[Mutex<VecDeque<usize>>; 3]; 2],
    /// Ready syndrome tasks by urgency and check type, so a job computes one type's together.
    syndromes: Mutex<Vec<SyndromeQueue>>,
    decodes: mpsc::Sender<PendingDecode>,
    /// The shot's decoder seed, fixed by its first input.
    seed: OnceLock<Option<u64>>,
    /// Worker jobs draining the ready queues, at most one per worker.
    jobs: AtomicUsize,
    pub profile: Option<Mutex<Profile>>,
}

impl Dataflow {
    pub fn new(
        slots: Arc<Slots>,
        state: Arc<ShotState>,
        executor: Arc<Executor>,
        workers: usize,
        decodes: mpsc::Sender<PendingDecode>,
        profile: Option<Profile>,
    ) -> Self {
        Self {
            slots,
            state,
            executor,
            workers: workers.max(1),
            ready: Default::default(),
            syndromes: Mutex::new(Vec::new()),
            decodes,
            seed: OnceLock::new(),
            jobs: AtomicUsize::new(0),
            profile: profile.map(Mutex::new),
        }
    }

    fn node(&self, task: usize) -> &TaskNode {
        &self.slots.task_nodes[task / 3][task % 3]
    }

    /// Fix the shot's decoder seed; later inputs carry the same one.
    pub fn set_seed(&self, seed: Option<u64>) {
        let _ = self.seed.set(seed);
    }

    /// Whether every scheduled job has finished.
    pub fn idle(&self) -> bool {
        self.jobs.load(Ordering::Acquire) == 0
    }

    /// Start registering a task in its slot, held back until [`Self::finish_registration`].
    pub fn start_registration(&self, task: usize) {
        let node = self.node(task);
        node.remaining.store(1, Ordering::Relaxed);
        node.urgent.store(false, Ordering::Relaxed);
        let mut waiting = node.waiting.lock().unwrap();
        waiting.done = false;
        waiting.dependents.clear();
    }

    /// Make `task` wait for `source`, unless it already finished.
    pub fn wait_for_task(&self, task: usize, source: usize) {
        let mut waiting = self.node(source).waiting.lock().unwrap();
        if !waiting.done {
            waiting.dependents.push(task);
            self.node(task).remaining.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Run `task` before other ready work, as a readout waits for it.
    pub fn mark_urgent(&self, task: usize) {
        self.node(task).urgent.store(true, Ordering::Relaxed);
    }

    /// Make `task` wait for an input, which the owner satisfies once written.
    pub fn wait_for_input(&self, task: usize) {
        self.node(task).remaining.fetch_add(1, Ordering::Relaxed);
    }

    /// Finish registering `task`; it runs once its prerequisites are met.
    pub fn finish_registration(self: &Arc<Self>, task: usize) {
        self.satisfy(task, Cause::Register);
    }

    /// Meet one prerequisite of `task`, scheduling it once none remain.
    pub fn satisfy(self: &Arc<Self>, task: usize, cause: Cause) {
        if self.enqueue_if_ready(task, cause) {
            self.start_job();
        }
    }

    /// Satisfy the input prerequisites of `tasks` together, then start a job
    /// per worker that has work: a measurement batch readies many syndromes at
    /// once, and queuing them all first lets jobs group them by check type.
    pub fn satisfy_inputs(self: &Arc<Self>, tasks: impl IntoIterator<Item = usize>) {
        let readied = tasks
            .into_iter()
            .filter(|&task| self.enqueue_if_ready(task, Cause::Input))
            .count();
        for _ in 0..readied.min(self.workers) {
            self.start_job();
        }
    }

    /// Meet one prerequisite of `task`, queuing it once none remain; whether it was queued.
    fn enqueue_if_ready(&self, task: usize, cause: Cause) -> bool {
        if self.node(task).remaining.fetch_sub(1, Ordering::AcqRel) != 1 {
            return false;
        }
        if let Some(profile) = &self.profile {
            profile.lock().unwrap().ready(task, cause);
        }
        let urgent = self.node(task).urgent.load(Ordering::Relaxed);
        if task % 3 == SYNDROME {
            let kind = self.slots.check_type_id(task / 3);
            let mut syndromes = self.syndromes.lock().unwrap();
            if let Some(queue) = syndromes
                .iter_mut()
                .find(|queue| queue.urgent == urgent && queue.kind == kind)
            {
                queue.tasks.push_back(task);
            } else {
                syndromes.push(SyndromeQueue {
                    urgent,
                    kind,
                    tasks: VecDeque::from([task]),
                });
            }
        } else {
            self.ready[usize::from(!urgent)][task % 3].lock().unwrap().push_back(task);
        }
        true
    }

    /// Start a draining job unless every worker already runs one.
    fn start_job(self: &Arc<Self>) {
        let mut jobs = self.jobs.load(Ordering::Acquire);
        loop {
            if jobs >= self.workers {
                return;
            }
            match self
                .jobs
                .compare_exchange_weak(jobs, jobs + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(current) => jobs = current,
            }
        }
        let this = Arc::clone(self);
        self.executor.spawn(move || {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| this.drain())).is_err() {
                this.jobs.fetch_sub(1, Ordering::AcqRel);
                this.state.fail("a block worker job panicked".into());
            }
        });
    }

    /// Run ready work until none is left. A task readied while this job stops
    /// either sees the job count below the worker count and starts a job, or is
    /// found by the final check here.
    fn drain(self: &Arc<Self>) {
        loop {
            while self.run_ready_work() {}
            self.jobs.fetch_sub(1, Ordering::AcqRel);
            if !self.has_ready() {
                return;
            }
            if self.jobs.fetch_add(1, Ordering::AcqRel) >= self.workers {
                self.jobs.fetch_sub(1, Ordering::AcqRel);
                return;
            }
        }
    }

    fn has_ready(&self) -> bool {
        !self.state.cancelled.load(Ordering::Acquire)
            && (self.ready.iter().flatten().any(|queue| !queue.lock().unwrap().is_empty())
                || self.syndromes.lock().unwrap().iter().any(|queue| !queue.tasks.is_empty()))
    }

    /// Mark `task` complete, satisfy the tasks waiting for it, and release what it held.
    pub fn complete(self: &Arc<Self>, task: usize) -> Result<(), String> {
        let slot = task / 3;
        if let Some(profile) = &self.profile {
            profile.lock().unwrap().complete(slot, task % 3);
        }
        if task % 3 == FRAME {
            let (readouts, count, required_input) = self.slots.readouts_message(slot)?;
            let reply = self.slots.replies[slot]
                .lock()
                .unwrap()
                .take()
                .ok_or("a frame finished without a decode request")?;
            reply.send(Ok(readouts));
            if count > 0
                && let Some(profile) = &self.profile
            {
                profile.lock().unwrap().readout(slot, required_input);
            }
        }
        let node = self.node(task);
        let dependents = {
            let mut waiting = node.waiting.lock().unwrap();
            waiting.done = true;
            std::mem::take(&mut waiting.dependents)
        };
        for dependent in dependents {
            self.satisfy(dependent, Cause::Task(task));
        }
        // Last: once nothing keeps the slot, the owner may reuse it.
        self.slots.release_task(task)
    }

    fn pop(&self, urgency: usize, kind: usize) -> Option<usize> {
        self.ready[urgency][kind].lock().unwrap().pop_front()
    }

    fn fail(&self, task: usize, message: &str) {
        self.state
            .fail(format!("{} failed: {message}", self.slots.describe_task(task)));
    }

    /// Run the most urgent ready work; false when there was none.
    fn run_ready_work(self: &Arc<Self>) -> bool {
        if self.state.cancelled.load(Ordering::Acquire) {
            return false;
        }
        if let Some(task) = self.pop(0, FRAME).or_else(|| self.pop(0, WINDOW)).or_else(|| {
            if self
                .syndromes
                .lock()
                .unwrap()
                .iter()
                .any(|queue| queue.urgent && !queue.tasks.is_empty())
            {
                None
            } else {
                self.pop(1, FRAME).or_else(|| self.pop(1, WINDOW))
            }
        }) {
            let run = || {
                if task % 3 == WINDOW {
                    tasks::window(&self.slots, task / 3, self.seed.get().copied().flatten())
                } else {
                    tasks::frame(&self.slots, task / 3).map(|()| None)
                }
            };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                Ok(Ok(None)) => {
                    if let Err(error) = self.complete(task) {
                        self.state.fail(error);
                    }
                }
                Ok(Ok(Some(decode))) => {
                    if self.decodes.send(decode).is_ok() {
                        self.state.wake();
                    }
                }
                Ok(Err(status)) => self.fail(task, status.message()),
                Err(_) => self.fail(task, "block worker panicked"),
            }
            return true;
        }
        let batch: Vec<usize> = {
            let mut syndromes = self.syndromes.lock().unwrap();
            let Some(queue) = syndromes
                .iter_mut()
                .filter(|queue| !queue.tasks.is_empty())
                .max_by_key(|queue| (queue.urgent, queue.tasks.len()))
            else {
                return false;
            };
            let count = queue.tasks.len().min(SYNDROME_BATCH);
            queue.tasks.drain(..count).map(|task| task / 3).collect()
        };
        let first = 3 * batch[0] + SYNDROME;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tasks::syndromes(&self.slots, &batch))) {
            Ok(Ok(())) => {
                for slot in batch {
                    if let Err(error) = self.complete(3 * slot + SYNDROME) {
                        self.state.fail(error);
                    }
                }
            }
            Ok(Err(status)) => self.fail(first, status.message()),
            Err(_) => self.fail(first, "block worker panicked"),
        }
        true
    }
}
