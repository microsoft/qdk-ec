//! CPU workers for compiled dataflow tasks.
//!
//! Parked workers sleep between tasks; each wakeup then pays the OS scheduler
//! and the CPU's idle-state exit latency, which can approach a millisecond on
//! desktop processors. Spinning workers poll a shared queue on dedicated CPUs
//! instead, trading those CPUs' idle time for a bounded task handoff.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(super) struct Queue {
    jobs: Mutex<VecDeque<Job>>,
    queued: AtomicUsize,
    stopping: AtomicBool,
}

pub(super) enum Executor {
    Park(rayon::ThreadPool),
    Spin {
        queue: Arc<Queue>,
        workers: Vec<JoinHandle<()>>,
    },
}

impl Executor {
    /// Start `threads` workers, optionally bound to `cpus`.
    ///
    /// # Errors
    /// Fails if a worker thread cannot start.
    pub fn new(threads: usize, cpus: Option<Vec<usize>>, spin: bool) -> std::io::Result<Self> {
        let bind = move || {
            if let Some(cpus) = &cpus {
                crate::misc::topology::bind_current_thread(cpus).expect("cannot bind compiled worker CPUs");
            }
        };
        if !spin {
            return rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("deq-fast-{index}"))
                .start_handler(move |_| bind())
                .build()
                .map(Self::Park)
                .map_err(std::io::Error::other);
        }
        let queue = Arc::new(Queue::default());
        let bind = Arc::new(bind);
        let workers = (0..threads)
            .map(|index| {
                let queue = Arc::clone(&queue);
                let bind = Arc::clone(&bind);
                std::thread::Builder::new().name(format!("deq-fast-{index}")).spawn(move || {
                    bind();
                    spin_worker(&queue);
                })
            })
            .collect::<std::io::Result<_>>()?;
        Ok(Self::Spin { queue, workers })
    }

    pub fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        match self {
            Self::Park(pool) => pool.spawn(job),
            Self::Spin { queue, .. } => {
                queue.jobs.lock().unwrap().push_back(Box::new(job));
                queue.queued.fetch_add(1, Ordering::Release);
            }
        }
    }
}

fn spin_worker(queue: &Queue) {
    while !queue.stopping.load(Ordering::Acquire) {
        if queue
            .queued
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| count.checked_sub(1))
            .is_ok()
        {
            let job = queue.jobs.lock().unwrap().pop_front().expect("a reserved job is queued");
            job();
        } else {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        if let Self::Spin { queue, workers } = self {
            queue.stopping.store(true, Ordering::Release);
            for worker in workers.drain(..) {
                let _ = worker.join();
            }
        }
    }
}
