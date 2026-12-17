//! CPU workers for block dataflow tasks.
//!
//! Idle workers poll the shared queue for `idle_spin`, then sleep until a job
//! arrives. Polling avoids the OS wakeup and CPU idle-state exit latency of a
//! sleeping worker, which can approach a millisecond on desktop processors,
//! but uses the CPU; a zero spin sleeps at once, and sleeping stops an idle
//! coordinator from burning its CPUs.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Jobs {
    jobs: VecDeque<Job>,
    sleeping: usize,
}

#[derive(Default)]
struct Queue {
    jobs: Mutex<Jobs>,
    /// Jobs queued and not yet reserved, read by polling workers without the lock.
    queued: AtomicUsize,
    available: Condvar,
    stopping: AtomicBool,
}

impl Queue {
    /// Reserve a queued job, if any.
    fn reserve(&self) -> bool {
        self.queued
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| count.checked_sub(1))
            .is_ok()
    }
}

/// Where the workers run.
pub(super) enum Placement {
    /// On the creating thread's CPUs.
    Inherit,
    /// Together on these CPUs.
    Shared(Vec<usize>),
    /// Each on its own CPU, in order.
    Each(Vec<usize>),
}

pub(super) struct Executor {
    queue: Arc<Queue>,
    workers: Vec<JoinHandle<()>>,
}

impl Executor {
    /// Start `threads` workers, placed by `placement`, that poll for
    /// `idle_spin` before sleeping.
    ///
    /// # Errors
    /// Fails if a worker thread cannot start.
    pub fn new(threads: usize, placement: Placement, idle_spin: Duration) -> std::io::Result<Self> {
        let queue = Arc::new(Queue::default());
        let workers = (0..threads)
            .map(|index| {
                let queue = Arc::clone(&queue);
                let cpus = match &placement {
                    Placement::Inherit => None,
                    Placement::Shared(cpus) => Some(cpus.clone()),
                    Placement::Each(cpus) => Some(vec![cpus[index % cpus.len()]]),
                };
                std::thread::Builder::new().name(format!("deq-fast-{index}")).spawn(move || {
                    if let Some(cpus) = cpus {
                        crate::misc::topology::bind_current_thread(&cpus).expect("cannot bind block worker CPUs");
                    }
                    work(&queue, idle_spin);
                })
            })
            .collect::<std::io::Result<_>>()?;
        Ok(Self { queue, workers })
    }

    pub fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        let mut jobs = self.queue.jobs.lock().unwrap();
        jobs.jobs.push_back(Box::new(job));
        self.queue.queued.fetch_add(1, Ordering::Release);
        if jobs.sleeping != 0 {
            self.queue.available.notify_one();
        }
    }
}

fn work(queue: &Queue, idle_spin: Duration) {
    while !queue.stopping.load(Ordering::Acquire) {
        let reserved = queue.reserve()
            || crate::misc::sync::spin_for(idle_spin, || {
                if queue.reserve() {
                    Some(true)
                } else {
                    queue.stopping.load(Ordering::Acquire).then_some(false)
                }
            }) == Some(true);
        if reserved {
            let job = queue.jobs.lock().unwrap().jobs.pop_front().expect("a reserved job is queued");
            job();
            continue;
        }
        let mut jobs = queue.jobs.lock().unwrap();
        while queue.queued.load(Ordering::Acquire) == 0 && !queue.stopping.load(Ordering::Acquire) {
            jobs.sleeping += 1;
            jobs = queue.available.wait(jobs).unwrap();
            jobs.sleeping -= 1;
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        {
            let _jobs = self.queue.jobs.lock().unwrap();
            self.queue.stopping.store(true, Ordering::Release);
            self.queue.available.notify_all();
        }
        // A job may drop the last reference on a worker, which cannot join itself.
        let current = std::thread::current().id();
        for worker in self.workers.drain(..) {
            if worker.thread().id() != current {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sleeping(queue: &Queue) -> usize {
        queue.jobs.lock().unwrap().sleeping
    }

    fn wait_until(condition: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(std::time::Instant::now() < deadline, "timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn sleeping_workers_are_counted_while_they_wait_and_dropping_joins_them() {
        let executor = Executor::new(1, Placement::Inherit, Duration::ZERO).unwrap();
        let queue = Arc::clone(&executor.queue);
        wait_until(|| sleeping(&queue) == 1);
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        let (started, running) = std::sync::mpsc::channel();
        executor.spawn({
            let queue = Arc::clone(&queue);
            move || {
                started.send(sleeping(&queue)).unwrap();
                blocked.recv().unwrap();
            }
        });
        assert_eq!(running.recv_timeout(Duration::from_secs(5)).unwrap(), 0);
        let dropping = std::thread::spawn(move || drop(executor));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!dropping.is_finished(), "dropping waits for the running job");
        release.send(()).unwrap();
        dropping.join().unwrap();
        assert_eq!(Arc::strong_count(&queue), 1, "dropping joins every worker");
    }
}
