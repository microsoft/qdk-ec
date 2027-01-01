//! A machine for callers on other threads, which wait for their outcomes with `await` or block.

use super::library::GadgetLibrary;
use super::operation::{Operation, Place, Placed, Placing, Qubit};
use super::outcomes::{Idling, Outcomes};
use super::partition::total;
use super::work::{Delivery, Patches, Record, Work};
use super::{LiveError, Result, invalid};
use crate::misc::clock::{Clock, Cycle};
use crate::misc::topology::bind_current_thread;
use hashbrown::HashMap;
use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::{Context, Poll};
use std::thread::{JoinHandle, Thread};
use std::time::Duration;
use tokio::sync::oneshot;

/// How a [`Machine`] runs.
#[derive(Clone, Debug)]
pub struct MachineOptions {
    /// The qubits that each thread simulates. Together, they are those from 0 on, each of them once.
    pub partitions: Vec<Vec<Qubit>>,
    /// The CPU for each of these threads, or nothing to let the system choose.
    pub cpus: Vec<usize>,
    /// How many operations each thread can have on their way, from their request until their last cycle is over. Idle gadgets that
    /// are inserted do not count.
    pub capacity: usize,
}

impl MachineOptions {
    /// One thread for so many qubits, with room for 4,096 operations.
    #[must_use]
    pub fn new(qubits: u32) -> Self {
        Self {
            partitions: vec![(0..qubits).map(Qubit).collect()],
            cpus: vec![],
            capacity: 4096,
        }
    }
}

/// A machine that anyone can ask for operations, from any thread and any async runtime. Clones are the same machine.
///
/// An operation takes its place in the program in [`Self::submit`], not when somebody waits for its outcomes. Threads of the
/// machine simulate it at once and keep its outcomes until its last cycle is over.
///
/// To wake up a caller takes some microseconds, or longer on a busy computer. Programs that act on the outcomes of cycles that
/// are shorter than that should use [`super::Partition`]. To be in time, a thread of the machine does not sleep in the last half
/// of a millisecond before something is due, so it keeps a CPU busy if cycles are short. On Windows, a thread that sleeps wakes
/// up as much as 16 ms late.
///
/// A patch that nobody takes care of idles only when somebody asks for it again. After a long time, the machine has to catch up:
/// the outcomes of this operation are late. Operations on other qubits come first, but each of them can have to wait for a gadget
/// that is being sampled, and with short cycles some of them are late, too. So a program that keeps a patch should ask for idling
/// itself, and early.
///
/// ```
/// # fn example(library: &deq_runtime::jit::JitLibrary) -> deq_runtime::live::Result<()> {
/// use deq_runtime::live::{GadgetLibrary, Machine, MachineOptions, Qubit};
/// use deq_runtime::misc::clock::Clock;
/// use std::sync::Arc;
/// use std::time::{Duration, Instant};
///
/// let library = Arc::new(GadgetLibrary::new(library, 42)?);
/// let clock = Clock::stopped(Duration::from_micros(100));
/// let machine = Machine::start(library, clock, &MachineOptions::new(2))?;
/// machine.clock().start(Instant::now()); // everything is ready
/// drop(machine.apply("Prepare", &[Qubit(0)])?); // nobody needs its outcomes
/// let outcomes = machine.apply("Measure", &[Qubit(0)])?.wait()?; // or `.await?`
/// println!("{:?}: {:x?}", outcomes.placed.cycles, outcomes.words);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Machine {
    handle: Arc<Handle>,
}

/// Somebody who follows the logical state of a program, and therefore knows which logical readouts are certain.
///
/// A machine tells it every operation that somebody asks for, in an order that fits the program on every qubit. It returns the true
/// value of each logical readout of the operation, or `None` for a random one. What the caller has stated itself counts more. As
/// it is a part of the machine, a program that is tested does not see it. To know all values later, it can choose the random ones
/// itself.
///
/// It is called in [`Machine::submit`], while the program cannot go on. It must not ask its machine for anything, which returns
/// an error, and must not wait for another thread that does.
pub type Tester = Box<dyn FnMut(&Placed) -> Vec<Option<bool>> + Send>;

/// The outcomes of an operation that has its place, for whoever waits until its last cycle is over. To drop this does not withdraw
/// the operation.
#[must_use = "the operation takes place, but nobody gets its outcomes"]
pub struct Pending {
    placed: Placed,
    receiver: oneshot::Receiver<Outcomes>,
    is_taken: bool,
    shared: Arc<Shared>,
}

/// What a machine has done; see [`Machine::stop`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Statistics {
    /// Operations that somebody has asked for.
    pub operations: u64,
    /// Idle gadgets that the machine has inserted.
    pub inserted: u64,
    /// How many of both were late, and by how much at most.
    pub late: u64,
    pub latest: Duration,
    /// Cycles for which patches have waited without any gadget, and so without errors.
    pub gap: Cycle,
}

/// Lets the threads end when the last clone of the machine is gone.
struct Handle {
    shared: Arc<Shared>,
    threads: Mutex<Threads>,
}

/// Those that are running, and what the others have done.
#[derive(Default)]
struct Threads {
    running: Vec<JoinHandle<Result<Statistics>>>,
    statistics: Statistics,
}

struct Shared {
    library: Arc<GadgetLibrary>,
    clock: Clock,
    patches: Arc<Patches>,
    capacity: usize,
    tester: Option<Mutex<Tester>>,
    /// The thread in which the tester is called now, or 0.
    tested_by: AtomicUsize,
    /// The partition of every qubit, and its position there.
    seats: Vec<(usize, usize)>,
    parts: Vec<Part>,
}

/// A partition, as those see it who ask it for something.
struct Part {
    desk: Mutex<Desk>,
    /// Whether there is anything new on the desk.
    has_news: AtomicBool,
    /// Operations on their way.
    count: AtomicUsize,
    thread: OnceLock<Thread>,
}

struct Desk {
    places: Vec<Place>,
    requests: Vec<Request>,
    /// Nobody can ask for anything more.
    is_closed: bool,
}

enum Request {
    /// Nobody has a ticket for an idle gadget.
    Sample(Box<Record>, Option<Ticket>),
    /// Tell when so many cycles are over.
    Tell(Cycle, oneshot::Sender<()>),
}

/// Somebody who waits for the outcomes of an operation, and those of the idle gadgets before it until then.
struct Ticket {
    sender: oneshot::Sender<Outcomes>,
    inserted: Vec<Idling>,
}

/// The desks that a caller has locked, with the numbers of their partitions.
type Desks<'a> = Vec<(usize, MutexGuard<'a, Desk>)>;

impl Machine {
    /// Start the threads of a machine.
    ///
    /// # Errors
    /// Returns an error if the partitions do not have every qubit once, if there is not a CPU for each of them, or if the system
    /// refuses a thread or its CPU.
    pub fn start(library: Arc<GadgetLibrary>, clock: Clock, options: &MachineOptions) -> Result<Self> {
        Self::with_tester(library, clock, options, None)
    }

    /// Start the threads of a machine whose logical readouts are those that `tester` states.
    ///
    /// # Errors
    /// Returns an error like [`Self::start`].
    pub fn start_tested(
        library: Arc<GadgetLibrary>,
        clock: Clock,
        options: &MachineOptions,
        tester: Tester,
    ) -> Result<Self> {
        Self::with_tester(library, clock, options, Some(Mutex::new(tester)))
    }

    fn with_tester(
        library: Arc<GadgetLibrary>,
        clock: Clock,
        options: &MachineOptions,
        tester: Option<Mutex<Tester>>,
    ) -> Result<Self> {
        let MachineOptions {
            partitions,
            cpus,
            capacity,
        } = options;
        if !cpus.is_empty() && cpus.len() != partitions.len() {
            return invalid("a machine needs a CPU for every partition, or none");
        }
        let total = total(partitions)?;
        let mut seats = vec![(0, 0); total];
        for (part, qubits) in partitions.iter().enumerate() {
            for (position, qubit) in qubits.iter().enumerate() {
                seats[qubit.index()] = (part, position);
            }
        }
        let shared = Arc::new(Shared {
            library,
            clock,
            patches: Patches::new(total),
            capacity: *capacity,
            tester,
            tested_by: AtomicUsize::new(0),
            seats,
            parts: partitions.iter().map(|qubits| Part::new(qubits.len())).collect(),
        });
        // If anything fails, to drop this ends the threads that have started.
        let machine = Self {
            handle: Arc::new(Handle {
                shared: Arc::clone(&shared),
                threads: Mutex::default(),
            }),
        };
        for index in 0..shared.parts.len() {
            let (own, cpu) = (Arc::clone(&shared), cpus.get(index).copied());
            let (tell, told) = std::sync::mpsc::channel();
            let body = move || {
                let bound = cpu.map_or(Ok(()), |cpu| bind_current_thread(&[cpu]));
                let is_bound = bound.is_ok();
                let _ = tell.send(bound);
                if is_bound { own.run(index) } else { Ok(Statistics::default()) }
            };
            let thread = std::thread::Builder::new()
                .name(format!("deq-live-{index}"))
                .spawn(body)
                .map_err(LiveError::Thread)?;
            let _ = shared.parts[index].thread.set(thread.thread().clone());
            machine.handle.threads().running.push(thread);
            let start = told.recv().unwrap_or_else(|_| Err(std::io::Error::other("it has ended")));
            start.map_err(LiveError::Thread)?;
        }
        Ok(machine)
    }

    /// The gadgets.
    #[must_use]
    pub fn library(&self) -> &Arc<GadgetLibrary> {
        &self.handle.shared.library
    }

    /// The clock.
    #[must_use]
    pub fn clock(&self) -> &Clock {
        &self.handle.shared.clock
    }

    /// Ask for the gadget with this name as soon as possible; see [`Self::submit`].
    ///
    /// # Errors
    /// Returns an error if there is no such gadget, or like [`Self::submit`].
    pub fn apply(&self, gadget: &str, qubits: &[Qubit]) -> Result<Pending> {
        self.submit(&Operation::new(self.library().gadget(gadget)?, qubits))
    }

    /// Give an operation its place in the program, after all earlier ones on its qubits. It cannot be withdrawn.
    ///
    /// # Errors
    /// Returns an error if the operation does not fit, if a qubit is busy, if too many operations are on their way, if the tester
    /// does not state every readout, or if the machine has stopped. Nothing has changed then.
    pub fn submit(&self, operation: &Operation<'_>) -> Result<Pending> {
        let shared = &*self.handle.shared;
        shared.check()?;
        let mut desks = shared.lock(operation.qubits);
        let mut placing = Placing::default();
        placing.find(
            operation,
            &shared.library,
            shared.seats.len(),
            |qubit| {
                let (desk, position) = shared.locate(&desks, qubit);
                Ok(desks[desk].1.places[position])
            },
            || shared.clock.next(),
        )?;
        let (home, _) = shared.locate(&desks, operation.qubits[operation.home]);
        let part = &shared.parts[desks[home].0];
        if desks[home].1.is_closed {
            return Err(shared.patches.reason());
        }
        if part.count.load(Ordering::Relaxed) >= shared.capacity {
            return Err(LiveError::Full);
        }
        let (mut idling, mut last) = (vec![], Box::new(Record::new()));
        let places = placing.take(operation, |operation, start, places, idles| {
            let mut record = Box::new(Record::new());
            let total = shared.seats.len();
            record.fill(operation, start, &shared.library, places, total, idles);
            if idles.is_some() {
                idling.push(record);
            } else {
                last = record;
            }
        });
        // The desks are still locked, so operations on the same qubits come to the tester in their order.
        if let Some(tester) = &shared.tester {
            let mut tester = tester.lock().unwrap_or_else(PoisonError::into_inner);
            let _call = TesterCall::new(&shared.tested_by);
            last.state(&shared.library, tester(&last.placed))?;
        }
        for (&qubit, &place) in operation.qubits.iter().zip(places) {
            let (desk, position) = shared.locate(&desks, qubit);
            desks[desk].1.places[position] = place;
        }
        part.count.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = oneshot::channel();
        let (placed, ticket) = (
            last.placed.clone(),
            Ticket {
                sender,
                inserted: vec![],
            },
        );
        let requests = &mut desks[home].1.requests;
        for mut record in idling {
            record.before = placed.id;
            requests.push(Request::Sample(record, None));
        }
        requests.push(Request::Sample(last, Some(ticket)));
        drop(desks);
        part.call();
        Ok(Pending {
            placed,
            receiver,
            is_taken: false,
            shared: Arc::clone(&self.handle.shared),
        })
    }

    /// The first cycle that no operation on a qubit takes.
    ///
    /// # Errors
    /// Returns an error if the machine does not have the qubit.
    pub fn free(&self, qubit: Qubit) -> Result<Cycle> {
        let shared = &self.handle.shared;
        shared.refuse_tester()?;
        let Some(&(part, position)) = shared.seats.get(qubit.index()) else {
            return invalid(format!("the machine has no qubit {}", qubit.0));
        };
        Ok(shared.parts[part].lock().places[position].free)
    }

    /// Wait until `over` cycles are over, without blocking the thread.
    ///
    /// # Errors
    /// Returns an error if the machine stops before. It does not go on only because somebody waits for a cycle.
    pub async fn wait(&self, over: Cycle) -> Result<()> {
        let shared = &self.handle.shared;
        shared.check()?;
        let receiver = {
            // If nobody takes the sender, its end tells that.
            let (sender, receiver) = oneshot::channel();
            if let Some(part) = shared.parts.first() {
                let mut desk = part.lock();
                if !desk.is_closed {
                    desk.requests.push(Request::Tell(over, sender));
                }
                drop(desk);
                part.call();
            }
            receiver
        };
        receiver.await.map_err(|_| shared.patches.reason())
    }

    /// Wait until the qubits are busy for `ahead` more cycles at most, for a program that could ask for its operations much faster
    /// than the machine does them.
    ///
    /// # Errors
    /// Returns an error if the machine does not have a qubit, or if it stops before.
    pub async fn room(&self, qubits: &[Qubit], ahead: Cycle) -> Result<()> {
        let mut free = 0;
        for &qubit in qubits {
            free = free.max(self.free(qubit)?);
        }
        self.wait(free.saturating_sub(ahead)).await
    }

    /// End the machine, for all its clones, after all operations that somebody has asked for. Blocks until then, so an async task
    /// should not call it.
    ///
    /// # Errors
    /// Returns the error because of which the machine has stopped already, if there was one.
    ///
    /// # Panics
    /// Panics with the panic of a thread of the machine, if there was one and nobody has seen it yet.
    pub fn stop(self) -> Result<Statistics> {
        let shared = &self.handle.shared;
        shared.refuse_tester()?;
        shared.close();
        // Of several callers, the others wait here for the first one.
        let mut threads = self.handle.threads();
        if threads.running.is_empty() {
            shared.patches.check()?;
            return Ok(threads.statistics.clone());
        }
        let results: Vec<_> = threads.running.drain(..).map(JoinHandle::join).collect();
        let mut all = Ok(Statistics::default());
        for result in results {
            let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            all = match (all, result) {
                (Ok(all), Ok(one)) => Ok(all.and(&one)),
                // The thread with the error itself knows more than those that it has stopped.
                (Err(LiveError::Stopped(_)) | Ok(_), Err(error)) | (Err(error), _) => Err(error),
            };
        }
        if let Ok(all) = &all {
            threads.statistics = all.clone();
        }
        all
    }
}

impl Handle {
    fn threads(&self) -> MutexGuard<'_, Threads> {
        self.threads.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.shared.close();
    }
}

impl Part {
    fn new(qubits: usize) -> Self {
        Self {
            desk: Mutex::new(Desk {
                places: vec![Place::default(); qubits],
                requests: vec![],
                is_closed: false,
            }),
            has_news: AtomicBool::new(false),
            count: AtomicUsize::new(0),
            thread: OnceLock::new(),
        }
    }

    /// Nobody leaves the desk half done, not even in a panic.
    fn lock(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Let its thread look at the desk.
    fn call(&self) {
        self.has_news.store(true, Ordering::Release);
        if let Some(thread) = self.thread.get() {
            thread.unpark();
        }
    }
}

/// Takes care that nobody waits for a thread that is gone.
struct Ending<'a> {
    shared: &'a Shared,
    index: usize,
}

impl Drop for Ending<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.shared.patches.fail("one of its threads has panicked");
        }
        let mut desk = self.shared.parts[self.index].lock();
        desk.is_closed = true;
        // To drop the requests tells those who wait.
        let requests = std::mem::take(&mut desk.requests);
        drop(desk);
        drop(requests);
        // The others may wait for patches from here.
        self.shared.parts.iter().for_each(Part::call);
    }
}

/// A call of the tester, for as long as it takes.
struct TesterCall<'a>(&'a AtomicUsize);

impl<'a> TesterCall<'a> {
    fn new(tested_by: &'a AtomicUsize) -> Self {
        tested_by.store(this_thread(), Ordering::Relaxed);
        Self(tested_by)
    }
}

impl Drop for TesterCall<'_> {
    fn drop(&mut self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

/// A number that no other thread has at the same time, and never 0.
fn this_thread() -> usize {
    thread_local!(static PLACE: u8 = const { 0 });
    PLACE.with(|place| std::ptr::from_ref(place).addr())
}

impl Shared {
    /// Whether the machine is there for this caller. The tester is called while others wait for it, so it would wait forever.
    fn check(&self) -> Result<()> {
        self.refuse_tester()?;
        self.patches.check()
    }

    fn refuse_tester(&self) -> Result<()> {
        // Only this thread can have written its own number.
        if self.tested_by.load(Ordering::Relaxed) == this_thread() {
            return invalid("a tester cannot ask its own machine for anything");
        }
        Ok(())
    }

    /// Lock the desks for these qubits. All callers do this in the same order.
    fn lock(&self, qubits: &[Qubit]) -> Desks<'_> {
        let seats = qubits.iter().filter_map(|qubit| self.seats.get(qubit.index()));
        let mut parts: Vec<usize> = seats.map(|&(part, _)| part).collect();
        parts.sort_unstable();
        parts.dedup();
        parts.into_iter().map(|part| (part, self.parts[part].lock())).collect()
    }

    /// Which of the locked desks has a qubit, and where.
    fn locate(&self, desks: &Desks<'_>, qubit: Qubit) -> (usize, usize) {
        let (part, position) = self.seats[qubit.index()];
        let desk = desks.iter().position(|desk| desk.0 == part);
        (desk.expect("a desk that is locked"), position)
    }

    fn close(&self) {
        for part in &self.parts {
            part.lock().is_closed = true;
            part.call();
        }
    }

    /// What the thread of a partition does.
    fn run(&self, index: usize) -> Result<Statistics> {
        // Callers see the reason for the end of their wait, so it has to be there before the server drops their tickets.
        let mut server = Server::new(self, index);
        let _ending = Ending { shared: self, index };
        let result = server.serve();
        if let Err(error) = &result {
            self.patches.fail(error.to_string());
        }
        result
    }
}

/// Those who wait for a cycle.
#[derive(Default)]
struct Alarms {
    /// By cycle, with a number that makes them different.
    senders: BTreeMap<(Cycle, u64), oneshot::Sender<()>>,
    count: u64,
}

impl Alarms {
    fn add(&mut self, over: Cycle, sender: oneshot::Sender<()>) {
        // Now and then, remove those for which nobody waits any more.
        if self.count.is_multiple_of(64) {
            self.senders.retain(|_, sender| !sender.is_closed());
        }
        self.senders.insert((over, self.count), sender);
        self.count += 1;
    }

    fn next(&self) -> Option<Cycle> {
        self.senders.keys().next().map(|&(over, _)| over)
    }

    /// Tell everyone who waits until at most `over` cycles are over.
    fn ring(&mut self, over: Cycle) {
        while let Some(alarm) = self.senders.first_entry().filter(|alarm| alarm.key().0 <= over) {
            // It is fine if nobody waits any more.
            let _ = alarm.remove().send(());
        }
    }
}

/// The thread of a partition at work.
struct Server<'a> {
    shared: &'a Shared,
    part: &'a Part,
    work: Work,
    /// By operation.
    tickets: HashMap<u64, Ticket>,
    alarms: Alarms,
    statistics: Statistics,
    requests: Vec<Request>,
    is_closed: bool,
}

impl<'a> Server<'a> {
    fn new(shared: &'a Shared, index: usize) -> Self {
        Self {
            shared,
            part: &shared.parts[index],
            work: Work::new(Arc::clone(&shared.patches)),
            tickets: HashMap::new(),
            alarms: Alarms::default(),
            statistics: Statistics::default(),
            requests: vec![],
            is_closed: false,
        }
    }

    fn serve(&mut self) -> Result<Statistics> {
        let Shared {
            library, clock, patches, ..
        } = self.shared;
        loop {
            patches.check()?;
            self.look();
            let has_sampled = self.work.sample(library, clock, Cycle::MAX, &mut ())?;
            self.deliver();
            if has_sampled {
                continue;
            }
            let unsampled = self.work.unsampled();
            if self.is_closed && unsampled.is_none() && self.work.next_due().is_none() {
                // To drop the alarms tells those who wait for a cycle.
                return Ok(std::mem::take(&mut self.statistics));
            }
            let look = unsampled.map(|start| start.saturating_sub(Work::AHEAD));
            if look.is_some_and(|look| clock.now() >= look) {
                // Another thread is about to leave a patch.
                std::thread::yield_now();
                continue;
            }
            let next = [look, self.work.next_due(), self.alarms.next()];
            let next = next.into_iter().flatten().min();
            clock.park(next, || self.part.has_news.load(Ordering::Relaxed));
        }
    }

    /// Take what is new on the desk.
    fn look(&mut self) {
        if !self.part.has_news.swap(false, Ordering::Acquire) {
            return;
        }
        let mut desk = self.part.lock();
        std::mem::swap(&mut self.requests, &mut desk.requests);
        self.is_closed = desk.is_closed;
        drop(desk);
        for request in self.requests.drain(..) {
            match request {
                Request::Sample(record, ticket) => {
                    self.statistics.count(&record);
                    if let Some(ticket) = ticket {
                        self.tickets.insert(record.placed.id, ticket);
                    }
                    self.work.insert(*record);
                }
                Request::Tell(over, sender) => self.alarms.add(over, sender),
            }
        }
    }

    /// Hand out everything that is due.
    fn deliver(&mut self) {
        let (tickets, statistics, part) = (&mut self.tickets, &mut self.statistics, self.part);
        let step = self.shared.seats.len() as u64;
        let received = self.work.deliver(&self.shared.library, &self.shared.clock, |delivery| {
            if !delivery.is_complete {
                return;
            }
            let Delivery { placed, words, lost, .. } = *delivery;
            let late = delivery.latest;
            statistics.late += u64::from(!late.is_zero());
            statistics.latest = statistics.latest.max(late);
            if placed.is_inserted {
                let ticket = tickets.get_mut(&delivery.before);
                let Ticket { sender, inserted } = ticket.expect("an operation ends after its idle gadgets");
                if sender.is_closed() {
                    *inserted = vec![];
                } else {
                    Idling::add(inserted, placed, words, lost, late, step);
                }
                return;
            }
            part.count.fetch_sub(1, Ordering::Relaxed);
            let Ticket { sender, inserted } = tickets.remove(&placed.id).expect("the ticket of an operation");
            // It is fine if nobody waits for them.
            let _ = sender.send(Outcomes {
                placed: placed.clone(),
                words: words.to_vec(),
                lost: lost.to_vec(),
                late,
                inserted,
            });
        });
        self.alarms.ring(received.over);
    }
}

impl Statistics {
    fn count(&mut self, record: &Record) {
        if record.placed.is_inserted {
            self.inserted += record.gadgets();
        } else {
            self.operations += 1;
        }
        self.gap += record.placed.gap;
    }

    fn and(self, other: &Self) -> Self {
        Self {
            operations: self.operations + other.operations,
            inserted: self.inserted + other.inserted,
            late: self.late + other.late,
            latest: self.latest.max(other.latest),
            gap: self.gap + other.gap,
        }
    }
}

impl Pending {
    /// The place of the operation.
    #[must_use]
    pub fn placed(&self) -> &Placed {
        &self.placed
    }

    /// The outcomes, if the last cycle is over. They can be taken once.
    ///
    /// # Errors
    /// Returns an error if the machine has stopped before, or if they have been taken.
    pub fn try_take(&mut self) -> Result<Option<Outcomes>> {
        if self.is_taken {
            return Err(LiveError::Taken);
        }
        match self.receiver.try_recv() {
            Ok(outcomes) => {
                self.is_taken = true;
                Ok(Some(outcomes))
            }
            Err(oneshot::error::TryRecvError::Empty) => Ok(None),
            Err(oneshot::error::TryRecvError::Closed) => Err(self.shared.patches.reason()),
        }
    }

    /// Block until the last cycle is over.
    ///
    /// # Errors
    /// Returns an error if the machine has stopped before, or if the outcomes have been taken.
    ///
    /// # Panics
    /// Panics in an async task, which should use `await`.
    pub fn wait(self) -> Result<Outcomes> {
        self.shared.refuse_tester()?;
        if self.is_taken {
            return Err(LiveError::Taken);
        }
        self.receiver.blocking_recv().map_err(|_| self.shared.patches.reason())
    }
}

impl std::fmt::Debug for Pending {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut pending = formatter.debug_struct("Pending");
        pending.field("placed", &self.placed).finish_non_exhaustive()
    }
}

impl Future for Pending {
    type Output = Result<Outcomes>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if self.is_taken {
            return Poll::Ready(Err(LiveError::Taken));
        }
        let outcomes = std::task::ready!(Pin::new(&mut self.receiver).poll(context));
        self.is_taken = true;
        Poll::Ready(outcomes.map_err(|_| self.shared.patches.reason()))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_machine_test.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/live_stress_test.rs"]
mod stress_tests;
