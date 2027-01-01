//! A decoder with a deadline around any other decoder.
//!
//! The deadline counts from the call of the decoder, so it includes the time in which the request waits for a free solver. A
//! correction that is not there in time is replaced by the empty one, as if no error had happened. A search that has begun
//! goes on in the background, since most solvers cannot be interrupted: its solver stays busy until it is done. With
//! `pools`, it is then reused, and with `parallel`, it is dropped. The wrapped decoder therefore needs more solvers than
//! there are requests at a time, and best has them from the beginning (`prebuild`). A request that no solver has taken by
//! its deadline is withdrawn.
//!
//! The empty correction does not explain the syndrome, and says so (`gave_up`). Coordinators report its gadgets as
//! `uncorrected`.

use crate::controller::ParseByName;
use crate::decoder::blackbox_decoder::{self, ParityFactor, black_box_decoder_server::BlackBoxDecoder};
use crate::decoder::{DecoderType, DynDecoder, SharedDecodingHypergraph};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::future::Future;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tokio::sync::oneshot;
use tonic::{Request, Response, Status};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct DeadlineDecoderConfig {
    /// name of the wrapped decoder
    pub decoder: String,
    /// configuration of the wrapped decoder, with its `parallel` or `pools`
    #[cfg_attr(feature = "cli", structdoc(skip))]
    #[serde(default)]
    pub decoder_config: serde_json::Value,
    /// microseconds from the call of the decoder until it returns the empty correction; omit to wait for every correction
    #[serde(default)]
    pub deadline_us: Option<f64>,
}

pub struct DeadlineDecoder {
    decoder: DynDecoder,
    alarms: Option<Alarms>,
}

impl DeadlineDecoder {
    /// Wrap the decoder that the configuration names.
    ///
    /// # Panics
    /// Panics on an invalid configuration.
    #[must_use]
    pub fn new(config: serde_json::Value) -> Self {
        let mut config: DeadlineDecoderConfig =
            serde_json::from_value(config).unwrap_or_else(|error| panic!("invalid deadline decoder configuration: {error}"));
        let decoder = DecoderType::from_name(&config.decoder)
            .unwrap_or_else(|| panic!("a deadline needs a decoder, not {:?}", config.decoder));
        if config.decoder_config.is_null() {
            config.decoder_config = serde_json::json!({});
        }
        let deadline = config.deadline_us.map(|deadline_us| {
            Duration::try_from_secs_f64(deadline_us / 1e6)
                .unwrap_or_else(|error| panic!("deadline_us {deadline_us}: {error}"))
        });
        Self::around(decoder.create(config.decoder_config), deadline)
    }

    /// Give `decoder` a deadline, or none.
    #[must_use]
    pub fn around(decoder: DynDecoder, deadline: Option<Duration>) -> Self {
        Self {
            decoder,
            alarms: deadline.map(Alarms::new),
        }
    }

    /// The wrapped decoder.
    #[must_use]
    pub fn decoder(&self) -> &DynDecoder {
        &self.decoder
    }

    pub(crate) async fn decode_shared(
        &self,
        hypergraph: Arc<SharedDecodingHypergraph>,
        syndrome: crate::util::BitVector,
        loss: Option<blackbox_decoder::LossInfo>,
        decoder_seed: Option<u64>,
    ) -> Result<ParityFactor, Status> {
        self.in_time(Box::pin(self.decoder.decode_shared(hypergraph, syndrome, loss, decoder_seed)))
            .await
    }

    #[cfg(feature = "cli")]
    #[must_use]
    pub fn add_service(self: &Arc<Self>, router: tonic::transport::server::Router) -> tonic::transport::server::Router {
        router.add_service(
            blackbox_decoder::black_box_decoder_server::BlackBoxDecoderServer::from_arc(Arc::clone(self))
                .max_decoding_message_size(usize::MAX),
        )
    }

    /// The correction, or the empty one if it takes too long.
    async fn in_time(&self, decoding: impl Future<Output = Result<ParityFactor, Status>>) -> Result<ParityFactor, Status> {
        let Some(alarms) = &self.alarms else {
            return decoding.await;
        };
        let alarm = alarms.set();
        tokio::select! {
            biased;
            correction = decoding => correction,
            // Dropping `decoding` withdraws the request if no solver has it, and otherwise only its answer.
            _ = alarm => Ok(ParityFactor {
                gave_up: true,
                ..Default::default()
            }),
        }
    }
}

#[tonic::async_trait]
impl BlackBoxDecoder for DeadlineDecoder {
    async fn get_capabilities(&self, _: Request<()>) -> Result<Response<blackbox_decoder::DecoderCapabilities>, Status> {
        Ok(Response::new(self.decoder.features().to_proto()))
    }

    async fn decode(&self, request: Request<blackbox_decoder::DecodingProblem>) -> Result<Response<ParityFactor>, Status> {
        self.in_time(self.decoder.decode(request.into_inner()))
            .await
            .map(Response::new)
    }

    async fn load_hypergraph(
        &self,
        request: Request<blackbox_decoder::DecodingHypergraph>,
    ) -> Result<Response<blackbox_decoder::LoadHypergraphResponse>, Status> {
        self.decoder.load_hypergraph(request.into_inner()).await.map(Response::new)
    }

    async fn decode_loaded(
        &self,
        request: Request<blackbox_decoder::LoadedDecodingProblem>,
    ) -> Result<Response<ParityFactor>, Status> {
        self.in_time(self.decoder.decode_loaded(request.into_inner()))
            .await
            .map(Response::new)
    }

    /// Also waits for the searches in the background.
    async fn reset(&self, request: Request<blackbox_decoder::ResetRequest>) -> Result<Response<()>, Status> {
        self.decoder.reset(request.into_inner()).await.map(Response::new)
    }
}

/// Before an alarm, its thread polls the clock for this long, since a sleeping thread wakes up late. On Windows, it does so by up
/// to 16 ms, which is too long to poll, and so are alarms there.
const POLLING: Duration = Duration::from_micros(100);

/// A thread that tells after a fixed time that it has passed, to microseconds on Linux; timers of the runtime have milliseconds.
/// It runs on the CPUs of the thread that creates the decoder, and disturbs others there while it polls.
struct Alarms {
    delay: Duration,
    queue: Arc<AlarmQueue>,
}

#[derive(Default)]
struct AlarmQueue {
    alarms: Mutex<PendingAlarms>,
    changed: Condvar,
}

#[derive(Default)]
struct PendingAlarms {
    /// All have the same delay, so they are in the order of their times.
    alarms: VecDeque<(Instant, oneshot::Sender<()>)>,
    /// Whether the thread sleeps until there is an alarm. Otherwise it finds new ones by itself: waking it for every
    /// request would cost the caller more than the rest of its work.
    waiting: bool,
    closed: bool,
}

impl Alarms {
    fn new(delay: Duration) -> Self {
        let queue = Arc::<AlarmQueue>::default();
        std::thread::Builder::new()
            .name("deq-deadline".into())
            .spawn({
                let queue = Arc::clone(&queue);
                move || queue.run()
            })
            .expect("cannot start the thread of a decoder's deadline");
        Self { delay, queue }
    }

    /// Resolves once the time has passed. Drop it if it no longer matters.
    fn set(&self) -> oneshot::Receiver<()> {
        let (done, alarm) = oneshot::channel();
        let mut pending = self.queue.alarms.lock().unwrap();
        pending.alarms.push_back((Instant::now() + self.delay, done));
        if pending.waiting {
            self.queue.changed.notify_one();
        }
        alarm
    }
}

impl Drop for Alarms {
    fn drop(&mut self) {
        self.queue.alarms.lock().unwrap().closed = true;
        self.queue.changed.notify_one();
    }
}

impl AlarmQueue {
    fn run(&self) {
        let mut pending = self.alarms.lock().unwrap();
        while !pending.closed {
            while pending.alarms.front().is_some_and(|(_, done)| done.is_closed()) {
                pending.alarms.pop_front();
            }
            let Some(&(time, _)) = pending.alarms.front() else {
                pending.waiting = true;
                pending = self.changed.wait(pending).unwrap();
                pending.waiting = false;
                continue;
            };
            let left = time.saturating_duration_since(Instant::now());
            if let Some(sleep) = left.checked_sub(POLLING) {
                pending = self.changed.wait_timeout(pending, sleep).unwrap().0;
                continue;
            }
            drop(pending);
            while !time.saturating_duration_since(Instant::now()).is_zero() {
                std::hint::spin_loop();
            }
            pending = self.alarms.lock().unwrap();
            let (_, done) = pending.alarms.pop_front().expect("only this thread removes alarms");
            let _ = done.send(());
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/deadline_decoder_test.rs"]
mod tests;
