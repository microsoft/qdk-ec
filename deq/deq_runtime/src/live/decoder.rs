//! Decode the outcomes of a live program as they come.

use super::library::GadgetLibrary;
use super::operation::Placed;
use super::outcomes::{Idling, Outcomes};
use crate::bin;
use crate::controller::JitController;
use crate::coordinator::{self, Readouts};
use crate::jit::JitInstruction;
use crate::misc::bit_vector::bit_vector_len;
use crate::util::BitVector;
use hashbrown::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tonic::Status;

/// Passes the outcomes of a live program to the window coordinator, through a [`JitController`] with the same gadget library.
///
/// The program decides what it submits, so it can leave out operations that it has discarded, like failed attempts to prepare a
/// state. Every other operation has to be submitted once, in any order: a gadget waits until those are there whose patches it has
/// taken. The controller uses [`Placed::id`] as the id of a gadget and must not get gadgets from anyone else.
///
/// The coordinator replaces lost measurements with random bits. Several live runs should give it different values of
/// `loss_random_imputation_seed`, as they can get the same bits otherwise.
#[derive(Clone)]
pub struct LiveDecoder {
    shared: Arc<Shared>,
}

struct Shared {
    controller: Arc<JitController>,
    library: Arc<GadgetLibrary>,
    /// Output ports, by operation and port, that no gadget has taken yet, or for which one waits.
    ports: Mutex<HashMap<(u64, u64), Port>>,
}

enum Port {
    Ready,
    Failed,
    /// Its gadget is not there, and this one waits for it.
    Awaited(oneshot::Sender<()>),
}

impl LiveDecoder {
    /// A decoder for the gadgets of `library`, from which the library of `controller` has to be as well.
    #[must_use]
    pub fn new(controller: Arc<JitController>, library: Arc<GadgetLibrary>) -> Self {
        Self {
            shared: Arc::new(Shared {
                controller,
                library,
                ports: Mutex::default(),
            }),
        }
    }

    /// Decode an operation, together with the idle gadgets that were inserted before it. The task ends with the corrected logical
    /// readouts of the operation, which can need outcomes of later operations.
    ///
    /// # Panics
    /// Panics outside of a Tokio runtime.
    pub fn submit(&self, outcomes: Outcomes) -> JoinHandle<Result<Readouts, Status>> {
        for idle in outcomes.inserted.iter().flat_map(Idling::iter) {
            // Nobody waits for it, but an error reaches the operation that takes its patch.
            drop(tokio::spawn(Arc::clone(&self.shared).decode(
                idle.placed,
                idle.words,
                idle.lost,
            )));
        }
        tokio::spawn(Arc::clone(&self.shared).decode(outcomes.placed, outcomes.words, outcomes.lost))
    }
}

/// Tells those who wait for the output ports of a gadget that they are there or, unless it `is_ready` at the end, that they
/// never will be.
struct Announcement<'a> {
    shared: &'a Shared,
    id: u64,
    ports: u64,
    is_ready: bool,
}

impl Drop for Announcement<'_> {
    fn drop(&mut self) {
        let mut ports = self.shared.ports();
        for port in (0..self.ports).map(|port| (self.id, port)) {
            match (ports.remove(&port), self.is_ready) {
                (Some(Port::Awaited(sender)), true) => {
                    let _ = sender.send(());
                }
                // To drop the sender tells the failure.
                (Some(Port::Awaited(_)), false) => {}
                (_, true) => drop(ports.insert(port, Port::Ready)),
                (_, false) => drop(ports.insert(port, Port::Failed)),
            }
        }
    }
}

impl Shared {
    fn ports(&self) -> MutexGuard<'_, HashMap<(u64, u64), Port>> {
        self.ports.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait until the gadget with this output port is registered.
    async fn take(&self, port: (u64, u64)) -> Result<(), Status> {
        let failure = || Status::aborted(format!("gadget {} was not decoded, whose patch this one has taken", port.0));
        let receiver = {
            let mut ports = self.ports();
            match ports.remove(&port) {
                Some(Port::Ready) => return Ok(()),
                Some(Port::Failed) => return Err(failure()),
                Some(Port::Awaited(_)) => {
                    return Err(Status::invalid_argument("two operations have taken the same patch"));
                }
                None => {
                    let (sender, receiver) = oneshot::channel();
                    ports.insert(port, Port::Awaited(sender));
                    receiver
                }
            }
        };
        receiver.await.map_err(|_| failure())
    }

    async fn decode(self: Arc<Self>, placed: Placed, words: Vec<u64>, lost: Vec<u64>) -> Result<Readouts, Status> {
        let Some(gadget) = self.library.get(placed.gadget) else {
            return Err(Status::invalid_argument("the gadget is from another library"));
        };
        let mut announcement = Announcement {
            shared: &self,
            id: placed.id,
            ports: gadget.outputs.len() as u64,
            is_ready: false,
        };
        for &port in &placed.inputs {
            self.take(port).await?;
        }
        let connectors = placed.inputs.iter().map(|&(gid, port)| bin::gadget::Connector { gid, port });
        let instruction = JitInstruction {
            gadget: Some(bin::Gadget {
                gid: placed.id,
                gtype: gadget.gtype,
                connectors: connectors.collect(),
                ..Default::default()
            }),
            ..Default::default()
        };
        self.controller.try_execute(instruction).await?;
        announcement.is_ready = true;
        drop(announcement);
        let message = message_of(placed.id, &words, &lost, gadget.measurements);
        self.controller.decode_single(message).await
    }
}

fn message_of(gid: u64, words: &[u64], lost: &[u64], size: usize) -> coordinator::Outcomes {
    coordinator::Outcomes {
        gid,
        outcomes: Some(bits(words, size)),
        loss_mask: lost.iter().any(|&word| word != 0).then(|| bits(lost, size)),
        ..Default::default()
    }
}

/// The first `size` bits, in the order of the messages: from the most significant bit of a byte on.
fn bits(words: &[u64], size: usize) -> BitVector {
    let size = size as u64;
    let mut data: Vec<u8> = words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .map(u8::reverse_bits)
        .collect();
    data.truncate(bit_vector_len(size));
    BitVector { size, data }
}

#[cfg(test)]
#[path = "../../tests/unit/live_decoder_test.rs"]
mod tests;
