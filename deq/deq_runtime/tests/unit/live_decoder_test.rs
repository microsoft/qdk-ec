use super::super::fixture::{decodable_library, jit_library, live_library, random_program};
use super::*;
use crate::coordinator::{CoordinatorClient, DynCoordinator, MockCoordinator, WindowCoordinator};
use crate::decoder::DecoderType;
use crate::live::{Machine, MachineOptions, Operation, Qubit};
use crate::misc::bit_vector::unpack_bits;
use crate::misc::clock::Clock;
use rand::{RngExt as _, SeedableRng as _, seq::SliceRandom as _};
use std::time::Duration;

type Rng = rand_xoshiro::Xoshiro256StarStar;

async fn soon<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .expect("somebody waits in vain")
}

/// The outcomes of a random program whose gadgets have errors with this probability, with the readouts that were stated.
async fn outcomes(
    rng: &mut Rng,
    probability: f64,
) -> (Arc<GadgetLibrary>, crate::jit::JitLibrary, Vec<(Outcomes, Vec<bool>)>) {
    let jit = decodable_library(probability);
    let mut library = GadgetLibrary::new(&jit, 5).unwrap();
    library.describe("Merge", &[7, 12], &[0, 2]).unwrap();
    library.idle_with("Idle").unwrap();
    let library = Arc::new(library);
    let machine = Machine::start(Arc::clone(&library), Clock::unpaced(), &MachineOptions::new(4)).unwrap();
    let mut all = vec![];
    for step in random_program(rng, 4, 40) {
        let has_readout = ["Merge", "Measure"].contains(&step.name);
        let stated: Vec<bool> = (0..u8::from(has_readout)).map(|_| rng.random()).collect();
        let readouts: Vec<_> = stated.iter().copied().map(Some).collect();
        let free = step.qubits.iter().map(|&qubit| machine.free(qubit).unwrap()).max().unwrap();
        let operation = Operation {
            start: step.pause.map(|pause| free + pause),
            readouts: &readouts,
            ..Operation::new(library.gadget(step.name).unwrap(), &step.qubits)
        };
        all.push((machine.submit(&operation).unwrap().await.unwrap(), stated));
    }
    // The decoder should not wait for what comes next.
    for qubit in [[0], [1], [2], [3]].map(|qubit| qubit.map(Qubit)) {
        let stated = rng.random();
        let measure = Operation {
            readouts: &[Some(stated)],
            ..Operation::new(library.gadget("Measure").unwrap(), &qubit)
        };
        if let Ok(pending) = machine.submit(&measure) {
            all.push((pending.await.unwrap(), vec![stated]));
        }
    }
    (library, jit, all)
}

#[test]
fn messages_have_the_outcomes_from_the_first_bit_of_a_byte_on() {
    let words = [0b1011, 0b10 << 8, 0b1];
    let message = bits(&words, 129);
    let expected: Vec<bool> = (0..129).map(|index| [0, 1, 3, 73, 128].contains(&index)).collect();
    assert_eq!(unpack_bits(&message.data, 129), expected);
    assert_eq!((message.size, message.data.len()), (129, 17));
    assert_eq!(bits(&[], 0), BitVector::default());

    let (lossless, lossy) = (message_of(7, &[3], &[0], 2), message_of(7, &[3], &[1], 2));
    assert_eq!(
        (lossless.gid, lossless.outcomes, lossless.loss_mask),
        (7, Some(bits(&[3], 2)), None)
    );
    assert_eq!((lossy.outcomes, lossy.loss_mask), (Some(bits(&[3], 2)), Some(bits(&[1], 2))));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gadgets_are_registered_in_an_order_of_the_program() {
    let mut rng = Rng::seed_from_u64(1);
    let mut inserted = 0;
    for _ in 0..10 {
        let (library, jit, mut all) = outcomes(&mut rng, 0.1).await;
        let coordinator = MockCoordinator::new();
        let controller = JitController::new_from_library(jit);
        let client = CoordinatorClient::Local(DynCoordinator::Mock(Arc::clone(&coordinator)));
        controller.start(client).await;
        let decoder = LiveDecoder::new(controller, Arc::clone(&library));
        all.shuffle(&mut rng);
        let mut expected = HashMap::new();
        let mut decodings = vec![];
        for (outcomes, _) in all {
            for one in &outcomes.all().collect::<Vec<_>>() {
                let Placed { id, gadget, inputs, .. } = &one.placed;
                let connectors: Vec<_> = inputs
                    .iter()
                    .map(|&(gid, port)| bin::gadget::Connector { gid, port })
                    .collect();
                expected.insert(*id, (library.get(*gadget).unwrap().gtype, connectors));
            }
            inserted += outcomes.idles();
            decodings.push((outcomes.placed.id, decoder.submit(outcomes)));
            if rng.random() {
                tokio::task::yield_now().await;
            }
        }
        for (id, decoding) in decodings {
            assert_eq!(soon(decoding).await.unwrap().unwrap().gid, id);
        }
        let state = coordinator.state.read().await;
        let mut registered = vec![];
        for instruction in &state.instructions {
            if let Some(bin::instruction::Create::Gadget(gadget)) = &instruction.create {
                let (gtype, connectors) = &expected[&gadget.gid];
                assert_eq!((gadget.gtype, &gadget.connectors), (*gtype, connectors));
                assert!(connectors.iter().all(|connector| registered.contains(&connector.gid)));
                registered.push(gadget.gid);
            }
        }
        assert_eq!(registered.len(), expected.len());
        // Only ports that nobody has taken are left.
        let left = decoder.shared.ports();
        let taken: Vec<_> = expected.values().flat_map(|(_, connectors)| connectors).collect();
        assert!(
            left.keys()
                .all(|port| taken.iter().all(|taken| (taken.gid, taken.port) != *port))
        );
    }
    assert!(inserted > 20, "{inserted}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_window_coordinator_finds_the_readouts() {
    let mut rng = Rng::seed_from_u64(2);
    let mut count = 0;
    for _ in 0..10 {
        let (library, jit, mut all) = outcomes(&mut rng, 0.0).await;
        let coordinator = WindowCoordinator::new(
            serde_json::json!({"buffer_radius": 0}),
            DecoderType::BlackBoxNaive.create(serde_json::json!({})),
        );
        let controller = JitController::new_from_library(jit);
        let client = CoordinatorClient::Local(DynCoordinator::Window(coordinator.into_shared()));
        controller.start(client).await;
        let decoder = LiveDecoder::new(Arc::clone(&controller), library);
        all.shuffle(&mut rng);
        let decodings: Vec<_> = all
            .into_iter()
            .map(|(outcomes, stated)| (decoder.submit(outcomes), stated))
            .collect();
        for (decoding, stated) in decodings {
            if stated.is_empty() {
                continue;
            }
            let readouts = soon(decoding).await.unwrap().unwrap().readouts.unwrap();
            assert_eq!(unpack_bits(&readouts.data, readouts.size), stated);
            count += 1;
        }
        controller.reset(coordinator::ResetRequest::default()).await.unwrap();
    }
    assert!(count > 50, "{count}");
}

#[tokio::test]
async fn a_failure_reaches_everyone_who_has_taken_the_patch() {
    let library = Arc::new(live_library(false));
    let machine = Machine::start(Arc::clone(&library), Clock::unpaced(), &MachineOptions::new(1)).unwrap();
    let mut all = vec![];
    for gadget in ["Prepare", "Idle", "Measure"] {
        all.push(machine.apply(gadget, &[Qubit(0)]).unwrap().await.unwrap());
    }
    let [prepare, idle, measure] = all.try_into().unwrap();
    // It has no coordinator, so it refuses everything.
    let decoder = LiveDecoder::new(JitController::new_from_library(jit_library()), library);
    let message = |error: Status| error.message().to_string();
    let second = decoder.submit(idle.clone());
    tokio::task::yield_now().await;
    let first = decoder.submit(prepare.clone());
    assert_eq!(message(soon(first).await.unwrap().unwrap_err()), "coordinator not connected");
    let expected = format!("gadget {} was not decoded, whose patch this one has taken", prepare.placed.id);
    assert_eq!(message(soon(second).await.unwrap().unwrap_err()), expected);
    let third = decoder.submit(measure);
    let expected = format!("gadget {} was not decoded, whose patch this one has taken", idle.placed.id);
    assert_eq!(message(soon(third).await.unwrap().unwrap_err()), expected);
}

#[tokio::test]
async fn a_patch_is_taken_once() {
    let library = Arc::new(live_library(false));
    let machine = Machine::start(Arc::clone(&library), Clock::unpaced(), &MachineOptions::new(1)).unwrap();
    drop(machine.apply("Prepare", &[Qubit(0)]).unwrap());
    let idle = machine.apply("Idle", &[Qubit(0)]).unwrap().await.unwrap();
    let decoder = LiveDecoder::new(JitController::new_from_library(jit_library()), library);
    let first = decoder.submit(idle.clone());
    tokio::task::yield_now().await;
    let error = soon(decoder.submit(idle)).await.unwrap().unwrap_err();
    assert_eq!(error.message(), "two operations have taken the same patch");
    assert!(soon(first).await.unwrap().is_err());
}
