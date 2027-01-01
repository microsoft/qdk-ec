use super::*;
use crate::decoder::Decoder;
use crate::decoder::backend::{DecodeError, DecodeRequest, DecoderInstance};
use crate::decoder::blackbox_decoder::{
    DecodingHypergraph, DecodingProblem, Hyperedge, LoadedDecodingProblem, ResetRequest,
};
use crate::util::BitVector;

/// Finds edge 0 after some milliseconds, one for each detector of the graph.
struct Slow {
    delay: Duration,
    is_searching: bool,
}

impl DecoderInstance for Slow {
    fn new(graph: &DecodingHypergraph, _: &serde_json::Value) -> Self {
        Self {
            delay: Duration::from_millis(graph.vertex_num),
            is_searching: false,
        }
    }

    fn decode(&mut self, _: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        assert!(!self.is_searching, "a solver was reused before its reset");
        self.is_searching = true;
        std::thread::sleep(self.delay);
        Ok(ParityFactor::from(vec![0]))
    }

    fn reset(&mut self) {
        self.is_searching = false;
    }
}

fn graph(detectors: u64) -> DecodingHypergraph {
    DecodingHypergraph {
        vertex_num: detectors,
        hyperedges: vec![Hyperedge {
            vertices: vec![0],
            probability: 0.1,
            observable_flips: None,
        }],
    }
}

fn problem(hid: u64, detectors: u64) -> LoadedDecodingProblem {
    let mut data = vec![0; usize::try_from(detectors.div_ceil(8)).unwrap()];
    data[0] = 0x80;
    LoadedDecodingProblem {
        hid,
        syndrome: Some(BitVector { size: detectors, data }),
        ..Default::default()
    }
}

/// Threads that keep their solvers, where the platform has them.
fn threads(count: usize) -> serde_json::Value {
    #[cfg(target_os = "linux")]
    {
        let cpus = crate::decoder::executor::tests::allowed_cpus();
        let pool =
            |cpu: usize| serde_json::json!({"name": format!("deadline-{cpu}"), "cpus": cpu.to_string(), "prebuild": true});
        if cpus.len() >= count {
            return serde_json::json!({"pools": cpus.into_iter().take(count).map(pool).collect::<Vec<_>>()});
        }
    }
    serde_json::json!({"parallel": count})
}

fn gave_up() -> ParityFactor {
    ParityFactor {
        gave_up: true,
        ..Default::default()
    }
}

fn slow(count: usize, deadline: Option<Duration>) -> (Arc<Decoder>, DynDecoder) {
    let decoder = Arc::new(Decoder::with_instance::<Slow>(threads(count)));
    let with_deadline = DeadlineDecoder::around(DynDecoder::Native(Arc::clone(&decoder)), deadline);
    (decoder, DynDecoder::Deadline(Arc::new(with_deadline)))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_correction_is_empty_and_its_search_does_not_stop_the_next() {
    let (slow, decoder) = slow(2, Some(Duration::from_millis(50)));
    let late = decoder.load_hypergraph(graph(400)).await.unwrap().hid;
    let early = decoder.load_hypergraph(graph(1)).await.unwrap().hid;
    let in_flight = slow.in_flight();
    let begin = Instant::now();
    assert_eq!(decoder.decode_loaded(problem(late, 400)).await.unwrap(), gave_up());
    let took = begin.elapsed();
    assert!(
        took >= Duration::from_millis(50) && took < Duration::from_millis(300),
        "{took:?}"
    );
    assert_eq!(*in_flight.borrow(), 1, "the search goes on");
    // Another thread is free.
    assert_eq!(decoder.decode_loaded(problem(early, 1)).await.unwrap(), vec![0].into());
    assert!(begin.elapsed() < Duration::from_millis(400));
    // Reset waits for the search, whose solver is then used again.
    decoder.reset(ResetRequest::default()).await.unwrap();
    assert_eq!(*in_flight.borrow(), 0);
    let built = slow.solvers_built();
    assert_eq!(decoder.decode_loaded(problem(late, 400)).await.unwrap(), gave_up());
    if slow.executor().rayon_pool().is_none() {
        assert_eq!((built, slow.solvers_built()), (4, 4), "no request waited for a new solver");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_that_waits_for_a_solver_counts_and_is_withdrawn() {
    let (slow, decoder) = slow(1, Some(Duration::from_millis(50)));
    let graph = decoder.load_hypergraph(graph(300)).await.unwrap().hid;
    let begin = Instant::now();
    let (first, second) = tokio::join!(
        decoder.decode_loaded(problem(graph, 300)),
        decoder.decode_loaded(problem(graph, 300))
    );
    assert_eq!([first.unwrap(), second.unwrap()], [gave_up(), gave_up()]);
    assert!(begin.elapsed() < Duration::from_millis(250));
    // Only one search runs, and both of its answers would be there after 600 ms.
    decoder.reset(ResetRequest::default()).await.unwrap();
    assert!(begin.elapsed() < Duration::from_millis(550), "{:?}", begin.elapsed());
    assert_eq!(slow.solvers_built(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graphs_that_are_not_loaded_have_the_same_deadline() {
    let (_, decoder) = slow(2, Some(Duration::from_millis(50)));
    for (detectors, expected) in [(300, gave_up()), (1, vec![0].into())] {
        let syndrome = problem(0, detectors).syndrome.unwrap();
        let shared = Arc::new(SharedDecodingHypergraph::new(graph(detectors)));
        assert_eq!(
            decoder.decode_shared(shared, syndrome.clone(), None, None).await.unwrap(),
            expected
        );
        let problem = DecodingProblem {
            hypergraph: Some(graph(detectors)),
            syndrome: Some(syndrome),
            ..Default::default()
        };
        assert_eq!(decoder.decode(problem).await.unwrap(), expected);
        // Otherwise, the next requests wait for the searches in the background.
        decoder.reset(ResetRequest::default()).await.unwrap();
    }
}

#[tokio::test]
async fn it_has_the_capabilities_of_the_wrapped_decoder() {
    let mock = DecoderType::Mock.create(serde_json::json!({}));
    let expected = mock.inner().get_capabilities(Request::new(())).await.unwrap().into_inner();
    assert!(!expected.features.is_empty());
    let decoder = DeadlineDecoder::around(mock, None);
    assert_eq!(
        decoder.get_capabilities(Request::new(())).await.unwrap().into_inner(),
        expected
    );
}

#[tokio::test]
async fn without_a_deadline_it_waits_and_errors_pass_through() {
    let (_, decoder) = slow(1, None);
    let graph = decoder.load_hypergraph(graph(80)).await.unwrap().hid;
    assert_eq!(decoder.decode_loaded(problem(graph, 80)).await.unwrap(), vec![0].into());
    assert_eq!(
        decoder.decode_loaded(problem(99, 80)).await.unwrap_err().code(),
        tonic::Code::NotFound
    );
}

#[test]
fn it_is_created_by_name_around_a_decoder_with_its_own_configuration() {
    let create = |config| DecoderType::from_name("deadline").unwrap().create(config);
    let config = serde_json::json!({"decoder": "naive", "decoder_config": {"parallel": 3}, "deadline_us": 12.5});
    let decoder = create(config);
    assert_eq!(decoder.executor().unwrap().capacity(), 3);
    let DynDecoder::Deadline(decoder) = decoder else {
        panic!("expected a decoder with a deadline")
    };
    assert_eq!(decoder.alarms.as_ref().unwrap().delay, Duration::from_nanos(12_500));
    for invalid in [
        serde_json::json!({"deadline_us": 5}),
        serde_json::json!({"decoder": "none"}),
        serde_json::json!({"decoder": "naive", "deadline_us": -1}),
        serde_json::json!({"decoder": "naive", "parallel": 2}),
    ] {
        assert!(std::panic::catch_unwind(|| create(invalid)).is_err());
    }
}

/// An alarm that comes with the precision of a sleeping thread would be tens of microseconds late, and 16 ms on Windows.
#[tokio::test]
async fn alarms_come_in_order_and_dropped_ones_do_not_delay_them() {
    let alarms = Alarms::new(Duration::from_millis(5));
    let mut late = Vec::new();
    for _ in 0..20 {
        drop(alarms.set());
        let begin = Instant::now();
        let (first, second) = (alarms.set(), alarms.set());
        first.await.unwrap();
        late.push(begin.elapsed().checked_sub(alarms.delay).expect("an alarm is never early"));
        second.await.unwrap();
    }
    late.sort_unstable();
    let precision = Duration::from_millis(if cfg!(windows) { 20 } else { 1 });
    assert!(late[10] < precision, "{late:?}");
}

#[test]
fn its_thread_ends_with_the_decoder() {
    let alarms = Alarms::new(Duration::from_secs(3600));
    let _pending = alarms.set();
    let queue = Arc::downgrade(&alarms.queue);
    drop(alarms);
    let begin = Instant::now();
    while queue.strong_count() > 0 {
        assert!(begin.elapsed() < Duration::from_secs(10), "the thread still has its queue");
        std::thread::sleep(Duration::from_millis(1));
    }
}
