use super::*;

#[cfg(feature = "cli")]
thread_local! {
    pub(super) static RESOURCE_SAMPLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "cli")]
#[test]
fn solver_resource_sampling_requires_diagnostics() {
    const CHILD: &str = "DEQ_TEST_SOLVER_RESOURCES";
    if std::env::var_os(CHILD).is_some() {
        let output = tempfile::NamedTempFile::new().unwrap();
        crate::misc::fastrace::set_reporter(
            crate::misc::fastrace::FileReporter::new(output.path().to_str().unwrap()),
            fastrace::collector::Config::default(),
        );
        let diagnostics = crate::misc::fastrace::system_diagnostics_enabled();
        let mut trace = WorkerTrace::root("solver_resources", true);
        assert_eq!(trace.measure_solver(|| 42), 42);
        assert_eq!(RESOURCE_SAMPLES.get(), if diagnostics { 2 } else { 0 });
        if let Some(active) = &trace.active {
            let offset = |name| {
                active
                    .properties
                    .iter()
                    .find(|(key, _)| key == name)
                    .unwrap()
                    .1
                    .parse::<u128>()
                    .unwrap()
            };
            assert!(offset("solver_started_offset_ns") <= offset("solver_returned_offset_ns"));
            let resource_properties: Vec<_> = active
                .properties
                .iter()
                .filter(|(key, _)| key.starts_with("solver_start_") || key.starts_with("solver_end_"))
                .collect();
            #[cfg(target_os = "linux")]
            if diagnostics {
                assert_eq!(resource_properties.len(), 14);
                assert!(resource_properties.iter().any(|(key, _)| key == "solver_start_user_us"));
                assert!(resource_properties.iter().any(|(key, _)| key == "solver_end_system_us"));
            } else {
                assert!(resource_properties.is_empty());
            }
            #[cfg(not(target_os = "linux"))]
            assert!(resource_properties.is_empty());
        } else {
            assert!(crate::misc::fastrace::latency_only() && !diagnostics);
        }
        return;
    }
    for (mode, diagnostics) in [("full", "0"), ("full", "1"), ("latency", "0"), ("latency", "1")] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "decoder::worker_trace::tests::solver_resource_sampling_requires_diagnostics",
            ])
            .env(CHILD, "1")
            .env("DEQ_TRACE_MODE", mode)
            .env("DEQ_TRACE_DIAGNOSTICS", diagnostics)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}, diagnostics={diagnostics}: child exited with {}:\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[cfg(feature = "cli")]
#[test]
fn lossless_worker_sampling_is_explicit_and_deterministic() {
    const CHILD: &str = "DEQ_TEST_WORKER_SAMPLING";
    if std::env::var_os(CHILD).is_some() {
        let output = tempfile::NamedTempFile::new().unwrap();
        crate::misc::fastrace::set_reporter(
            crate::misc::fastrace::FileReporter::new(output.path().to_str().unwrap()),
            fastrace::collector::Config::default(),
        );
        let selected: Vec<_> = (0..12).filter(|_| WorkerTrace::new("sampled_worker").is_active()).collect();
        assert_eq!(selected, vec![0, 4, 8]);
        let mut root = WorkerTrace::root("unsampled_system_root", true);
        let captured = root.active.as_ref().unwrap().started;
        root.event_at("captured", captured);
        assert!(
            root.active
                .as_ref()
                .unwrap()
                .properties
                .iter()
                .any(|(key, value)| key == "captured_offset_ns" && value == "0"),
            "deferred recording must preserve the supplied timestamp",
        );
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "decoder::worker_trace::tests::lossless_worker_sampling_is_explicit_and_deterministic",
        ])
        .env(CHILD, "1")
        .env("DEQ_TRACE_MODE", "latency")
        .env("DEQ_TRACE_DIAGNOSTICS", "1")
        .env("DEQ_TRACE_WORKER_SAMPLE_RATE", "4")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child exited with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[cfg(feature = "cli")]
struct PausingReporter {
    reporter: fastrace::collector::TestReporter,
    paused: Option<std::sync::mpsc::Sender<()>>,
    resume: std::sync::mpsc::Receiver<()>,
}

#[cfg(feature = "cli")]
impl fastrace::collector::Reporter for PausingReporter {
    fn report(&mut self, spans: Vec<fastrace::collector::SpanRecord>) {
        if let Some(paused) = self.paused.take() {
            paused.send(()).unwrap();
            self.resume
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("test must resume the collector");
        }
        self.reporter.report(spans);
    }
}

#[cfg(feature = "cli")]
#[test]
fn timing_properties_survive_an_overflowing_event_queue() {
    const CHILD: &str = "DEQ_WORKER_TRACE_OVERFLOW";
    if std::env::var_os(CHILD).is_some() {
        let (reporter, records) = fastrace::collector::TestReporter::new();
        let (paused_sender, paused) = std::sync::mpsc::channel();
        let (resume, resume_receiver) = std::sync::mpsc::channel();
        crate::misc::fastrace::set_reporter(
            PausingReporter {
                reporter,
                paused: Some(paused_sender),
                resume: resume_receiver,
            },
            fastrace::collector::Config::default().report_interval(std::time::Duration::from_hours(1)),
        );
        let flushing = std::thread::spawn(fastrace::flush);
        paused
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("collector must pause before filling the event queue");
        let parent = Span::root("parent", SpanContext::random());
        let _parent = parent.set_local_parent();
        let mut trace = WorkerTrace::new("overflow_worker");
        // A paused collector forces overflow; exiting the producer discards its pending records.
        trace = std::thread::spawn(move || {
            for _ in 0..100_000 {
                trace.active.as_ref().unwrap().span.add_event(Event::new("filler"));
            }
            trace.event("worker_started");
            trace.event("initialized");
            trace.solved(true);
            trace.event("worker_finished");
            trace
        })
        .join()
        .unwrap();
        // Publish the root on an uncongested sender: flush cannot drain another sender's backlog.
        drop(trace);
        resume.send(()).unwrap();
        flushing.join().unwrap();
        fastrace::flush();
        let records = records.lock();
        let worker = records
            .iter()
            .find(|record| record.name == "overflow_worker")
            .expect("finished worker root must reach the reporter");
        assert!(worker.events.iter().any(|event| event.name == "filler"));
        assert!(
            !worker.events.iter().any(|event| event.name == "worker_finished"),
            "event queue must overflow before timing is recorded",
        );
        for key in [
            "worker_started_offset_ns",
            "initialized_offset_ns",
            "solve_finished_offset_ns",
            "worker_finished_offset_ns",
            "solver_success",
        ] {
            assert!(worker.properties.iter().any(|(name, _)| name == key), "{key}");
        }
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "decoder::worker_trace::tests::timing_properties_survive_an_overflowing_event_queue",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child exited with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[cfg(feature = "cli")]
#[test]
fn root_traces_require_both_the_caller_and_a_reporter() {
    const CHILD: &str = "DEQ_WORKER_TRACE_ROOT_GATES";
    if std::env::var_os(CHILD).is_some() {
        assert!(!WorkerTrace::root("no_reporter", true).is_active());
        crate::misc::fastrace::set_reporter(
            fastrace::collector::TestReporter::new().0,
            fastrace::collector::Config::default(),
        );
        assert!(!WorkerTrace::root("disabled", false).is_active());
        assert!(WorkerTrace::root("enabled", true).is_active());
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "decoder::worker_trace::tests::root_traces_require_both_the_caller_and_a_reporter",
        ])
        .env(CHILD, "1")
        .env("DEQ_TRACE_MODE", "full")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child exited with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[cfg(feature = "cli")]
#[test]
fn pipeline_sampling_selects_about_one_gadget_in_the_sample_rate() {
    let gadgets = 64 * PIPELINE_SAMPLE_RATE;
    let sampled = (0..gadgets).filter(|&gid| sampled_pipeline_gid(gid)).count();
    assert!((32..=128).contains(&sampled), "{sampled} of {gadgets} gadgets sampled");
}

#[cfg(all(feature = "cli", target_os = "linux"))]
#[test]
fn resource_times_convert_seconds_and_microseconds() {
    let time = libc::timeval {
        tv_sec: 3,
        tv_usec: 250_007,
    };
    assert_eq!(microseconds(time), 3_250_007);
}

#[test]
fn inactive_worker_trace_does_not_evaluate_properties() {
    let mut trace = WorkerTrace::new("inactive");
    #[cfg(feature = "cli")]
    assert!(trace.active.is_none());
    trace.property("unused", || panic!("inactive trace must not format properties"));
    trace.event("worker_started");
    trace.solved(true);
}

#[cfg(feature = "cli")]
#[test]
fn unsampled_parent_does_not_start_worker_timing() {
    let mut context = SpanContext::random();
    context.sampled = false;
    let span = Span::root("unsampled", context);
    let _parent = span.set_local_parent();
    let mut trace = WorkerTrace::new("inactive");
    assert!(trace.active.is_none());
    trace.property("unused", || panic!("unsampled trace must not format properties"));
}

#[cfg(feature = "cli")]
#[test]
fn sampled_parent_without_reporter_does_not_start_worker_timing() {
    // Use a fresh process so another test cannot install the global reporter.
    const CHILD: &str = "DEQ_WORKER_TRACE_WITHOUT_REPORTER";
    if std::env::var_os(CHILD).is_some() {
        let span = Span::root("parent", SpanContext::random());
        let _parent = span.set_local_parent();
        let mut trace = WorkerTrace::new("inactive");
        assert!(trace.active.is_none());
        trace.property("unused", || panic!("no reporter must mean no formatting"));
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "decoder::worker_trace::tests::sampled_parent_without_reporter_does_not_start_worker_timing",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child exited with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}
