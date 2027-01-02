use super::*;

#[test]
fn cpu_lists_reject_ambiguous_or_unbounded_ranges() {
    assert_eq!(parse_cpus("2, 4-6,9").unwrap(), vec![2, 4, 5, 6, 9]);
    for value in ["", "1,", "-1", "3-1", "1-3,2", "1-2-3", "1024", "0-18446744073709551615"] {
        assert!(parse_cpus(value).is_err(), "{value}");
    }
}

#[test]
fn initialization_capacity_must_fit_the_pool() {
    for (cpus, max_initializations) in [("0", 0), ("0-1", 3)] {
        let configuration = DecoderPoolConfig {
            name: String::new(),
            cpus: cpus.into(),
            max_initializations,
            idle_spin_us: 0,
            prebuild: false,
        };
        let error = validate_pools(&[configuration]).err().unwrap();
        assert!(error.to_string().contains("initialization capacity"), "{error}");
    }
}

#[test]
fn pool_configurations_omit_a_zero_idle_spin_and_default_to_one_initialization() {
    let parsed: DecoderPoolConfig = serde_json::from_value(serde_json::json!({"cpus": "1-2"})).unwrap();
    assert_eq!(parsed.max_initializations, 1);
    let serialized = serde_json::to_value(&parsed).unwrap();
    assert!(serialized.get("idle_spin_us").is_none());
    let spinning = DecoderPoolConfig {
        idle_spin_us: 5,
        prebuild: false,
        ..parsed
    };
    assert_eq!(serde_json::to_value(&spinning).unwrap()["idle_spin_us"], 5);
}

#[cfg(target_os = "linux")]
pub(crate) fn allowed_cpus() -> Vec<usize> {
    // The test reads its inherited mask and never changes the test-runner affinity.
    let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&mask), &raw mut mask) },
        0,
    );
    (0..usize::try_from(libc::CPU_SETSIZE).unwrap())
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &mask) })
        .collect()
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn worker_leases_preserve_capacity_affinity_and_cached_routing() {
    use futures_util::FutureExt as _;
    let cpus = allowed_cpus();
    let configurations: Vec<_> = cpus
        .iter()
        .take(2)
        .enumerate()
        .map(|(index, cpu)| DecoderPoolConfig {
            name: format!("test-{index}"),
            cpus: cpu.to_string(),
            max_initializations: 1,
            idle_spin_us: 0,
            prebuild: false,
        })
        .collect();
    let pools = PinnedPools::new(&configurations).unwrap();
    assert_eq!(pools.capacity(), configurations.len());
    let key = CacheKey { decoder: 1, graph: 1 };
    let mut leases = Vec::new();
    for _ in 0..pools.capacity() {
        leases.push(pools.reserve(key).await);
    }
    let mut blocked = Box::pin(pools.reserve(key));
    assert!(blocked.as_mut().now_or_never().is_none());
    let mut released = leases.pop().unwrap();
    let identity = released.identity();
    released.cache_inserted(key);
    released.initialized();
    drop(released);
    let lease = blocked.await;
    assert_eq!(lease.identity(), identity);
    let (done, completed) = oneshot::channel();
    lease
        .submit(move |_, _lease| {
            let cpu = unsafe { libc::sched_getcpu() };
            done.send(usize::try_from(cpu).unwrap()).unwrap();
        })
        .unwrap();
    assert_eq!(completed.await.unwrap(), identity.2);
}

#[cfg(target_os = "linux")]
#[test]
fn repeated_pool_cpus_and_names_are_rejected() {
    let cpu = allowed_cpus()[0].to_string();
    let first = DecoderPoolConfig {
        name: "first".into(),
        cpus: cpu.clone(),
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild: false,
    };
    let second = DecoderPoolConfig {
        name: "second".into(),
        cpus: cpu,
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild: false,
    };
    assert!(
        PinnedPools::new(&[first.clone(), second])
            .err()
            .unwrap()
            .to_string()
            .contains("overlap")
    );
    assert!(
        PinnedPools::new(&[first.clone(), first])
            .err()
            .unwrap()
            .to_string()
            .contains("unique")
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_cold_waiter_cannot_consume_a_cached_requests_wakeup() {
    use futures_util::FutureExt as _;

    let cpus = allowed_cpus();
    let node = numa_node(cpus[0]).unwrap();
    let cpus: Vec<_> = cpus
        .into_iter()
        .filter(|&cpu| numa_node(cpu).unwrap() == node)
        .take(2)
        .collect();
    if cpus.len() < 2 {
        eprintln!("cached-wakeup regression requires two available CPUs on one NUMA node");
        return;
    }
    let pools = PinnedPools::new(&[DecoderPoolConfig {
        name: "shared-domain".into(),
        cpus: format!("{},{}", cpus[0], cpus[1]),
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild: false,
    }])
    .unwrap();
    let hot_key = CacheKey { decoder: 1, graph: 1 };
    let mut hot = pools.reserve(hot_key).await;
    hot.cache_inserted(hot_key);
    hot.initialized();
    let constructing = pools.reserve(CacheKey { decoder: 1, graph: 2 }).await;
    let mut cold_waiter = std::pin::pin!(pools.reserve(CacheKey { decoder: 1, graph: 3 }));
    let mut hot_waiter = Box::pin(pools.reserve(hot_key));
    assert!(cold_waiter.as_mut().now_or_never().is_none());
    assert!(hot_waiter.as_mut().now_or_never().is_none());
    drop(hot);
    assert!(cold_waiter.as_mut().now_or_never().is_none());
    let available = tokio::time::timeout(std::time::Duration::from_secs(1), hot_waiter).await;
    drop(constructing);
    assert!(
        available.is_ok(),
        "an unrelated constructor must not block a ready cached worker"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn eviction_waits_for_a_reserved_cache_hit_before_removing_state() {
    use futures_util::FutureExt as _;
    let cpu = allowed_cpus()[0];
    let pools = PinnedPools::new(&[DecoderPoolConfig {
        name: "test".into(),
        cpus: cpu.to_string(),
        max_initializations: 1,
        idle_spin_us: 500,
        prebuild: false,
    }])
    .unwrap();
    let graph = Arc::new(SharedDecodingHypergraph::new(
        crate::decoder::blackbox_decoder::DecodingHypergraph::default(),
    ));
    let key = CacheKey {
        decoder: 7,
        graph: graph.identity(),
    };
    let owner = Arc::downgrade(&graph);
    let lease = pools.reserve(key).await;
    let (done, ready) = oneshot::channel();
    lease
        .submit(move |cache, mut lease| {
            struct Prepared;
            impl PreparedSolver for Prepared {
                fn instantiate(&self) -> Box<dyn Solver> {
                    Box::new(crate::decoder::naive_decoder::NaiveDecoderInstance)
                }
            }
            let prepared: Arc<dyn PreparedSolver> = Arc::new(Prepared);
            cache.insert(
                key,
                CachedValue {
                    owner,
                    value: Box::new(CachedSolver {
                        solver: prepared.instantiate(),
                        _prepared: prepared,
                        id: 42,
                    }),
                },
            );
            lease.cache_inserted(key);
            lease.initialized();
            done.send(()).unwrap();
        })
        .unwrap();
    ready.await.unwrap();
    let lease = pools.reserve(key).await;
    let mut evicting = Box::pin(pools.evict(key.decoder, Some(Arc::new(HashSet::from([key.graph])))));
    assert!(evicting.as_mut().now_or_never().is_none());
    let (done, completed) = oneshot::channel();
    lease
        .submit(move |cache, _lease| {
            assert_eq!(cache[&key].value.id, 42);
            done.send(()).unwrap();
        })
        .unwrap();
    completed.await.unwrap();
    evicting.await.unwrap();
    let lease = pools.reserve(key).await;
    let (done, completed) = oneshot::channel();
    lease
        .submit(move |cache, _lease| {
            assert!(!cache.contains_key(&key));
            done.send(()).unwrap();
        })
        .unwrap();
    completed.await.unwrap();
}

#[cfg(target_os = "linux")]
fn one_worker() -> (PinnedPools, usize) {
    let cpu = allowed_cpus()[0];
    let pools = PinnedPools::new(&[DecoderPoolConfig {
        name: "test".into(),
        cpus: cpu.to_string(),
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild: false,
    }])
    .unwrap();
    (pools, cpu)
}

#[cfg(target_os = "linux")]
fn naive_job(
    decoder: u64,
    source: Arc<SharedDecodingHypergraph>,
    retired: bool,
    in_flight: &tokio::sync::watch::Sender<usize>,
) -> SolveJob {
    SolveJob {
        decoder,
        graph: GraphRef {
            source,
            retired: Arc::new(AtomicBool::new(retired)),
            loaded: false,
        },
        backend: Arc::new(crate::decoder::backend::InstanceBackend::<
            crate::decoder::naive_decoder::NaiveDecoderInstance,
        >::new(serde_json::json!({}))),
        name: "test",
        reset: false,
        in_flight: InFlight::new(in_flight),
        built: Arc::default(),
    }
}

#[cfg(target_os = "linux")]
fn shared_graph() -> Arc<SharedDecodingHypergraph> {
    Arc::new(SharedDecodingHypergraph::new(
        crate::decoder::blackbox_decoder::DecodingHypergraph::default(),
    ))
}

#[cfg(target_os = "linux")]
fn worker_caches(pools: &PinnedPools, key: CacheKey) -> bool {
    pools.workers[0].state.cached.read().unwrap().contains(&key)
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn solvers_outlive_requests_only_for_registered_and_shared_graphs() {
    let (pools, cpu) = one_worker();
    let (in_flight, _) = tokio::sync::watch::channel(0);
    let run = |decoder, source, retired| pools.run(naive_job(decoder, source, retired, &in_flight), |_, _| Ok(()));
    let key = |decoder, source: &Arc<SharedDecodingHypergraph>| CacheKey {
        decoder,
        graph: source.identity(),
    };

    let held = shared_graph();
    let lease = pools.reserve(key(1, &held)).await;
    assert_eq!(lease.identity(), (0, 0, cpu));
    drop(lease);
    run(1, Arc::clone(&held), false).await.unwrap();
    assert!(worker_caches(&pools, key(1, &held)));
    run(1, Arc::clone(&held), true).await.unwrap();
    assert!(!worker_caches(&pools, key(1, &held)));

    let abandoned = shared_graph();
    run(2, Arc::clone(&abandoned), false).await.unwrap();
    assert!(worker_caches(&pools, key(2, &abandoned)));
    let abandoned_key = key(2, &abandoned);
    drop(abandoned);
    let unheld = shared_graph();
    let unheld_key = key(3, &unheld);
    run(3, unheld, false).await.unwrap();
    assert!(!worker_caches(&pools, unheld_key));
    assert!(
        !worker_caches(&pools, abandoned_key),
        "a new graph purges solvers of dropped graphs"
    );

    let retired = shared_graph();
    run(4, Arc::clone(&retired), true).await.unwrap();
    assert!(!worker_caches(&pools, key(4, &retired)));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn prebuilding_pools_have_a_solver_on_every_worker() {
    let cpus = allowed_cpus();
    if cpus.len() < 3 {
        eprintln!("prebuilt solvers need three available CPUs");
        return;
    }
    let pool = |name: &str, cpus: String, prebuild| DecoderPoolConfig {
        name: name.into(),
        cpus,
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild,
    };
    let same_node = cpus
        .iter()
        .filter(|&&cpu| numa_node(cpu).ok() == numa_node(cpus[0]).ok())
        .take(2);
    let same_node: Vec<_> = same_node.map(ToString::to_string).collect();
    let other = cpus.iter().find(|cpu| !same_node.contains(&cpu.to_string())).unwrap();
    let pools = PinnedPools::new(&[pool("all", same_node.join(","), true), pool("one", other.to_string(), false)]).unwrap();
    let (in_flight, _) = tokio::sync::watch::channel(0);
    let built: Arc<std::sync::atomic::AtomicU64> = Arc::default();
    let graph = shared_graph();
    let job = |retired| SolveJob {
        built: Arc::clone(&built),
        ..naive_job(1, Arc::clone(&graph), retired, &in_flight)
    };
    let key = CacheKey {
        decoder: 1,
        graph: graph.identity(),
    };
    let cached = || -> Vec<bool> {
        let holds = |worker: &Arc<Worker>| worker.state.cached.read().unwrap().contains(&key);
        pools.workers.iter().map(holds).collect()
    };
    pools.prebuild(|| job(true)).await.unwrap();
    assert!(!cached().contains(&true), "a graph that is gone needs none");
    // One worker is busy with something else. The load waits for it, and the other one already has its solver.
    let mut busy = pools.reserve(CacheKey { decoder: 9, graph: 9 }).await;
    busy.initialized();
    let mut loading = Box::pin(pools.prebuild(|| job(false)));
    if same_node.len() == 2 {
        let waits = tokio::time::timeout(std::time::Duration::from_millis(100), loading.as_mut()).await;
        assert!(waits.is_err() && cached() == [false, true, false]);
    }
    drop(busy);
    loading.await.unwrap();
    let count = same_node.len();
    for _ in 0..2 {
        pools.prebuild(|| job(false)).await.unwrap();
        assert_eq!(cached(), (0..=count).map(|worker| worker < count).collect::<Vec<_>>());
        assert_eq!(built.load(Ordering::Relaxed), count as u64);
    }
    // All of them are ready at the same time.
    let leases = futures_util::future::join_all((0..count).map(|_| pools.reserve(key))).await;
    assert!(leases.iter().all(|lease| !lease.initializing));
    assert_eq!(in_flight.borrow().to_owned(), 0);
}

/// How many solvers are being built, how many were at the same time, and how many may be finished.
#[cfg(target_os = "linux")]
static BUILDING: (Mutex<[usize; 3]>, std::sync::Condvar) = (Mutex::new([0; 3]), std::sync::Condvar::new());

/// A solver that is built only once the test allows it.
#[cfg(target_os = "linux")]
struct Gated;

#[cfg(target_os = "linux")]
impl crate::decoder::DecoderInstance for Gated {
    fn new(_: &crate::decoder::blackbox_decoder::DecodingHypergraph, _: &serde_json::Value) -> Self {
        let mut state = BUILDING.0.lock().unwrap();
        state[0] += 1;
        state[1] = state[1].max(state[0]);
        BUILDING.1.notify_all();
        state = BUILDING.1.wait_while(state, |state| state[2] == 0).unwrap();
        state[0] -= 1;
        state[2] -= 1;
        Self
    }

    fn decode(
        &mut self,
        _: crate::decoder::backend::DecodeRequest<'_>,
    ) -> Result<crate::decoder::blackbox_decoder::ParityFactor, DecodeError> {
        Ok(crate::decoder::blackbox_decoder::ParityFactor::default())
    }

    fn reset(&mut self) {}
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn requests_are_served_while_their_pool_builds_solvers() {
    let cpus = allowed_cpus();
    let same_node: Vec<_> = cpus
        .iter()
        .filter(|&&cpu| numa_node(cpu).ok() == numa_node(cpus[0]).ok())
        .take(3)
        .map(ToString::to_string)
        .collect();
    if same_node.len() < 3 {
        eprintln!("a pool that builds and serves needs three available CPUs");
        return;
    }
    let pools = PinnedPools::new(&[DecoderPoolConfig {
        name: "test".into(),
        cpus: same_node.join(","),
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild: true,
    }])
    .unwrap();
    let (in_flight, _) = tokio::sync::watch::channel(0);
    let graph = shared_graph();
    let job = || SolveJob {
        backend: Arc::new(crate::decoder::backend::InstanceBackend::<Gated>::new(serde_json::json!({}))),
        ..naive_job(1, Arc::clone(&graph), false, &in_flight)
    };
    let allow = |count: usize| {
        BUILDING.0.lock().unwrap()[2] += count;
        BUILDING.1.notify_all();
    };
    let second_begins = || {
        tokio::task::block_in_place(|| {
            let state = BUILDING.0.lock().unwrap();
            drop(BUILDING.1.wait_while(state, |state| state[2] > 0 || state[0] == 0).unwrap());
        });
    };
    let load = pools.prebuild(job);
    let requests = async {
        allow(1);
        // Let the load go on.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        second_begins();
        // The second solver is not finished. Requests for the same graph use the first one, several times.
        for _ in 0..3 {
            let answer = pools.run(job(), |_, _| Ok(7));
            let answer = tokio::time::timeout(std::time::Duration::from_secs(10), answer).await;
            assert_eq!(answer.expect("a request waits for the load").unwrap(), 7);
        }
        // The last worker neither builds at the same time nor is it kept from others.
        let other = CacheKey { decoder: 9, graph: 9 };
        let leases = [pools.try_reserve(job().key()), pools.try_reserve(other)];
        assert!(leases[0].is_some() && leases[1].is_none());
        drop(leases);
        allow(2);
    };
    let (loaded, ()) = tokio::join!(load, requests);
    loaded.unwrap();
    assert_eq!(*BUILDING.0.lock().unwrap(), [0, 1, 0]);
    assert!(
        pools
            .workers
            .iter()
            .all(|worker| worker.state.cached.read().unwrap().contains(&job().key()))
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_solver_that_cannot_be_built_ends_the_load() {
    struct Broken;
    impl crate::decoder::DecoderInstance for Broken {
        fn new(_: &crate::decoder::blackbox_decoder::DecodingHypergraph, _: &serde_json::Value) -> Self {
            panic!("no solver")
        }

        fn decode(
            &mut self,
            _: crate::decoder::backend::DecodeRequest<'_>,
        ) -> Result<crate::decoder::blackbox_decoder::ParityFactor, DecodeError> {
            unreachable!("it was never built")
        }

        fn reset(&mut self) {}
    }
    let pools = PinnedPools::new(&[DecoderPoolConfig {
        name: "test".into(),
        cpus: allowed_cpus()[0].to_string(),
        max_initializations: 1,
        idle_spin_us: 0,
        prebuild: true,
    }])
    .unwrap();
    let (in_flight, _) = tokio::sync::watch::channel(0);
    let graph = shared_graph();
    let job = || SolveJob {
        backend: Arc::new(crate::decoder::backend::InstanceBackend::<Broken>::new(serde_json::json!({}))),
        ..naive_job(1, Arc::clone(&graph), false, &in_flight)
    };
    assert_eq!(pools.prebuild(job).await.unwrap_err().code(), tonic::Code::Internal);
    assert!(pools.try_reserve(job().key()).is_some(), "the worker is free again");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_pool_reuses_live_prepared_setups_while_preparing_other_graphs() {
    struct Prepared;
    impl PreparedSolver for Prepared {
        fn instantiate(&self) -> Box<dyn Solver> {
            Box::new(crate::decoder::naive_decoder::NaiveDecoderInstance)
        }
    }
    let (pools, _) = one_worker();
    let first = CacheKey { decoder: 1, graph: 1 };
    let dead = CacheKey { decoder: 1, graph: 3 };
    let lease = pools.reserve(first).await;
    let prepared = lease.prepared(first, || Ok(Arc::new(Prepared))).unwrap();
    drop(lease.prepared(dead, || Ok(Arc::new(Prepared))).unwrap());
    let other = lease
        .prepared(CacheKey { decoder: 1, graph: 2 }, || Ok(Arc::new(Prepared)))
        .unwrap();
    assert!(!pools.domains[0].prepared.lock().unwrap().contains_key(&dead));
    let reused = lease
        .prepared(first, || Err(DecodeError::Backend("rebuilt a live setup".into())))
        .unwrap();
    assert!(Arc::ptr_eq(&prepared, &reused));
    drop(other);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn evicting_one_decoder_keeps_the_solvers_of_others() {
    let (pools, _) = one_worker();
    let (in_flight, _) = tokio::sync::watch::channel(0);
    let source = shared_graph();
    let keys = [1, 2].map(|decoder| CacheKey {
        decoder,
        graph: source.identity(),
    });
    for key in keys {
        pools
            .run(naive_job(key.decoder, Arc::clone(&source), false, &in_flight), |_, _| Ok(()))
            .await
            .unwrap();
        assert!(worker_caches(&pools, key));
    }
    assert!(keys.iter().all(|&key| worker_caches(&pools, key)));
    pools.evict(1, None).await.unwrap();
    assert!(!worker_caches(&pools, keys[0]));
    assert!(worker_caches(&pools, keys[1]));
    let lease = pools.reserve(keys[1]).await;
    let (done, completed) = oneshot::channel();
    lease
        .submit(move |cache, _lease| {
            done.send((cache.contains_key(&keys[0]), cache.contains_key(&keys[1])))
                .unwrap();
        })
        .unwrap();
    assert_eq!(completed.await.unwrap(), (false, true));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn eviction_hides_selected_solvers_from_routing_while_their_worker_is_busy() {
    let (pools, _) = one_worker();
    let lease = pools.reserve(CacheKey { decoder: 9, graph: 9 }).await;
    let first = CacheKey { decoder: 1, graph: 1 };
    let second = CacheKey { decoder: 1, graph: 2 };
    let other = CacheKey { decoder: 2, graph: 1 };
    for key in [first, second, other] {
        lease.cache_inserted(key);
    }
    assert!(pools.enqueue_eviction(3, None).unwrap().is_empty());
    let active = pools.enqueue_eviction(9, None).unwrap();
    assert_eq!(active.len(), 1);
    let selected = pools.enqueue_eviction(1, Some(&Arc::new(HashSet::from([1])))).unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(
        [first, second, other].map(|key| worker_caches(&pools, key)),
        [false, true, true]
    );
    let all = pools.enqueue_eviction(1, None).unwrap();
    assert_eq!(
        [first, second, other].map(|key| worker_caches(&pools, key)),
        [false, false, true]
    );
    drop(lease);
    for completion in selected.into_iter().chain(all).chain(active) {
        completion.await.unwrap();
    }
    assert!(worker_caches(&pools, other));
}

#[cfg(target_os = "linux")]
#[test]
fn numa_nodes_match_the_sysfs_node_cpu_lists() {
    let cpu = allowed_cpus()[0];
    let listed = std::fs::read_dir("/sys/devices/system/node").ok().and_then(|entries| {
        entries.filter_map(Result::ok).find_map(|entry| {
            let node = entry.file_name().to_str()?.strip_prefix("node")?.parse::<usize>().ok()?;
            let cpus = std::fs::read_to_string(entry.path().join("cpulist")).ok()?;
            parse_cpus(cpus.trim()).ok()?.contains(&cpu).then_some(node)
        })
    });
    assert_eq!(numa_node(cpu).unwrap(), listed);
    assert!(numa_node(usize::MAX).is_err());
}

#[test]
fn reservations_rank_pools_by_their_busy_fraction() {
    assert_eq!(scaled_load(1, 2, 5), 2);
    assert_eq!(scaled_load(0, 3, 5), 0);
    assert!(scaled_load(1, 3, 5) < scaled_load(1, 2, 5));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn workers_may_run_only_on_their_cpu() {
    let (pools, cpu) = one_worker();
    let lease = pools.reserve(CacheKey { decoder: 1, graph: 1 }).await;
    let (done, mask) = oneshot::channel();
    lease.submit(move |_, _lease| done.send(allowed_cpus()).unwrap()).unwrap();
    assert_eq!(mask.await.unwrap(), vec![cpu]);
}
