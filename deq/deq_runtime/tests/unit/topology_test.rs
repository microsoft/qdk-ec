use super::*;

fn core(cpu: usize, node: usize, l2: usize, llc: usize, capacity: u64) -> Core {
    Core {
        cpu,
        siblings: vec![cpu],
        node,
        l2: Some(l2),
        llc: Some(llc),
        capacity,
    }
}

fn pools(plan: &ThreadPlan) -> Vec<(&str, &str, usize, u64)> {
    plan.decoder_pools
        .iter()
        .map(|pool| {
            (
                pool.name.as_str(),
                pool.cpus.as_str(),
                pool.max_initializations,
                pool.idle_spin_us,
            )
        })
        .collect()
}

#[test]
fn cpu_lists_round_trip_through_compact_ranges() {
    assert_eq!(parse_cpus("0-3,8,10-11\n").unwrap(), vec![0, 1, 2, 3, 8, 10, 11]);
    assert_eq!(format_cpus(&[11, 0, 1, 2, 3, 8, 10]), "0-3,8,10-11");
    assert!(parse_cpus("").is_err());
    assert!(parse_cpus("3-1").is_err());
}

#[test]
fn numa_hosts_reserve_one_node_for_the_frontend_and_pool_the_others() {
    // The 120-CPU EPYC guest: four nodes of 30 single-thread cores, 8-core L3 groups.
    let topology = Topology {
        cores: (0..120).map(|cpu| core(cpu, cpu / 30, cpu, cpu / 8 * 8, 0)).collect(),
    };
    let plan = topology.plan();
    assert_eq!(format_cpus(&plan.frontend_cpus), "0-29");
    assert_eq!(plan.block_worker_threads, 24);
    assert_eq!(plan.tokio_worker_threads, 2);
    assert_eq!(
        pools(&plan),
        vec![
            ("node-1", "30-53", 2, DEDICATED_IDLE_SPIN_US),
            ("node-2", "60-83", 2, DEDICATED_IDLE_SPIN_US),
            ("node-3", "90-113", 2, DEDICATED_IDLE_SPIN_US)
        ]
    );
}

#[test]
fn hybrid_hosts_put_the_frontend_on_performance_cores() {
    // Core Ultra 9 285K: eight performance cores, sixteen efficiency cores in
    // four L2 clusters, one shared L3.
    let mut cores: Vec<_> = (0..8).map(|cpu| core(cpu, 0, cpu, 0, 1024)).collect();
    cores.extend((8..24).map(|cpu| core(cpu, 0, cpu / 4 * 4, 0, 723)));
    let plan = Topology { cores }.plan();
    assert_eq!(format_cpus(&plan.frontend_cpus), "0-7");
    assert_eq!(plan.block_worker_threads, 5);
    assert_eq!(pools(&plan), vec![("efficiency", "8-23", 2, DEDICATED_IDLE_SPIN_US)]);
}

#[test]
fn homogeneous_hosts_split_cores_and_skip_smt_siblings() {
    let cores = (0..16)
        .map(|cpu| Core {
            siblings: vec![cpu, cpu + 16],
            ..core(cpu, 0, cpu, if cpu < 8 { 0 } else { 8 }, 0)
        })
        .collect();
    let plan = Topology { cores }.plan();
    assert_eq!(format_cpus(&plan.frontend_cpus), "0-7");
    assert_eq!(plan.block_worker_threads, 5);
    assert_eq!(pools(&plan), vec![("decoder", "8-15", 2, DEDICATED_IDLE_SPIN_US)]);

    let tiny = Topology {
        cores: vec![core(0, 0, 0, 0, 0)],
    }
    .plan();
    assert_eq!(tiny.frontend_cpus, vec![0]);
    assert_eq!(tiny.block_worker_threads, 1);
    assert_eq!(pools(&tiny), vec![("shared", "0", 1, 0)]);
}

#[test]
fn sysfs_detection_merges_smt_siblings_and_reads_caches_nodes_and_capacity() {
    let root = tempfile::tempdir().unwrap();
    let write = |path: &str, text: &str| {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    for cpu in 0..4 {
        let sibling = cpu ^ 2;
        let (low, high) = (cpu.min(sibling), cpu.max(sibling));
        write(&format!("cpu{cpu}/topology/thread_siblings_list"), &format!("{low},{high}\n"));
        std::fs::create_dir_all(root.path().join(format!("cpu{cpu}/node{}", cpu % 2))).unwrap();
        for (index, level, kind, shared) in [
            (0, 1, "Data", format!("{low},{high}")),
            (1, 1, "Instruction", format!("{low},{high}")),
            (2, 2, "Unified", format!("{low},{high}")),
            (3, 3, "Unified", "0-3".to_string()),
        ] {
            write(&format!("cpu{cpu}/cache/index{index}/level"), &format!("{level}\n"));
            write(&format!("cpu{cpu}/cache/index{index}/type"), &format!("{kind}\n"));
            write(
                &format!("cpu{cpu}/cache/index{index}/shared_cpu_list"),
                &format!("{shared}\n"),
            );
        }
        write(&format!("cpu{cpu}/cpu_capacity"), "1024\n");
    }
    let topology = Topology::from_sysfs(root.path(), &[0, 1, 2, 3]).unwrap();
    assert_eq!(
        topology.cores,
        vec![
            Core {
                cpu: 0,
                siblings: vec![0, 2],
                node: 0,
                l2: Some(0),
                llc: Some(0),
                capacity: 1024
            },
            Core {
                cpu: 1,
                siblings: vec![1, 3],
                node: 1,
                l2: Some(1),
                llc: Some(0),
                capacity: 1024
            },
        ]
    );
    let restricted = Topology::from_sysfs(root.path(), &[2, 3]).unwrap();
    assert_eq!(
        restricted
            .cores
            .iter()
            .map(|core| (core.cpu, core.siblings.clone()))
            .collect::<Vec<_>>(),
        vec![(2, vec![2]), (3, vec![3])]
    );
}

#[test]
fn sysfs_detection_defaults_missing_sibling_lists_and_picks_the_highest_cache() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("cpu4/node0")).unwrap();
    std::fs::create_dir_all(root.path().join("cpu5/topology/thread_siblings_list")).unwrap();
    for (index, level, shared) in [(0, 1, "4"), (1, 2, "3-4"), (2, 3, "0-7")] {
        let directory = root.path().join(format!("cpu4/cache/index{index}"));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("level"), format!("{level}\n")).unwrap();
        std::fs::write(directory.join("type"), "Unified\n").unwrap();
        std::fs::write(directory.join("shared_cpu_list"), format!("{shared}\n")).unwrap();
    }
    let topology = Topology::from_sysfs(root.path(), &[4]).unwrap();
    assert_eq!(
        topology.cores,
        vec![Core {
            cpu: 4,
            siblings: vec![4],
            node: 0,
            l2: Some(3),
            llc: Some(0),
            capacity: 0
        }]
    );
    assert!(Topology::from_sysfs(root.path(), &[5]).is_err());
}

#[test]
fn cgroup_cpusets_come_from_the_nearest_ancestor_defining_one() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("outer/inner")).unwrap();
    std::fs::write(root.path().join("cpuset.cpus.effective"), "0-7\n").unwrap();
    std::fs::write(root.path().join("outer/cpuset.cpus.effective"), "2-3\n").unwrap();
    let membership = "1:name=systemd:/ignored\n0::/outer/inner\n";
    assert_eq!(cgroup_cpus(membership, root.path()), Some(BTreeSet::from([2, 3])));
    assert_eq!(
        cgroup_cpus("0::/\n", root.path()),
        Some(BTreeSet::from([0, 1, 2, 3, 4, 5, 6, 7]))
    );
    assert_eq!(cgroup_cpus("1:cpuset:/outer\n", root.path()), None);

    let undefined = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(undefined.path().join("leaf")).unwrap();
    assert_eq!(cgroup_cpus("0::/leaf\n", undefined.path()), None);
}

#[cfg(target_os = "linux")]
#[test]
fn threads_bind_only_to_nonempty_supported_cpu_sets() {
    std::thread::spawn(|| {
        let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).unwrap();
        let outside = usize::try_from(libc::CPU_SETSIZE).unwrap();
        for rejected in [&[][..], &[cpu, outside][..]] {
            let error = bind_current_thread(rejected).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.raw_os_error().is_none(), "{rejected:?} reached the kernel");
        }
        bind_current_thread(&[cpu]).unwrap();
        assert_eq!(usize::try_from(unsafe { libc::sched_getcpu() }).unwrap(), cpu);
    })
    .join()
    .unwrap();
}
