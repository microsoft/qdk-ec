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

fn pools(plan: &ThreadPlan) -> Vec<(&str, &str, usize)> {
    plan.decoder_pools
        .iter()
        .map(|pool| (pool.name.as_str(), pool.cpus.as_str(), pool.max_initializations))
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
    assert_eq!(plan.compiled_worker_threads, 24);
    assert_eq!(plan.tokio_worker_threads, 2);
    assert_eq!(
        pools(&plan),
        vec![("node-1", "30-53", 2), ("node-2", "60-83", 2), ("node-3", "90-113", 2)]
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
    assert_eq!(plan.compiled_worker_threads, 5);
    assert_eq!(pools(&plan), vec![("efficiency", "8-23", 2)]);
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
    assert_eq!(plan.compiled_worker_threads, 5);
    assert_eq!(pools(&plan), vec![("decoder", "8-15", 2)]);

    let tiny = Topology {
        cores: vec![core(0, 0, 0, 0, 0)],
    }
    .plan();
    assert_eq!(tiny.frontend_cpus, vec![0]);
    assert_eq!(tiny.compiled_worker_threads, 1);
    assert_eq!(pools(&tiny), vec![("shared", "0", 1)]);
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
