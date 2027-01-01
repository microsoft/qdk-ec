//! Discover the CPU topology available to this process and derive a default
//! placement of runtime threads.
//!
//! The plan separates latency-critical frontend work (block coordinator CPU
//! workers, Tokio, input delivery) from decoder workers:
//!
//! - With several NUMA nodes, the frontend owns one node and every other node
//!   hosts one decoder pool, leaving a fifth of each decoder node unassigned.
//! - On one node with heterogeneous cores (for example performance and
//!   efficiency cores), the frontend owns the fastest cores and the decoder
//!   pools use the remaining cores, one pool per last-level cache.
//! - On one homogeneous node, the cores are split in half.
//!
//! Only one logical CPU per physical core is planned; SMT siblings stay free.
//! The plan is a starting point: `deq-runtime-cli thread-plan` prints it so
//! that it can be edited and passed back explicitly.

use crate::decoder::DecoderPoolConfig;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

/// Microseconds idle workers poll before sleeping when each has a CPU of its
/// own: longer than the gaps between a running program's measurements, so busy
/// workers never sleep, yet idle workers stop using their CPUs within a second.
///
/// Speed only. Too short: workers sleep between measurements and wake late, by
/// the OS wakeup and CPU idle-state exit latency (up to a millisecond). Too
/// long: idle workers keep their CPUs busy longer.
pub const DEDICATED_IDLE_SPIN_US: u64 = 1_000_000;

/// One physical core, represented by its lowest allowed logical CPU.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Core {
    pub cpu: usize,
    /// Allowed logical CPUs sharing this core, including `cpu`.
    pub siblings: Vec<usize>,
    pub node: usize,
    /// Lowest CPU sharing this core's level-2 cache, if reported.
    pub l2: Option<usize>,
    /// Lowest CPU sharing this core's last-level cache, if reported.
    pub llc: Option<usize>,
    /// Relative performance (`cpu_capacity`, else maximum frequency, else 0).
    pub capacity: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Topology {
    pub cores: Vec<Core>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ThreadPlan {
    #[serde(serialize_with = "serialize_cpus")]
    pub frontend_cpus: Vec<usize>,
    pub tokio_worker_threads: usize,
    pub block_worker_threads: usize,
    pub decoder_pools: Vec<DecoderPoolConfig>,
}

fn serialize_cpus<S: serde::Serializer>(cpus: &[usize], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&format_cpus(cpus))
}

/// Parse a Linux CPU list such as `0-3,8,10-11`.
///
/// # Errors
/// Rejects malformed, reversed, or empty lists.
pub fn parse_cpus(value: &str) -> io::Result<Vec<usize>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, format!("invalid CPU list {value:?}"));
    let mut cpus = BTreeSet::new();
    for item in value.trim().split(',').filter(|item| !item.is_empty()) {
        let (start, end) = item.split_once('-').unwrap_or((item, item));
        let start: usize = start.trim().parse().map_err(|_| invalid())?;
        let end: usize = end.trim().parse().map_err(|_| invalid())?;
        if start > end {
            return Err(invalid());
        }
        cpus.extend(start..=end);
    }
    if cpus.is_empty() {
        return Err(invalid());
    }
    Ok(cpus.into_iter().collect())
}

/// Format CPUs as a compact Linux CPU list.
#[must_use]
pub fn format_cpus(cpus: &[usize]) -> String {
    let mut sorted = cpus.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    sorted
        .chunk_by(|previous, next| *next == previous + 1)
        .map(|run| {
            let (start, end) = (run[0], run[run.len() - 1]);
            if start == end {
                start.to_string()
            } else {
                format!("{start}-{end}")
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

impl Topology {
    /// Detect the cores this process may run on.
    ///
    /// # Errors
    /// Fails when the platform does not expose its topology (non-Linux) or
    /// sysfs cannot be read.
    ///
    /// The allocation is the cgroup cpuset, not the calling thread's affinity
    /// mask: a `taskset` frontend restriction must not shrink the plan.
    pub fn detect() -> io::Result<Self> {
        let root = Path::new("/sys/devices/system/cpu");
        let online = parse_cpus(&std::fs::read_to_string(root.join("online"))?)?;
        let membership = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        let allowed = match cgroup_cpus(&membership, Path::new("/sys/fs/cgroup")) {
            Some(cpus) => online.into_iter().filter(|cpu| cpus.contains(cpu)).collect(),
            None => online,
        };
        Self::from_sysfs(root, &allowed)
    }

    /// Read the topology of `allowed` CPUs from a sysfs CPU directory.
    ///
    /// # Errors
    /// Fails when a CPU directory or its thread-sibling list cannot be read.
    pub fn from_sysfs(root: &Path, allowed: &[usize]) -> io::Result<Self> {
        let allowed_set: BTreeSet<usize> = allowed.iter().copied().collect();
        let mut cores = Vec::new();
        let mut covered = BTreeSet::new();
        for &cpu in &allowed_set {
            if covered.contains(&cpu) {
                continue;
            }
            let directory = root.join(format!("cpu{cpu}"));
            let siblings: Vec<usize> = match std::fs::read_to_string(directory.join("topology/thread_siblings_list")) {
                Ok(text) => parse_cpus(&text)?
                    .into_iter()
                    .filter(|sibling| allowed_set.contains(sibling))
                    .collect(),
                Err(error) if error.kind() == io::ErrorKind::NotFound => vec![cpu],
                Err(error) => return Err(error),
            };
            covered.extend(siblings.iter().copied());
            let mut node = 0;
            for entry in std::fs::read_dir(&directory)? {
                let name = entry?.file_name();
                if let Some(id) = name.to_str().and_then(|name| name.strip_prefix("node"))
                    && let Ok(id) = id.parse()
                {
                    node = id;
                }
            }
            let (l2, llc) = caches(&directory)?;
            let read_number = |relative: &str| {
                std::fs::read_to_string(directory.join(relative))
                    .ok()
                    .and_then(|text| text.trim().parse::<u64>().ok())
            };
            let capacity = read_number("cpu_capacity")
                .or_else(|| read_number("cpufreq/cpuinfo_max_freq"))
                .unwrap_or(0);
            cores.push(Core {
                cpu,
                siblings,
                node,
                l2,
                llc,
                capacity,
            });
        }
        if cores.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no allowed CPUs"));
        }
        Ok(Self { cores })
    }

    /// Derive the default thread placement for this topology.
    ///
    /// # Panics
    /// Panics if the topology has no cores.
    #[must_use]
    pub fn plan(&self) -> ThreadPlan {
        let mut nodes: BTreeMap<usize, Vec<&Core>> = BTreeMap::new();
        for core in &self.cores {
            nodes.entry(core.node).or_default().push(core);
        }
        let (frontend, decoders): (Vec<&Core>, Vec<(String, Vec<&Core>)>) = if nodes.len() > 1 {
            let frontend_node = *nodes
                .iter()
                .max_by_key(|(node, cores)| {
                    (
                        cores.iter().map(|core| core.capacity).sum::<u64>(),
                        cores.len(),
                        std::cmp::Reverse(**node),
                    )
                })
                .unwrap()
                .0;
            let decoders = nodes
                .iter()
                .filter(|(node, _)| **node != frontend_node)
                .map(|(node, cores)| {
                    let keep = (cores.len() - cores.len() / 5).max(1);
                    (format!("node-{node}"), cores[..keep].to_vec())
                })
                .collect();
            (nodes.remove(&frontend_node).unwrap(), decoders)
        } else {
            let cores: Vec<&Core> = self.cores.iter().collect();
            let fastest = cores.iter().map(|core| core.capacity).max().unwrap_or(0);
            let (fast, slow): (Vec<&Core>, Vec<&Core>) = cores.iter().partition(|core| core.capacity * 10 >= fastest * 9);
            if !fast.is_empty() && !slow.is_empty() {
                (fast, group_by_cache(&slow, "efficiency"))
            } else if cores.len() <= 2 {
                let last = cores[cores.len() - 1];
                (cores.clone(), vec![("shared".into(), vec![last])])
            } else {
                let half = cores.len().div_ceil(2);
                (cores[..half].to_vec(), group_by_cache(&cores[half..], "decoder"))
            }
        };
        let frontend_cpus: Vec<usize> = frontend.iter().map(|core| core.cpu).collect();
        // Workers and the dataflow owner spin; keep two more CPUs for Tokio and input delivery.
        let reserve = (frontend_cpus.len() / 5).max(3);
        let decoder_pools = decoders
            .into_iter()
            .map(|(name, cores)| {
                // Pools on CPUs of their own poll like the block workers; a
                // pool sharing a frontend CPU sleeps at once.
                let dedicated = cores.iter().all(|core| !frontend_cpus.contains(&core.cpu));
                DecoderPoolConfig {
                    name,
                    cpus: format_cpus(&cores.iter().map(|core| core.cpu).collect::<Vec<_>>()),
                    max_initializations: cores.len().min(2),
                    idle_spin_us: if dedicated { DEDICATED_IDLE_SPIN_US } else { 0 },
                    prebuild: false,
                }
            })
            .collect();
        ThreadPlan {
            block_worker_threads: frontend_cpus.len().saturating_sub(reserve).max(1),
            frontend_cpus,
            tokio_worker_threads: 2,
            decoder_pools,
        }
    }
}

/// The effective cgroup v2 cpuset named by `membership` (the contents of
/// `/proc/self/cgroup`) under the hierarchy `root`, from its nearest ancestor defining one.
fn cgroup_cpus(membership: &str, root: &Path) -> Option<BTreeSet<usize>> {
    let relative = membership.lines().find_map(|line| line.strip_prefix("0::"))?;
    let mut directory = root.join(relative.trim_start_matches('/'));
    loop {
        if let Ok(text) = std::fs::read_to_string(directory.join("cpuset.cpus.effective"))
            && let Ok(cpus) = parse_cpus(&text)
        {
            return Some(cpus.into_iter().collect());
        }
        if directory == root || !directory.pop() {
            return None;
        }
    }
}

fn group_by_cache<'a>(cores: &[&'a Core], prefix: &str) -> Vec<(String, Vec<&'a Core>)> {
    let mut groups: BTreeMap<Option<usize>, Vec<&Core>> = BTreeMap::new();
    for &core in cores {
        groups.entry(core.llc).or_default().push(core);
    }
    let count = groups.len();
    groups
        .into_values()
        .enumerate()
        .map(|(index, cores)| {
            let name = if count == 1 {
                prefix.to_string()
            } else {
                format!("{prefix}-{index}")
            };
            (name, cores)
        })
        .collect()
}

fn caches(directory: &Path) -> io::Result<(Option<usize>, Option<usize>)> {
    let mut l2 = None;
    let mut llc: Option<(u64, usize)> = None;
    let Ok(entries) = std::fs::read_dir(directory.join("cache")) else {
        return Ok((None, None));
    };
    for entry in entries {
        let path = entry?.path();
        let read = |name: &str| std::fs::read_to_string(path.join(name)).map(|text| text.trim().to_string());
        let (Ok(level), Ok(kind), Ok(shared)) = (read("level"), read("type"), read("shared_cpu_list")) else {
            continue;
        };
        if kind == "Instruction" {
            continue;
        }
        let (Ok(level), Ok(shared)) = (level.parse::<u64>(), parse_cpus(&shared)) else {
            continue;
        };
        let lowest = shared[0];
        if level == 2 {
            l2 = Some(lowest);
        }
        llc = llc.max(Some((level, lowest)));
    }
    Ok((l2, llc.map(|(_, lowest)| lowest)))
}

/// Restrict the calling thread to `cpus`.
///
/// # Errors
/// Fails for CPUs outside the supported mask or when the kernel rejects the set.
pub fn bind_current_thread(cpus: &[usize]) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let size = usize::try_from(libc::CPU_SETSIZE).unwrap_or(0);
        if cpus.is_empty() || cpus.iter().any(|&cpu| cpu >= size) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CPU set is empty or exceeds the supported affinity mask",
            ));
        }
        // cpu_set_t is a plain bitset; CPU_SET is only called with in-range indices.
        let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let result = unsafe {
            libc::CPU_ZERO(&mut mask);
            for &cpu in cpus {
                libc::CPU_SET(cpu, &mut mask);
            }
            libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &raw const mask)
        };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpus;
        Err(io::Error::new(io::ErrorKind::Unsupported, "CPU affinity requires Linux"))
    }
}

/// The plan for the current process, if its topology can be detected.
///
/// # Errors
/// Propagates topology detection failures.
pub fn default_plan() -> io::Result<ThreadPlan> {
    static PLAN: std::sync::OnceLock<Result<ThreadPlan, String>> = std::sync::OnceLock::new();
    PLAN.get_or_init(|| {
        Topology::detect()
            .map(|topology| topology.plan())
            .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(io::Error::other)
}

#[cfg(test)]
#[path = "../../tests/unit/topology_test.rs"]
mod tests;
