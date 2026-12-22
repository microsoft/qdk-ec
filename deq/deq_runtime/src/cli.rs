use crate::benchmark::BenchmarkCommands;
#[cfg(feature = "python")]
use crate::misc::parser::SerdeJsonParser;
use crate::server::ServerConfigs;
#[cfg(feature = "python")]
use clap::builder::ValueParser;
use clap::builder::styling;
use clap::{Parser, Subcommand};
#[cfg(feature = "python")]
use serde_json::json;
use std::env;
#[cfg(feature = "python")]
use std::path::PathBuf;

#[derive(Parser, Clone)]
#[clap(author = clap::crate_authors!(", "))]
#[clap(version = env!("CARGO_PKG_VERSION"))]
#[clap(about = env!("CARGO_PKG_DESCRIPTION"))]
#[clap(color = clap::ColorChoice::Auto)]
#[clap(
    styles = styling::Styles
        ::styled()
        .header(styling::AnsiColor::Green.on_default() | styling::Effects::BOLD)
        .usage(styling::AnsiColor::Green.on_default() | styling::Effects::BOLD)
        .literal(styling::AnsiColor::Cyan.on_default() | styling::Effects::BOLD)
        .placeholder(styling::AnsiColor::Cyan.on_default())
)]
#[clap(propagate_version = true)]
#[clap(subcommand_required = true)]
#[clap(arg_required_else_help = true)]
pub struct Cli {
    #[clap(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Clone)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    Server(ServerConfigs),
    /// built-in benchmarks
    Benchmark {
        #[clap(subcommand)]
        command: BenchmarkCommands,
    },
    /// Stream physical measurement samples of a .deq.jit program to a Stim b8 file
    SampleJit {
        /// the .deq.jit library with an embedded program
        input: std::path::PathBuf,
        /// the output file; each shot is padded to a whole byte; a `.gz` name
        /// gzip-compresses it
        output: std::path::PathBuf,
        /// random seed; drawn from the OS when omitted
        #[clap(long)]
        seed: Option<u64>,
        /// number of shots
        #[clap(long, default_value_t = 1)]
        shots: u64,
        /// set measurements and readouts left free by the checks and assertions
        /// to 0 instead of random bits, which makes samples efficiently compressible
        #[clap(long)]
        fixed_gauge: bool,
        /// sampling and compression threads; 0 uses every available CPU (the
        /// samples do not depend on it)
        #[clap(long, default_value_t = 0)]
        threads: usize,
        /// optional Stim `b8` file (or `.gz`) receiving the heralded loss mask
        #[clap(long)]
        loss_b8: Option<std::path::PathBuf>,
    },
    /// Print the detected CPU topology and the default thread placement as JSON
    ///
    /// The `decoder_config` and `coordinator_config` objects can be edited and
    /// passed to `server --decoder-config` and `--coordinator-config`; the
    /// environment variables apply to the server process.
    ThreadPlan,
    /// Run the standard decoder test suite against a user-provided decoder
    #[cfg(feature = "python")]
    Test {
        #[clap(subcommand)]
        command: TestCommands,
    },
}

#[cfg(feature = "python")]
#[derive(Subcommand, Clone)]
enum TestCommands {
    /// Run the standard suite against a Python decoder defined in a *.py file
    PythonDecoder {
        /// Path to the Python decoder file (must expose a `Decoder` class with optional static `supported_features()`, plus `__init__(hypergraph, config)`, `decode(...)`, and `reset()`)
        #[clap(long)]
        file: PathBuf,
        /// Optional Python-decoder configuration as a JSON object
        #[clap(long, default_value_t = json!({}), value_parser = ValueParser::new(SerdeJsonParser))]
        py_config: serde_json::Value,
    },
}

impl Cli {
    pub async fn run(self) {
        match self.command {
            Commands::Server(configs) => {
                configs.run().await;
            }
            Commands::Benchmark { command } => {
                command.run().await;
            }
            Commands::SampleJit {
                input,
                output,
                seed,
                shots,
                fixed_gauge,
                threads,
                loss_b8,
            } => {
                use rand::Rng;
                let seed = seed.unwrap_or_else(|| rand::rng().next_u64());
                let options = crate::jit::sampler::JitSampleOptions {
                    seed,
                    shots,
                    fixed_gauge,
                    threads,
                    loss_output: loss_b8,
                };
                match crate::jit::sampler::sample_jit_file(&input, &output, &options) {
                    Ok(summary) => println!("{}", summary.to_json(seed)),
                    Err(error) => {
                        eprintln!("sample-jit failed: {error}");
                        std::process::exit(1);
                    }
                }
            }
            Commands::ThreadPlan => match thread_plan_json() {
                Ok(text) => println!("{text}"),
                Err(error) => {
                    eprintln!("cannot detect the CPU topology: {error}");
                    std::process::exit(1);
                }
            },
            #[cfg(feature = "python")]
            Commands::Test { command } => {
                command.run().await;
            }
        }
    }
}

#[cfg(feature = "python")]
impl TestCommands {
    pub async fn run(self) {
        match self {
            TestCommands::PythonDecoder { file, py_config } => {
                run_python_decoder_test(file, py_config).await;
            }
        }
    }
}

#[cfg(feature = "python")]
async fn run_python_decoder_test(file: PathBuf, py_config: serde_json::Value) {
    use crate::decoder::DecoderType;
    use crate::decoder::test_harness::run_standard_suite;

    let config = serde_json::json!({
        "file": file.to_string_lossy(),
        "py_config": py_config,
    });
    let decoder = DecoderType::BlackBoxPython.create(config);
    let report = run_standard_suite(&decoder).await;
    for line in report.summary_lines() {
        println!("{line}");
    }
    let passed = report.pass_count();
    let total = report.total();
    println!("passed: {passed}/{total}");
    if passed != total {
        std::process::exit(1);
    }
}

pub async fn execute_in_cli<'a>(iter: impl Iterator<Item = &'a String> + Clone, print_command: bool) {
    if print_command {
        print!("[command]");
        for word in iter.clone() {
            if word.contains(char::is_whitespace) {
                print!("'{word}' ");
            } else {
                print!("{word} ");
            }
        }
        println!();
    }
    Cli::parse_from(iter).run().await;
}

/// The detected topology and its default thread placement.
///
/// # Errors
/// Fails when the topology cannot be detected.
pub fn thread_plan_json() -> std::io::Result<String> {
    use crate::coordinator::block_coordinator::BlockCoordinatorConfig;
    use crate::misc::topology::{Topology, format_cpus};
    let topology = Topology::detect()?;
    let plan = topology.plan();
    let frontend = format_cpus(&plan.frontend_cpus);
    let coordinator_config = BlockCoordinatorConfig {
        worker_threads: plan.block_worker_threads,
        cpus: frontend.clone(),
        ..BlockCoordinatorConfig::default()
    };
    let document = serde_json::json!({
        "topology": topology,
        "frontend_cpus": frontend,
        "environment": {"TOKIO_WORKER_THREADS": plan.tokio_worker_threads.to_string()},
        "decoder_config": {"pools": plan.decoder_pools},
        "coordinator_config": coordinator_config,
    });
    Ok(serde_json::to_string_pretty(&document).unwrap())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn thread_plan_lists_the_detected_topology_and_decoder_pools() {
        let document: serde_json::Value = serde_json::from_str(&super::thread_plan_json().unwrap()).unwrap();
        assert!(!document["topology"]["cores"].as_array().unwrap().is_empty());
        assert!(!document["frontend_cpus"].as_str().unwrap().is_empty());
        assert_eq!(document["environment"]["TOKIO_WORKER_THREADS"], "2");
        assert!(!document["decoder_config"]["pools"].as_array().unwrap().is_empty());
        let coordinator = &document["coordinator_config"];
        assert_eq!(coordinator["cpus"], document["frontend_cpus"]);
        assert!(coordinator["worker_threads"].as_u64().unwrap() > 0);
    }
}
