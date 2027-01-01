#[cfg(feature = "cli")]
use crate::misc::util::help_message;
#[cfg(feature = "cli")]
use clap::ValueEnum;
use serde::Serialize;
use std::sync::Arc;
pub mod backend;
pub mod executor;
mod service;
pub(crate) mod worker_trace;
pub use backend::{DecodeError, DecodeRequest, DecoderBackend, DecoderInstance, ExecutorConfig, InstanceBackend};
pub use executor::{DecoderExecutor, DecoderPoolConfig, PinnedPools, RayonExecutor};
pub use service::Decoder;
pub(crate) use service::SharedDecodingHypergraph;
#[cfg(feature = "cli")]
use tonic::transport::server::Router;
use tonic::{Request, Status};

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Debug)]
#[cfg_attr(feature = "cli", derive(ValueEnum))]
pub enum DecoderType {
    /// a naive decoder that returns no errors
    #[cfg_attr(feature = "cli", value(name = "naive", alias = "black-box-naive"))]
    BlackBoxNaive,
    /// using the native `fusion-blossom` MWPM decoder
    #[cfg(feature = "mwpm")]
    #[cfg_attr(feature = "cli", value(name = "mwpm", alias = "black-box-mwpm"))]
    BlackBoxMwpm,
    /// using the native hypergraph MWPF decoder
    #[cfg(feature = "mwpf")]
    #[cfg_attr(feature = "cli", value(name = "mwpf", alias = "black-box-mwpf"))]
    BlackBoxMwpf,
    /// using `PyMatching`'s sparse-blossom MWPM
    #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
    #[cfg_attr(feature = "cli", value(name = "pymatching", alias = "black-box-pymatching"))]
    BlackBoxPyMatching,
    /// using Fusion Blossom in union-find mode
    #[cfg(feature = "mwpm")]
    #[cfg_attr(feature = "cli", value(name = "uf", alias = "black-box-uf"))]
    BlackBoxUf,
    /// using MWPF in hypergraph union-find mode
    #[cfg(feature = "mwpf")]
    #[cfg_attr(feature = "cli", value(name = "huf", alias = "black-box-huf"))]
    BlackBoxHuf,
    /// using the public `relay-bp` crate as a blackbox (default f64)
    #[cfg(feature = "relay-bp")]
    #[cfg_attr(feature = "cli", value(name = "relay-bp", alias = "black-box-relay-bp"))]
    BlackBoxRelayBP,
    #[cfg(feature = "relay-bp")]
    #[cfg_attr(feature = "cli", value(name = "relay-bp-f32", alias = "black-box-relay-bp-f32"))]
    BlackBoxRelayBpF32,
    /// using a Python-defined decoder as a blackbox
    #[cfg(feature = "python")]
    #[cfg_attr(feature = "cli", value(name = "python", alias = "black-box-python"))]
    BlackBoxPython,
    /// using Google's Tesseract beam-search decoder as a blackbox
    #[cfg(feature = "tesseract")]
    #[cfg_attr(feature = "cli", value(name = "tesseract", alias = "black-box-tesseract"))]
    BlackBoxTesseract,
    /// loading a decoder from a binary-only shared library at runtime via the C ABI
    #[cfg(feature = "dylib")]
    #[cfg_attr(feature = "cli", value(name = "dyn-lib", alias = "black-box-dyn-lib"))]
    BlackBoxDynLib,
    /// another decoder with a deadline, at which it returns the empty correction
    Deadline,
    /// a mock decoder that returns no errors, with configurable latency
    Mock,
}

impl crate::controller::ParseByName for DecoderType {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "naive" | "black-box-naive" => Some(Self::BlackBoxNaive),
            #[cfg(feature = "mwpm")]
            "mwpm" | "black-box-mwpm" => Some(Self::BlackBoxMwpm),
            #[cfg(feature = "mwpf")]
            "mwpf" | "black-box-mwpf" => Some(Self::BlackBoxMwpf),
            #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
            "pymatching" | "black-box-pymatching" => Some(Self::BlackBoxPyMatching),
            #[cfg(feature = "mwpm")]
            "uf" | "black-box-uf" => Some(Self::BlackBoxUf),
            #[cfg(feature = "mwpf")]
            "huf" | "black-box-huf" => Some(Self::BlackBoxHuf),
            #[cfg(feature = "relay-bp")]
            "relay-bp" | "black-box-relay-bp" => Some(Self::BlackBoxRelayBP),
            #[cfg(feature = "relay-bp")]
            "relay-bp-f32" | "black-box-relay-bp-f32" => Some(Self::BlackBoxRelayBpF32),
            #[cfg(feature = "python")]
            "python" | "black-box-python" => Some(Self::BlackBoxPython),
            #[cfg(feature = "tesseract")]
            "tesseract" | "black-box-tesseract" => Some(Self::BlackBoxTesseract),
            #[cfg(feature = "dylib")]
            "dyn-lib" | "black-box-dyn-lib" => Some(Self::BlackBoxDynLib),
            "deadline" => Some(Self::Deadline),
            "mock" => Some(Self::Mock),
            _ => None,
        }
    }

    fn variant_names() -> Vec<&'static str> {
        #[allow(unused_mut)]
        let mut names = vec!["naive", "black-box-naive"];
        #[cfg(feature = "relay-bp")]
        names.extend(["relay-bp", "relay-bp-f32", "black-box-relay-bp", "black-box-relay-bp-f32"]);
        #[cfg(feature = "mwpm")]
        names.extend(["mwpm", "uf", "black-box-mwpm", "black-box-uf"]);
        #[cfg(feature = "mwpf")]
        names.extend(["mwpf", "huf", "black-box-mwpf", "black-box-huf"]);
        #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
        names.extend(["pymatching", "black-box-pymatching"]);
        #[cfg(feature = "python")]
        names.extend(["python", "black-box-python"]);
        #[cfg(feature = "tesseract")]
        names.extend(["tesseract", "black-box-tesseract"]);
        #[cfg(feature = "dylib")]
        names.extend(["dyn-lib", "black-box-dyn-lib"]);
        names.extend(["deadline", "mock"]);
        names
    }
}

pub mod blackbox_decoder {
    include!("proto/deq.decoder.blackbox_decoder.rs");
    include!("proto/deq.decoder.blackbox_decoder.fields.rs");

    /// The correction that consists of these hyperedges.
    impl From<Vec<u64>> for ParityFactor {
        fn from(subgraph: Vec<u64>) -> Self {
            Self {
                subgraph,
                ..Default::default()
            }
        }
    }
}

pub mod blackbox_util;
pub mod decoder_features;
pub use decoder_features::DecoderFeatures;
pub mod deadline_decoder;
pub use deadline_decoder::DeadlineDecoder;
pub mod mock_decoder;
pub mod test_harness;
pub mod test_problems;

pub mod naive_decoder;
pub use mock_decoder::MockDecoder;

#[cfg(feature = "dylib")]
pub mod dyn_lib_decoder;
#[cfg(feature = "mwpf")]
pub mod huf_decoder;
#[cfg(feature = "mwpf")]
pub mod mwpf_decoder;
#[cfg(feature = "mwpm")]
pub mod mwpm_decoder;
#[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
pub mod pymatching_decoder;
#[cfg(feature = "python")]
pub mod python_decoder;
#[cfg(feature = "relay-bp")]
pub mod relay_bp_decoder;
#[cfg(feature = "tesseract")]
pub mod tesseract_decoder;
#[cfg(feature = "tesseract")]
mod tesseract_ffi;
#[cfg(feature = "mwpm")]
pub mod uf_decoder;

/// The executor selected by a decoder configuration's `parallel` or `pools`.
///
/// # Errors
/// Fails for an invalid executor configuration or pools that cannot start.
pub fn executor_from(configuration: &serde_json::Value) -> Result<DecoderExecutor, String> {
    let config: ExecutorConfig = serde_json::from_value(configuration.clone()).map_err(|error| error.to_string())?;
    DecoderExecutor::from_config(&config)
}

impl DecoderType {
    pub fn create(&self, config: serde_json::Value) -> DynDecoder {
        self.create_with_executor(config, None)
    }

    /// Create a decoder on `executor`, or on the executor its configuration selects. `"pools": "auto"` fits the pools to the
    /// processor, and `"prebuild": true` next to it applies to each of them.
    ///
    /// # Panics
    /// Panics on an invalid configuration, including executor settings alongside
    /// a shared executor, and for a decoder with a deadline on a shared executor.
    pub fn create_with_executor(self, mut config: serde_json::Value, executor: Option<Arc<DecoderExecutor>>) -> DynDecoder {
        if self == Self::Deadline {
            assert!(executor.is_none(), "a decoder with a deadline cannot share an executor");
            return DynDecoder::Deadline(Arc::new(DeadlineDecoder::new(config)));
        }
        if config.get("pools").and_then(serde_json::Value::as_str) == Some("auto") {
            let plan = crate::misc::topology::default_plan()
                .unwrap_or_else(|error| panic!("cannot derive automatic decoder pools: {error}"));
            let prebuild = config.as_object_mut().and_then(|config| config.remove("prebuild"));
            let prebuild = prebuild.is_some_and(|value| value.as_bool().expect("prebuild must be true or false"));
            let pools = plan
                .decoder_pools
                .into_iter()
                .map(|pool| executor::DecoderPoolConfig { prebuild, ..pool });
            config["pools"] = serde_json::to_value(pools.collect::<Vec<_>>()).unwrap();
        }
        let executor = if let Some(executor) = executor {
            assert!(
                config.get("parallel").is_none() && config.get("pools").is_none(),
                "a shared decoder executor owns the worker configuration"
            );
            executor
        } else {
            Arc::new(executor_from(&config).unwrap_or_else(|error| panic!("{error}")))
        };
        DynDecoder::Native(Arc::new(Decoder::new(self.backend(config), executor)))
    }

    /// The decoding algorithm of this type, configured from `config`.
    ///
    /// # Panics
    /// Panics for `Deadline`, which has none of its own.
    #[must_use]
    pub fn backend(self, config: serde_json::Value) -> Arc<dyn DecoderBackend> {
        match self {
            Self::BlackBoxNaive => Arc::new(InstanceBackend::<naive_decoder::NaiveDecoderInstance>::new(config)),
            #[cfg(feature = "mwpm")]
            Self::BlackBoxMwpm => Arc::new(InstanceBackend::<mwpm_decoder::MwpmDecoderInstance>::new(config)),
            #[cfg(feature = "mwpf")]
            Self::BlackBoxMwpf => Arc::new(InstanceBackend::<mwpf_decoder::MwpfDecoderInstance>::new(config)),
            #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
            Self::BlackBoxPyMatching => {
                Arc::new(InstanceBackend::<pymatching_decoder::PyMatchingDecoderInstance>::new(config))
            }
            #[cfg(feature = "mwpm")]
            Self::BlackBoxUf => Arc::new(InstanceBackend::<uf_decoder::UfDecoderInstance>::new(config)),
            #[cfg(feature = "mwpf")]
            Self::BlackBoxHuf => Arc::new(InstanceBackend::<huf_decoder::HufDecoderInstance>::new(config)),
            #[cfg(feature = "relay-bp")]
            Self::BlackBoxRelayBP => Arc::new(InstanceBackend::<relay_bp_decoder::RelayBPDecoderInstance<f64>>::new(config)),
            #[cfg(feature = "relay-bp")]
            Self::BlackBoxRelayBpF32 => {
                Arc::new(InstanceBackend::<relay_bp_decoder::RelayBPDecoderInstance<f32>>::new(config))
            }
            #[cfg(feature = "python")]
            Self::BlackBoxPython => Arc::new(InstanceBackend::<python_decoder::PythonDecoderInstance>::new(config)),
            #[cfg(feature = "tesseract")]
            Self::BlackBoxTesseract => Arc::new(InstanceBackend::<tesseract_decoder::TesseractDecoderInstance>::new(config)),
            #[cfg(feature = "dylib")]
            Self::BlackBoxDynLib => Arc::new(InstanceBackend::<dyn_lib_decoder::DynLibInstance>::new(config)),
            Self::Deadline => panic!("a decoder with a deadline has no algorithm of its own"),
            Self::Mock => Arc::new(InstanceBackend::<mock_decoder::MockDecoderInstance>::new(config)),
        }
    }

    #[cfg(feature = "cli")]
    pub fn config_help() -> String {
        help_message::<naive_decoder::NaiveDecoderConfig>("NaiveDecoderConfig:")
            + &*{
                #[cfg(feature = "mwpm")]
                {
                    help_message::<mwpm_decoder::MwpmDecoderConfig>("MwpmDecoderConfig:")
                        + &*help_message::<uf_decoder::UfDecoderConfig>("UfDecoderConfig:")
                }
                #[cfg(not(feature = "mwpm"))]
                {
                    String::new()
                }
            }
            + &*{
                #[cfg(feature = "mwpf")]
                {
                    help_message::<mwpf_decoder::MwpfDecoderConfig>("MwpfDecoderConfig:")
                        + &*help_message::<huf_decoder::HufDecoderConfig>("HufDecoderConfig:")
                }
                #[cfg(not(feature = "mwpf"))]
                {
                    String::new()
                }
            }
            + &*{
                #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
                {
                    help_message::<pymatching_decoder::PyMatchingDecoderConfig>("PyMatchingDecoderConfig:")
                }
                #[cfg(not(all(feature = "pymatching", not(all(windows, target_arch = "aarch64")))))]
                {
                    String::new()
                }
            }
            + &*{
                #[cfg(feature = "relay-bp")]
                {
                    help_message::<relay_bp_decoder::RelayBPDecoderConfig>("RelayBPDecoderConfig:")
                }
                #[cfg(not(feature = "relay-bp"))]
                {
                    String::new()
                }
            }
            + &*{
                #[cfg(feature = "python")]
                {
                    help_message::<python_decoder::PythonDecoderConfig>("PythonDecoderConfig:")
                }
                #[cfg(not(feature = "python"))]
                {
                    String::new()
                }
            }
            + &*{
                #[cfg(feature = "tesseract")]
                {
                    help_message::<tesseract_decoder::TesseractDecoderConfig>("TesseractDecoderConfig:")
                }
                #[cfg(not(feature = "tesseract"))]
                {
                    String::new()
                }
            }
            + &*{
                #[cfg(feature = "dylib")]
                {
                    help_message::<dyn_lib_decoder::DynLibDecoderConfig>("DynLibDecoderConfig:")
                }
                #[cfg(not(feature = "dylib"))]
                {
                    String::new()
                }
            }
            + &*help_message::<deadline_decoder::DeadlineDecoderConfig>("DeadlineDecoderConfig:")
            + &*help_message::<mock_decoder::MockDecoderConfig>("MockDecoderConfig:")
    }

    #[cfg(not(feature = "cli"))]
    pub fn config_help() -> String {
        String::new()
    }
}

/// A decoding service as coordinators use it.
#[derive(Clone)]
pub enum DynDecoder {
    /// A backend whose solvers run on an executor.
    Native(Arc<Decoder>),
    /// A decoder with a deadline.
    Deadline(Arc<DeadlineDecoder>),
    /// A test double that records every protocol request instead of decoding.
    Mock(Arc<MockDecoder>),
}

impl DynDecoder {
    pub(crate) async fn unload_hypergraphs(&self, hids: &[u64]) -> Result<(), Status> {
        match self {
            Self::Native(decoder) => decoder.unload_hypergraphs(hids).await,
            Self::Deadline(decoder) => Box::pin(decoder.decoder().unload_hypergraphs(hids)).await,
            Self::Mock(decoder) => {
                decoder.unload_hypergraphs(hids).await;
                Ok(())
            }
        }
    }

    /// The executor, which another decoder can share.
    #[must_use]
    pub fn executor(&self) -> Option<&Arc<DecoderExecutor>> {
        match self {
            Self::Native(decoder) => Some(decoder.executor()),
            Self::Deadline(decoder) => decoder.decoder().executor(),
            Self::Mock(_) => None,
        }
    }

    pub(crate) fn execution_capacity(&self) -> Option<usize> {
        self.executor().map(|executor| executor.capacity())
    }

    pub(crate) fn thread_pool(&self) -> Option<&Arc<rayon::ThreadPool>> {
        self.executor().and_then(|executor| executor.rayon_pool())
    }

    #[cfg(feature = "cli")]
    pub fn add_service(&self, router: Router) -> Router {
        match self {
            Self::Native(decoder) => decoder.add_service(router),
            Self::Deadline(decoder) => decoder.add_service(router),
            Self::Mock(decoder) => decoder.add_service(router),
        }
    }

    fn inner(&self) -> &dyn blackbox_decoder::black_box_decoder_server::BlackBoxDecoder {
        match self {
            Self::Native(decoder) => decoder.as_ref(),
            Self::Deadline(decoder) => decoder.as_ref(),
            Self::Mock(decoder) => decoder.as_ref(),
        }
    }

    #[must_use]
    pub fn features(&self) -> DecoderFeatures {
        match self {
            Self::Native(decoder) => decoder.features(),
            Self::Deadline(decoder) => decoder.decoder().features(),
            Self::Mock(decoder) => decoder.supported_features(),
        }
    }

    fn require_features(&self, required: DecoderFeatures) -> Result<(), Status> {
        required
            .require_supported_by(self.features())
            .map_err(|unsupported| Status::failed_precondition(format!("unsupported decoder features: {unsupported}")))
    }

    pub async fn decode(
        &self,
        problem: blackbox_decoder::DecodingProblem,
    ) -> Result<blackbox_decoder::ParityFactor, Status> {
        self.require_features(DecoderFeatures::required(
            problem.decoder_seed.is_some(),
            false,
            problem.loss.is_some(),
        ))?;
        self.inner().decode(Request::new(problem)).await.map(|v| v.into_inner())
    }

    pub(crate) async fn decode_shared(
        &self,
        hypergraph: Arc<SharedDecodingHypergraph>,
        syndrome: crate::util::BitVector,
        loss: Option<blackbox_decoder::LossInfo>,
        decoder_seed: Option<u64>,
    ) -> Result<blackbox_decoder::ParityFactor, Status> {
        self.require_features(DecoderFeatures::required(decoder_seed.is_some(), false, loss.is_some()))?;
        match self {
            Self::Native(decoder) => decoder.decode_shared(hypergraph, syndrome, loss, decoder_seed).await,
            Self::Deadline(decoder) => decoder.decode_shared(hypergraph, syndrome, loss, decoder_seed).await,
            Self::Mock(_) => {
                self.decode(blackbox_decoder::DecodingProblem {
                    hypergraph: Some(hypergraph.graph().clone()),
                    syndrome: Some(syndrome),
                    loss,
                    decoder_seed,
                })
                .await
            }
        }
    }

    pub async fn load_hypergraph(
        &self,
        hypergraph: blackbox_decoder::DecodingHypergraph,
    ) -> Result<blackbox_decoder::LoadHypergraphResponse, Status> {
        self.inner()
            .load_hypergraph(Request::new(hypergraph))
            .await
            .map(|v| v.into_inner())
    }

    pub async fn decode_loaded(
        &self,
        problem: blackbox_decoder::LoadedDecodingProblem,
    ) -> Result<blackbox_decoder::ParityFactor, Status> {
        let required = DecoderFeatures::required(
            problem.decoder_seed.is_some(),
            !problem.reweights.is_empty(),
            problem.loss.is_some(),
        );
        self.require_features(required)?;
        self.inner()
            .decode_loaded(Request::new(problem))
            .await
            .map(|v| v.into_inner())
    }

    pub async fn reset(&self, flags: blackbox_decoder::ResetRequest) -> Result<(), Status> {
        self.inner().reset(Request::new(flags)).await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::ParseByName;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn automatic_pools_may_prebuild_their_solvers() {
        let graph = || blackbox_decoder::DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![],
        };
        for (config, all) in [
            (serde_json::json!({"pools": "auto"}), false),
            (serde_json::json!({"pools": "auto", "prebuild": false}), false),
            (serde_json::json!({"pools": "auto", "prebuild": true}), true),
        ] {
            let decoder = DecoderType::Mock.create(config);
            decoder.load_hypergraph(graph()).await.unwrap();
            let DynDecoder::Native(decoder) = decoder else {
                panic!("expected a native decoder")
            };
            let workers = decoder.executor().capacity() as u64;
            assert_eq!(decoder.solvers_built(), if all { workers } else { 1 });
        }
    }

    #[cfg(feature = "cli")]
    #[test]
    fn config_help_lists_the_configs_of_the_available_decoders() {
        let help = DecoderType::config_help();
        for (section, available) in [
            ("NaiveDecoderConfig:", true),
            ("MwpmDecoderConfig:", cfg!(feature = "mwpm")),
            ("UfDecoderConfig:", cfg!(feature = "mwpm")),
            ("MwpfDecoderConfig:", cfg!(feature = "mwpf")),
            ("HufDecoderConfig:", cfg!(feature = "mwpf")),
            (
                "PyMatchingDecoderConfig:",
                cfg!(all(feature = "pymatching", not(all(windows, target_arch = "aarch64")))),
            ),
            ("RelayBPDecoderConfig:", cfg!(feature = "relay-bp")),
            ("PythonDecoderConfig:", cfg!(feature = "python")),
            ("TesseractDecoderConfig:", cfg!(feature = "tesseract")),
            ("DynLibDecoderConfig:", cfg!(feature = "dylib")),
            ("DeadlineDecoderConfig:", true),
            ("MockDecoderConfig:", true),
        ] {
            assert_eq!(help.lines().any(|line| line.starts_with(section)), available, "{section}");
        }
    }

    #[tokio::test]
    async fn every_backend_shares_capabilities_and_shared_decoding_on_an_executor() {
        let backends = [
            DecoderType::BlackBoxNaive,
            DecoderType::Mock,
            #[cfg(feature = "relay-bp")]
            DecoderType::BlackBoxRelayBP,
            #[cfg(feature = "relay-bp")]
            DecoderType::BlackBoxRelayBpF32,
            #[cfg(feature = "mwpm")]
            DecoderType::BlackBoxMwpm,
            #[cfg(feature = "mwpm")]
            DecoderType::BlackBoxUf,
            #[cfg(feature = "mwpf")]
            DecoderType::BlackBoxMwpf,
            #[cfg(feature = "mwpf")]
            DecoderType::BlackBoxHuf,
            #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
            DecoderType::BlackBoxPyMatching,
            #[cfg(feature = "tesseract")]
            DecoderType::BlackBoxTesseract,
        ];
        let graph = blackbox_decoder::DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![blackbox_decoder::Hyperedge {
                vertices: vec![0],
                probability: 0.1,
                observable_flips: None,
            }],
        };
        let syndrome = crate::util::BitVector {
            size: 1,
            data: vec![0x80],
        };
        for kind in backends {
            let graph = Arc::new(SharedDecodingHypergraph::new(graph.clone()));
            let decoder = kind.create(serde_json::json!({"parallel": 1}));
            assert_eq!(decoder.execution_capacity(), Some(1), "{kind:?}");
            #[cfg(feature = "cli")]
            assert_eq!(
                decoder.features().to_proto(),
                decoder.inner().get_capabilities(Request::new(())).await.unwrap().into_inner(),
                "{kind:?}",
            );
            let expected = decoder
                .decode(blackbox_decoder::DecodingProblem {
                    hypergraph: Some(graph.graph().clone()),
                    syndrome: Some(syndrome.clone()),
                    loss: None,
                    decoder_seed: None,
                })
                .await
                .unwrap();
            let actual = decoder
                .decode_shared(Arc::clone(&graph), syndrome.clone(), None, None)
                .await
                .unwrap();
            assert_eq!(actual, expected, "{kind:?}");
        }
    }

    #[test]
    fn manual_parser_accepts_short_and_legacy_names() {
        let names = [
            ("naive", "black-box-naive", DecoderType::BlackBoxNaive),
            #[cfg(feature = "mwpm")]
            ("mwpm", "black-box-mwpm", DecoderType::BlackBoxMwpm),
            #[cfg(feature = "mwpf")]
            ("mwpf", "black-box-mwpf", DecoderType::BlackBoxMwpf),
            #[cfg(feature = "mwpm")]
            ("uf", "black-box-uf", DecoderType::BlackBoxUf),
            #[cfg(feature = "mwpf")]
            ("huf", "black-box-huf", DecoderType::BlackBoxHuf),
            #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
            ("pymatching", "black-box-pymatching", DecoderType::BlackBoxPyMatching),
            #[cfg(feature = "relay-bp")]
            ("relay-bp", "black-box-relay-bp", DecoderType::BlackBoxRelayBP),
            #[cfg(feature = "relay-bp")]
            ("relay-bp-f32", "black-box-relay-bp-f32", DecoderType::BlackBoxRelayBpF32),
            #[cfg(feature = "python")]
            ("python", "black-box-python", DecoderType::BlackBoxPython),
            #[cfg(feature = "tesseract")]
            ("tesseract", "black-box-tesseract", DecoderType::BlackBoxTesseract),
            #[cfg(feature = "dylib")]
            ("dyn-lib", "black-box-dyn-lib", DecoderType::BlackBoxDynLib),
        ];
        for (short, legacy, expected) in names {
            assert_eq!(DecoderType::from_name(short), Some(expected));
            assert_eq!(DecoderType::from_name(legacy), Some(expected));
            assert!(DecoderType::variant_names().contains(&short));
            assert!(DecoderType::variant_names().contains(&legacy));
        }
    }
}
