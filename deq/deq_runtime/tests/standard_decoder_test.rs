//! Integration tests for the standard decoder test suite.
//!
//! Each decoder is exercised with a closure declaring the expected pass/fail
//! outcome for every (problem, case, path) entry. The closure is the *test's*
//! policy — the `test_problems` and `test_harness` modules do not assume
//! anything about which cases should pass.

use std::sync::Arc;

#[cfg(feature = "python")]
use std::io::Write;

use deq_runtime::decoder::blackbox_decoder::{
    DecodingHypergraph, DecodingProblem, EdgeReweight, Hyperedge, LoadedDecodingProblem, LossInfo, LossSite,
};
use deq_runtime::decoder::test_harness::{Outcome, Path, SuiteReport, run_standard_suite};
use deq_runtime::decoder::test_problems::standard_test_problems;
use deq_runtime::decoder::{DecoderFeatures, DynDecoder, MockDecoder};
use deq_runtime::util::BitVector;

type ExpectedPassFn = fn(problem: &str, case: &str, path: Path) -> bool;

#[cfg(feature = "relay-bp")]
#[tokio::test]
async fn relay_bp_nonconvergence_is_an_explicit_failure_not_an_invalid_success() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxRelayBP
        .create(serde_json::json!({"parallel":1,"num_sets":0,"pre_iter":20}));
    let graph = DecodingHypergraph {
        vertex_num: 2,
        hyperedges: vec![Hyperedge {
            vertices: vec![0, 1],
            probability: 0.1,
            observable_flips: None,
        }],
    };
    let loaded = decoder.load_hypergraph(graph.clone()).await.unwrap().hid;
    for use_loaded in [false, true] {
        let syndrome = Some(BitVector {
            size: 2,
            data: vec![0x80],
        });
        let error = if use_loaded {
            decoder
                .decode_loaded(LoadedDecodingProblem {
                    hid: loaded,
                    syndrome,
                    ..Default::default()
                })
                .await
                .unwrap_err()
        } else {
            decoder
                .decode(DecodingProblem {
                    hypergraph: Some(graph.clone()),
                    syndrome,
                    ..Default::default()
                })
                .await
                .unwrap_err()
        };
        assert_eq!(error.code(), tonic::Code::Internal);
        assert!(error.message().contains("Relay-BP did not converge"));
        let syndrome = Some(BitVector {
            size: 2,
            data: vec![0xc0],
        });
        let result = if use_loaded {
            decoder
                .decode_loaded(LoadedDecodingProblem {
                    hid: loaded,
                    syndrome,
                    ..Default::default()
                })
                .await
                .unwrap()
        } else {
            decoder
                .decode(DecodingProblem {
                    hypergraph: Some(graph.clone()),
                    syndrome,
                    ..Default::default()
                })
                .await
                .unwrap()
        };
        assert_eq!(result.subgraph, vec![0]);
    }
}

/// Compare a [`SuiteReport`] against an expected-pass policy. Panics with a
/// readable summary on any discrepancy.
fn assert_matches_policy(report: &SuiteReport, expected_pass: ExpectedPassFn) {
    let mut mismatches: Vec<String> = Vec::new();
    for result in &report.results {
        let expected = expected_pass(result.problem, result.case, result.path);
        let actual = result.outcome.is_pass();
        if expected != actual {
            let detail = match &result.outcome {
                Outcome::Pass => "Pass".to_string(),
                Outcome::InvalidSubgraph { returned } => format!("InvalidSubgraph(returned={returned:?})"),
                Outcome::RpcError(msg) => format!("RpcError({msg})"),
            };
            mismatches.push(format!(
                "  {}/{}/{}: expected {}, got {}",
                result.problem,
                result.case,
                result.path.as_str(),
                if expected { "Pass" } else { "Fail" },
                detail,
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "decoder outcome did not match expectations:\n{}",
        mismatches.join("\n"),
    );
}

/// Every standard case must appear in the report exactly once per API path.
fn assert_full_coverage(report: &SuiteReport) {
    for problem in standard_test_problems() {
        for case in &problem.cases {
            for path in [Path::Decode, Path::DecodeLoaded] {
                assert!(
                    report.get(problem.name, case.name, path).is_some(),
                    "missing entry for {}/{}/{}",
                    problem.name,
                    case.name,
                    path.as_str(),
                );
            }
        }
    }
}

/// Policy shared by decoders that always return an empty subgraph:
/// only the zero-syndrome cases satisfy the parity-factor check.
fn always_empty_subgraph_policy(_problem: &str, case: &str, _path: Path) -> bool {
    case == "zero"
}

/// Policy for real decoders that should solve every standard problem.
#[cfg(any(feature = "relay-bp", feature = "mwpf", feature = "tesseract", feature = "python"))]
fn always_pass_policy(_problem: &str, _case: &str, _path: Path) -> bool {
    true
}

/// Policy for matching decoders, which drop hyperedges of more than two checks.
#[cfg(any(feature = "mwpm", all(feature = "pymatching", not(all(windows, target_arch = "aarch64")))))]
fn mwpm_policy(problem: &str, case: &str, _path: Path) -> bool {
    problem != "single_hyperedge_3" || case == "zero"
}

async fn assert_accepts_all_features(decoder: &DynDecoder) {
    assert_eq!(decoder.features(), DecoderFeatures::REWEIGHTS | DecoderFeatures::LOSS);
    let hypergraph = DecodingHypergraph {
        vertex_num: 1,
        hyperedges: vec![Hyperedge {
            observable_flips: None,
            vertices: vec![0],
            probability: 0.1,
        }],
    };
    let syndrome = BitVector {
        size: 1,
        data: vec![0b1000_0000],
    };
    let loss = LossInfo {
        sites: vec![LossSite {
            source_edges: vec![0],
            probability: 0.2,
            ..Default::default()
        }],
    };

    let parity_factor = decoder
        .decode(DecodingProblem {
            hypergraph: Some(hypergraph.clone()),
            syndrome: Some(syndrome.clone()),
            loss: Some(loss.clone()),
            decoder_seed: None,
        })
        .await
        .unwrap();
    assert!(parity_factor.subgraph.is_empty());

    let hid = decoder.load_hypergraph(hypergraph).await.unwrap().hid;
    let parity_factor = decoder
        .decode_loaded(LoadedDecodingProblem {
            hid,
            syndrome: Some(syndrome),
            reweights: vec![EdgeReweight {
                edge: 0,
                probability: 0.25,
            }],
            loss: Some(loss),
            decoder_seed: None,
        })
        .await
        .unwrap();
    assert!(parity_factor.subgraph.is_empty());
}

async fn assert_accepts_isolated_zero_vertex(decoder: &DynDecoder) {
    let hypergraph = DecodingHypergraph {
        vertex_num: 2,
        hyperedges: vec![Hyperedge {
            observable_flips: None,
            vertices: vec![0],
            probability: 0.1,
        }],
    };
    let syndrome = BitVector {
        size: 2,
        data: vec![0b1000_0000],
    };

    decoder
        .decode(DecodingProblem {
            hypergraph: Some(hypergraph.clone()),
            syndrome: Some(syndrome.clone()),
            loss: None,
            decoder_seed: None,
        })
        .await
        .unwrap();

    let hid = decoder.load_hypergraph(hypergraph).await.unwrap().hid;
    decoder
        .decode_loaded(LoadedDecodingProblem {
            hid,
            syndrome: Some(syndrome),
            ..Default::default()
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn test_naive_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxNaive.create(serde_json::json!({}));
    assert_accepts_all_features(&decoder).await;
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_empty_subgraph_policy);
}

#[tokio::test]
async fn test_mock_decoder() {
    let decoder = DynDecoder::Mock(Arc::new(MockDecoder::new()));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_empty_subgraph_policy);
}

#[cfg(feature = "mwpm")]
#[tokio::test]
async fn test_mwpm_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxMwpm.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, mwpm_policy);
}

#[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
#[tokio::test]
async fn test_pymatching_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPyMatching.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, mwpm_policy);
}

#[cfg(feature = "mwpf")]
#[tokio::test]
async fn test_mwpf_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxMwpf.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_pass_policy);
}

#[cfg(feature = "mwpm")]
#[tokio::test]
async fn test_uf_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxUf.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, mwpm_policy);
}

#[cfg(feature = "mwpf")]
#[tokio::test]
async fn test_huf_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxHuf.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_pass_policy);
}

#[cfg(feature = "relay-bp")]
#[tokio::test]
async fn test_relay_bp_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxRelayBP.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_pass_policy);
}

#[cfg(feature = "tesseract")]
#[tokio::test]
async fn test_tesseract_decoder() {
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxTesseract.create(serde_json::json!({}));
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_pass_policy);
}

#[cfg(feature = "tesseract")]
#[tokio::test]
async fn zero_probability_edge_is_not_selected() {
    use deq_runtime::decoder::blackbox_decoder::black_box_decoder_server::BlackBoxDecoder;
    use tonic::Request;

    let decoder = deq_runtime::decoder::Decoder::with_instance::<
        deq_runtime::decoder::tesseract_decoder::TesseractDecoderInstance,
    >(serde_json::json!({}));
    let hid = BlackBoxDecoder::load_hypergraph(
        &decoder,
        Request::new(DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![Hyperedge {
                observable_flips: None,
                vertices: vec![0],
                probability: 0.0,
            }],
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .hid;

    let error = BlackBoxDecoder::decode_loaded(
        &decoder,
        Request::new(LoadedDecodingProblem {
            hid,
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0b1000_0000],
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert_eq!(error.code(), tonic::Code::Internal);
    assert!(error.message().contains("Tesseract search failed"));

    let correction = BlackBoxDecoder::decode_loaded(
        &decoder,
        Request::new(LoadedDecodingProblem {
            hid,
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0b1000_0000],
            }),
            reweights: vec![EdgeReweight {
                edge: 0,
                probability: 0.25,
            }],
            loss: None,
            decoder_seed: None,
        }),
    )
    .await
    .unwrap()
    .into_inner();
    assert_eq!(correction.subgraph, vec![0]);

    let error = BlackBoxDecoder::decode_loaded(
        &decoder,
        Request::new(LoadedDecodingProblem {
            hid,
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0b1000_0000],
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert_eq!(error.code(), tonic::Code::Internal);
    assert!(error.message().contains("Tesseract search failed"));
}

#[cfg(feature = "tesseract")]
#[tokio::test]
async fn merged_zero_probability_edges_can_be_reweighted() {
    use deq_runtime::decoder::blackbox_decoder::black_box_decoder_server::BlackBoxDecoder;
    use tonic::Request;

    let decoder = deq_runtime::decoder::Decoder::with_instance::<
        deq_runtime::decoder::tesseract_decoder::TesseractDecoderInstance,
    >(serde_json::json!({}));
    let hid = BlackBoxDecoder::load_hypergraph(
        &decoder,
        Request::new(DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.0,
                },
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.0,
                },
            ],
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .hid;

    let decode = |reweights| {
        BlackBoxDecoder::decode_loaded(
            &decoder,
            Request::new(LoadedDecodingProblem {
                hid,
                syndrome: Some(BitVector {
                    size: 1,
                    data: vec![0b1000_0000],
                }),
                reweights,
                loss: None,
                decoder_seed: None,
            }),
        )
    };

    let error = decode(vec![]).await.unwrap_err();
    assert_eq!(error.code(), tonic::Code::Internal);
    assert!(error.message().contains("Tesseract search failed"));
    assert_eq!(
        decode(vec![EdgeReweight {
            edge: 0,
            probability: 0.25,
        }])
        .await
        .unwrap()
        .into_inner()
        .subgraph,
        vec![0]
    );
    let error = decode(vec![]).await.unwrap_err();
    assert_eq!(error.code(), tonic::Code::Internal);
    assert!(error.message().contains("Tesseract search failed"));
}

/// A merged result must map to an original edge with nonzero current probability.
/// This remains true after shot-scoped reweighting and restoring base probabilities.
#[cfg(feature = "tesseract")]
#[tokio::test]
async fn merged_edges_use_a_currently_possible_original() {
    use deq_runtime::decoder::blackbox_decoder::black_box_decoder_server::BlackBoxDecoder;
    use tonic::Request;

    let decoder = deq_runtime::decoder::Decoder::with_instance::<
        deq_runtime::decoder::tesseract_decoder::TesseractDecoderInstance,
    >(serde_json::json!({}));
    let hid = BlackBoxDecoder::load_hypergraph(
        &decoder,
        Request::new(DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.0,
                },
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.25,
                },
            ],
        }),
    )
    .await
    .unwrap()
    .into_inner()
    .hid;

    let decode = |reweights| {
        BlackBoxDecoder::decode_loaded(
            &decoder,
            Request::new(LoadedDecodingProblem {
                hid,
                syndrome: Some(BitVector {
                    size: 1,
                    data: vec![0b1000_0000],
                }),
                reweights,
                loss: None,
                decoder_seed: None,
            }),
        )
    };

    assert_eq!(decode(vec![]).await.unwrap().into_inner().subgraph, vec![1]);
    assert_eq!(
        decode(vec![
            EdgeReweight {
                edge: 0,
                probability: 0.25,
            },
            EdgeReweight {
                edge: 1,
                probability: 0.0,
            },
        ])
        .await
        .unwrap()
        .into_inner()
        .subgraph,
        vec![0]
    );
    assert_eq!(decode(vec![]).await.unwrap().into_inner().subgraph, vec![1]);
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_naive_decoder() {
    let config = serde_json::json!({ "file": "@naive_decoder" });
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(config);
    assert_accepts_all_features(&decoder).await;
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_empty_subgraph_policy);
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_named_decoder_without_supported_features() {
    use deq_runtime::decoder::DecoderFeatures;

    let mut decoder_file = tempfile::Builder::new().suffix(".py").tempfile().unwrap();
    decoder_file
        .write_all(
            br#"
class LegacyDecoder:
    def __init__(self, hypergraph, config):
        pass

    def decode(self, syndrome):
        return []

    def reset(self):
        pass
"#,
        )
        .unwrap();

    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(serde_json::json!({
        "file": decoder_file.path(),
        "name": "LegacyDecoder",
    }));

    assert_eq!(decoder.features(), DecoderFeatures::empty());
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_empty_subgraph_policy);
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_decoder_receives_reweights_and_loss_together() {
    let mut decoder_file = tempfile::Builder::new().suffix(".py").tempfile().unwrap();
    decoder_file
        .write_all(
            br#"
class CombinedDecoder:
    @staticmethod
    def supported_features():
        return ["reweights", "loss", "observables"]

    def __init__(self, hypergraph, config):
        assert hypergraph.vertex_num == 1, hypergraph.vertex_num
        assert config == {}, config
        assert [edge.observable_flips for edge in hypergraph.hyperedges] == [[1, 2**64 - 1], [], None]

    def decode(self, syndrome, *, reweights=None, loss=None):
        assert syndrome == [0], syndrome
        if reweights is None:
            assert loss is not None, loss
            assert list(loss.sites) == [], loss.sites
            return []
        assert reweights == [(0, 0.25)], reweights
        assert loss is not None, loss
        assert len(loss.sites) == 1, loss.sites
        assert loss.sites[0].source_edges == [0], loss.sites[0].source_edges
        assert loss.sites[0].probability == 0.2, loss.sites[0].probability
        assert loss.sites[0].heralds == [4, 7], loss.sites[0].heralds
        return [0]

    def reset(self):
        pass
"#,
        )
        .unwrap();

    let config = serde_json::json!({
        "file": decoder_file.path(),
        "name": "CombinedDecoder",
    });
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(config);
    assert_eq!(
        decoder.features(),
        DecoderFeatures::REWEIGHTS | DecoderFeatures::LOSS | DecoderFeatures::OBSERVABLES
    );

    let hid = decoder
        .load_hypergraph(DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![
                Hyperedge {
                    vertices: vec![0],
                    probability: 0.1,
                    observable_flips: Some(deq_runtime::decoder::blackbox_decoder::ObservableFlips {
                        indices: vec![1, u64::MAX],
                    }),
                },
                Hyperedge {
                    observable_flips: Some(deq_runtime::decoder::blackbox_decoder::ObservableFlips::default()),
                    ..Default::default()
                },
                Hyperedge::default(),
            ],
        })
        .await
        .unwrap()
        .hid;
    let parity_factor = decoder
        .decode_loaded(LoadedDecodingProblem {
            hid,
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0b1000_0000],
            }),
            reweights: vec![EdgeReweight {
                edge: 0,
                probability: 0.25,
            }],
            loss: Some(LossInfo {
                sites: vec![LossSite {
                    source_edges: vec![0],
                    probability: 0.2,
                    heralds: vec![4, 7],
                    ..Default::default()
                }],
            }),
            decoder_seed: None,
        })
        .await
        .unwrap();

    assert_eq!(parity_factor.subgraph, vec![0]);

    let parity_factor = decoder
        .decode_loaded(LoadedDecodingProblem {
            hid,
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0b1000_0000],
            }),
            loss: Some(LossInfo { sites: vec![] }),
            ..Default::default()
        })
        .await
        .unwrap();

    assert!(parity_factor.subgraph.is_empty());
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_decoder_receives_decoder_seed() {
    let mut decoder_file = tempfile::Builder::new().suffix(".py").tempfile().unwrap();
    decoder_file
        .write_all(
            br#"
class SeededDecoder:
    @staticmethod
    def supported_features():
        return ["seed"]

    def __init__(self, hypergraph, config):
        pass

    def decode(self, syndrome, *, decoder_seed=None):
        assert syndrome == [0], syndrome
        if decoder_seed is None:
            return []
        if decoder_seed == 0:
            return [0]
        assert decoder_seed == 7, decoder_seed
        return [1]

    def reset(self):
        pass
"#,
        )
        .unwrap();

    let config = serde_json::json!({
        "file": decoder_file.path(),
        "name": "SeededDecoder",
    });
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(config);
    assert_eq!(decoder.features(), DecoderFeatures::SEED);

    let hid = decoder
        .load_hypergraph(DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.1,
                },
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.2,
                },
            ],
        })
        .await
        .unwrap()
        .hid;

    let decode_with_seed = async |decoder_seed| {
        decoder
            .decode_loaded(LoadedDecodingProblem {
                hid,
                syndrome: Some(BitVector {
                    size: 1,
                    data: vec![0b1000_0000],
                }),
                decoder_seed,
                ..Default::default()
            })
            .await
            .unwrap()
            .subgraph
    };

    assert!(decode_with_seed(None).await.is_empty());
    assert_eq!(decode_with_seed(Some(0)).await, vec![0]);
    assert_eq!(decode_with_seed(Some(7)).await, vec![1]);
}

#[cfg(feature = "python")]
#[test]
#[should_panic(expected = "unsupported Python decoder feature")]
fn test_python_decoder_rejects_unknown_supported_feature() {
    let mut decoder_file = tempfile::Builder::new().suffix(".py").tempfile().unwrap();
    decoder_file
        .write_all(
            br#"
class Decoder:
    @staticmethod
    def supported_features():
        return ["unknown"]
"#,
        )
        .unwrap();

    let _ = deq_runtime::decoder::Decoder::with_instance::<deq_runtime::decoder::python_decoder::PythonDecoderInstance>(
        serde_json::json!({ "file": decoder_file.path() }),
    );
}

#[cfg(feature = "python")]
#[test]
#[should_panic(expected = "invalid PythonDecoderConfig")]
fn test_python_decoder_rejects_supported_features_in_config() {
    let _ = deq_runtime::decoder::Decoder::with_instance::<deq_runtime::decoder::python_decoder::PythonDecoderInstance>(
        serde_json::json!({
            "file": "@naive_decoder",
            "supported_features": ["loss"],
        }),
    );
}

/// Skip the test (with an explanatory message) when one of the listed Python
/// modules is not importable in the embedded interpreter. Returns `true` when
/// every module is available.
#[cfg(feature = "python")]
fn python_modules_available(test_name: &str, modules: &[&str]) -> bool {
    use pyo3::Python;
    let missing = Python::attach(|py| {
        modules
            .iter()
            .filter(|name| py.import(**name).is_err())
            .copied()
            .map(String::from)
            .collect::<Vec<_>>()
    });
    if !missing.is_empty() {
        eprintln!(
            "{test_name}: skipping — required Python module(s) not importable in embedded interpreter: {missing:?}. \
             Hint: install the packages where the embedded libpython can find them, or run with \
             `LD_LIBRARY_PATH=<conda-env>/lib` to load a libpython that has them."
        );
        return false;
    }
    true
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_relay_bp_decoder() {
    if !python_modules_available("test_python_relay_bp_decoder", &["numpy", "scipy.sparse", "relay_bp"]) {
        return;
    }
    let config = serde_json::json!({ "file": "@relay_bp_decoder" });
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(config);
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_pass_policy);
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_tesseract_decoder() {
    if !python_modules_available("test_python_tesseract_decoder", &["numpy", "stim", "tesseract_decoder"]) {
        return;
    }
    let config = serde_json::json!({ "file": "@tesseract_decoder" });
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(config);
    assert_accepts_isolated_zero_vertex(&decoder).await;
    let report = run_standard_suite(&decoder).await;
    assert_full_coverage(&report);
    assert_matches_policy(&report, always_pass_policy);
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_mle_loss_decoder_accepts_isolated_zero_vertex() {
    if !python_modules_available(
        "test_python_mle_loss_decoder_accepts_isolated_zero_vertex",
        &["numpy", "scipy.optimize", "scipy.sparse"],
    ) {
        return;
    }
    let config = serde_json::json!({ "file": "@mle_loss_decoder" });
    let decoder = deq_runtime::decoder::DecoderType::BlackBoxPython.create(config);
    assert_accepts_isolated_zero_vertex(&decoder).await;
}

#[cfg(feature = "python")]
#[tokio::test]
async fn test_python_mle_loss_decoder_returns_solver_failures() {
    use deq_runtime::decoder::blackbox_decoder::black_box_decoder_server::BlackBoxDecoder;
    use tonic::{Code, Request};

    if !python_modules_available(
        "test_python_mle_loss_decoder_returns_solver_failures",
        &["numpy", "scipy.optimize", "scipy.sparse"],
    ) {
        return;
    }
    let decoder = deq_runtime::decoder::Decoder::with_instance::<deq_runtime::decoder::python_decoder::PythonDecoderInstance>(
        serde_json::json!({ "file": "@mle_loss_decoder" }),
    );
    let result = BlackBoxDecoder::decode(
        &decoder,
        Request::new(DecodingProblem {
            hypergraph: Some(DecodingHypergraph {
                vertex_num: 1,
                hyperedges: vec![Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.0,
                }],
            }),
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0b1000_0000],
            }),
            loss: None,
            decoder_seed: None,
        }),
    )
    .await
    .unwrap_err();

    assert_eq!(result.code(), Code::Internal);
    assert!(result.message().contains("loss decoder MILP produced no solution"));
}
