//! deq runtime (software)
//!
//! This module provides a distributed decoding system runtime.

#[cfg(feature = "cli")]
pub mod benchmark;
#[cfg(feature = "cli")]
pub mod cli;
pub mod controller;
pub mod coordinator;
pub mod decoder;
pub mod jit;
#[cfg(feature = "live")]
pub mod live;
pub mod misc;
#[cfg(all(feature = "python_binding", feature = "cli"))]
pub mod python;
#[cfg(feature = "cli")]
pub mod server;
pub mod signal_checker;
pub mod simulator;
pub mod visualizer;

#[cfg(test)]
#[path = "../tests/common/test_library.rs"]
mod test_library;

pub use crate::signal_checker::SIGNAL_CHECKER;

#[allow(clippy::large_enum_variant)]
pub mod bin {
    include!("proto/deq.bin.rs");
    include!("proto/deq.bin.fields.rs");

    impl Gadget {
        /// Yields connector predecessors, followed by remote conditional-readout predecessors.
        ///
        /// Preserves duplicate IDs. This does not enumerate all decoding or garbage-collection dependencies.
        pub(crate) fn submission_dependencies(&self) -> impl Iterator<Item = u64> + '_ {
            self.connectors.iter().map(|connector| connector.gid).chain(
                self.modifier
                    .iter()
                    .flat_map(|modifier| &modifier.remote_conditional_correction)
                    .flat_map(|correction| &correction.remote_readouts)
                    .map(|readout| readout.gid),
            )
        }
    }
}
pub mod util {
    include!("proto/deq.util.rs");
    include!("proto/deq.util.fields.rs");
}

#[cfg(feature = "python_binding")]
use pyo3::prelude::*;

#[cfg(feature = "python_binding")]
#[pymodule]
fn deq_runtime(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<decoder::python_decoder::PyDecodingHypergraph>()?;
    m.add_class::<decoder::python_decoder::PyHyperedge>()?;
    m.add_class::<decoder::python_decoder::PyLossSite>()?;
    m.add_class::<decoder::python_decoder::PyLossInfo>()?;
    #[cfg(feature = "cli")]
    {
        m.add_function(wrap_pyfunction!(cli_run, m)?)?;
        python::register(m)?;
        #[cfg(feature = "live")]
        live::python::register(m)?;
    }
    m.add_function(wrap_pyfunction!(jit::py_static_jit_compile, m)?)?;
    m.add_function(wrap_pyfunction!(jit::py_static_jit_compile_compact, m)?)?;
    m.add_function(wrap_pyfunction!(jit::sampler::py_sample_jit, m)?)?;
    m.add_class::<jit::sampler::session::PyAppliedGadget>()?;
    m.add_class::<jit::sampler::session::PyJitSamplerSession>()?;
    m.add_function(wrap_pyfunction!(jit::sampler::survivors::py_sample_survivors, m)?)?;
    #[cfg(feature = "simulator")]
    m.add_function(wrap_pyfunction!(simulator::python_sampler::py_builtin_sampler, m)?)?;
    m.add("HAS_STIM", cfg!(feature = "stim"))?;
    m.add(
        "HAS_PYMATCHING",
        cfg!(all(feature = "pymatching", not(all(windows, target_arch = "aarch64")))),
    )?;
    Ok(())
}

#[cfg(all(feature = "python_binding", feature = "cli"))]
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
fn cli_run(
    py: Python<'_>,
    args: &Bound<'_, pyo3::types::PyTuple>,
    kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<()> {
    let mut parameters: Vec<String> = vec!["deq".to_string()];
    for arg in args.iter() {
        let arg_str: String = arg.extract()?;
        parameters.push(arg_str);
    }
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            let key_str: String = key.extract()?;
            // Convert Python-style underscores to CLI-style dashes
            let key_str = key_str.replace('_', "-");
            let value_str: String = value.extract()?;
            parameters.push(format!("--{key_str}"));
            parameters.push(value_str);
        }
    }
    use crate::cli::Cli;
    use clap::Parser;
    use tokio::runtime::Runtime;

    let cli = Cli::try_parse_from(parameters).map_err(|e| {
        // Print the error/help message but don't exit the process
        let _ = e.print();
        pyo3::exceptions::PyValueError::new_err(e.to_string())
    })?;
    // Release the GIL so the signal checker can acquire it for Ctrl+C handling
    py.detach(move || {
        let rt = Runtime::new().unwrap();
        rt.block_on(async {
            cli.run().await;
        });
    });
    Ok(())
}
