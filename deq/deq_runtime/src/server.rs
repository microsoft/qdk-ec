#[cfg(feature = "cli")]
use crate::misc::fastrace::FileReporter;
use crate::misc::parser::SerdeJsonParser;
use crate::{controller, coordinator, decoder, simulator};
use clap::Parser;
use clap::builder::{TypedValueParser, ValueParser};
use coordinator::CoordinatorClient;
#[cfg(feature = "cli")]
use fastrace::collector::Config;
use futures_util::FutureExt;
use serde_json::json;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::sync::oneshot;
use tonic::{Request, Response, Status};

include!("proto/deq.server.rs");
include!("proto/deq.server.fields.rs");

#[derive(Parser, Clone, Debug)]
pub struct ServerConfigs {
    /// the socket address to bind the server
    #[clap(long, default_value_t = format!("[::]:50051"))]
    pub addr: String,
    /// the type of the decoder algorithm
    #[clap(short = 'd', long, value_enum, default_value_t = decoder::DecoderType::BlackBoxNaive)]
    pub decoder: decoder::DecoderType,
    #[clap(
        long,
        default_value_t = json!({}),
        value_parser = ValueParser::new(SerdeJsonParser),
        help = decoder::DecoderType::config_help()
    )]
    pub decoder_config: serde_json::Value,
    /// Decoder for forced-gap alternatives; omitted options reuse the hard decoder.
    #[clap(long, value_enum)]
    pub gap_decoder: Option<decoder::DecoderType>,
    /// Gap search configuration; shares the hard decoder's thread pool. Set parallel only in decoder-config.
    /// A config-only override uses the hard decoder's type.
    #[clap(long, value_parser = SerdeJsonParser.try_map(validate_gap_decoder_config))]
    pub gap_decoder_config: Option<serde_json::Value>,
    /// the type of the decoding coordinator
    #[clap(short = 'c', long, value_enum, default_value_t = coordinator::CoordinatorType::Naive)]
    pub coordinator: coordinator::CoordinatorType,
    #[clap(
        long,
        default_value_t = json!({}),
        value_parser = ValueParser::new(SerdeJsonParser),
        help = coordinator::CoordinatorType::config_help()
    )]
    pub coordinator_config: serde_json::Value,
    /// the type of the controller (optional)
    #[clap(long, value_enum, default_value_t = controller::ControllerType::None)]
    pub controller: controller::ControllerType,
    #[clap(
        long,
        default_value_t = json!({}),
        value_parser = ValueParser::new(SerdeJsonParser),
        help = controller::ControllerType::config_help()
    )]
    pub controller_config: serde_json::Value,
    #[clap(long, default_value_t = false)]
    pub controller_use_remote_client: bool,
    /// the type of the simulator (optional)
    #[clap(short = 's', long, value_enum, default_value_t = simulator::SimulatorType::None)]
    pub simulator: simulator::SimulatorType,
    #[clap(
        long,
        default_value_t = json!({}),
        value_parser = ValueParser::new(SerdeJsonParser),
        help = simulator::SimulatorType::config_help()
    )]
    pub simulator_config: serde_json::Value,
    /// Let the simulator reach the controller through its gRPC service instead
    /// of in process; timed boundaries and streamed readouts then are unavailable
    #[clap(long, default_value_t = false)]
    pub simulator_use_remote_client: bool,
    #[clap(long)]
    pub trace: Option<String>,
}

fn validate_gap_decoder_config(config: serde_json::Value) -> Result<serde_json::Value, String> {
    if config.get("parallel").is_some() {
        return Err(
            "gap decoder configuration must not contain 'parallel'; set the shared thread pool size in --decoder-config"
                .into(),
        );
    }
    if config.get("pools").is_some() {
        return Err(
            "gap decoder configuration must not contain 'pools'; configure the shared pools in decoder-config".into(),
        );
    }
    Ok(config)
}

impl ServerConfigs {
    /// Check that the selected services can work together and fill in the
    /// defaults their combination implies: on Linux, block coordinator decoders
    /// with neither `pools` nor `parallel` use `"pools": "auto"`; elsewhere they
    /// keep the default `parallel` Rayon pool.
    ///
    /// # Errors
    /// Returns a description of the first incompatible combination, including
    /// decoder `pools` off Linux.
    pub fn validate(&mut self) -> Result<(), String> {
        if self.gap_decoder == Some(decoder::DecoderType::Deadline) {
            return Err("a gap decoder cannot have a deadline".into());
        }
        // The solvers of a decoder with a deadline are those of the decoder in it.
        let config = if self.decoder == decoder::DecoderType::Deadline {
            if self.coordinator_config["forced_gap"] == true {
                return Err(coordinator::forced_gap_handler::NEEDS_EVERY_CORRECTION.into());
            }
            let Some(config) = self.decoder_config.as_object_mut() else {
                return Err("the configuration of the decoder 'deadline' must be a JSON object".into());
            };
            config.entry("decoder_config").or_insert_with(|| json!({}))
        } else {
            &mut self.decoder_config
        };
        if !cfg!(target_os = "linux") && config.get("pools").is_some() {
            return Err("decoder 'pools' require Linux; use 'parallel' in the decoder configuration instead".into());
        }
        if self.coordinator == coordinator::CoordinatorType::Block {
            if self.controller == controller::ControllerType::Jit {
                return Err(
                    "block coordinator types are immutable, but the JIT controller loads and unloads \
                            generated types and attaches terminal error models"
                        .into(),
                );
            }
            if config.is_null() {
                *config = json!({});
            }
            if cfg!(target_os = "linux")
                && let Some(object) = config.as_object_mut()
                && !object.contains_key("pools")
                && !object.contains_key("parallel")
            {
                object.insert("pools".into(), json!("auto"));
            }
        }
        Ok(())
    }

    /// Start the configured services.
    ///
    /// # Panics
    /// Panics if [`Self::validate`] rejects the configuration or a service cannot start.
    pub async fn run(mut self) {
        if let Err(error) = self.validate() {
            panic!("invalid server configuration: {error}");
        }
        let addr: core::net::SocketAddr = self.addr.parse().unwrap();
        let mut server = tonic::transport::Server::builder();
        let tcp_nodelay = true; // enabled by default
        let tcp_keepalive = None; // disabled by default
        let incoming = tonic::transport::server::TcpIncoming::bind(addr)
            .unwrap()
            .with_nodelay(Some(tcp_nodelay))
            .with_keepalive(tcp_keepalive);
        let addr = incoming.local_addr().unwrap();
        // When the server binds to an unspecified address ([::]  or 0.0.0.0),
        // internal clients must connect via the corresponding loopback address
        // since the unspecified address is not routable (especially on Windows).
        let client_ip = match addr.ip() {
            std::net::IpAddr::V6(ip) if ip.is_unspecified() => std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
            std::net::IpAddr::V4(ip) if ip.is_unspecified() => std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            other => other,
        };
        let client_addr = std::net::SocketAddr::new(client_ip, addr.port());
        let url = format!("http://{client_addr}");
        println!("server running on {:?} (port={})", url, addr.port());
        // Flush to ensure the startup message is visible when stdout is piped
        let _ = std::io::Write::flush(&mut std::io::stdout());

        if let Some(trace_file) = self.trace.as_ref() {
            #[cfg(feature = "cli")]
            crate::misc::fastrace::set_reporter(
                FileReporter::new(trace_file),
                Config::default().report_interval(std::time::Duration::from_millis(10)),
            );
            #[cfg(not(feature = "cli"))]
            eprintln!("warning: --trace requires the 'fastrace' feature; ignoring trace_file={trace_file}");
        }

        let endpoint = tonic::transport::Endpoint::from_shared(url).unwrap();
        // add the server control services
        let router =
            server.add_service(server_server::ServerServer::new(ServerState {}).max_decoding_message_size(usize::MAX));
        // add the decoder service
        let (decoder, gap_decoder) = self.create_decoders();
        let router = decoder.add_service(router);
        // add coordinator service
        let coordinator =
            self.coordinator
                .create_with_gap_decoder(self.coordinator_config.clone(), decoder.clone(), gap_decoder);
        let router = coordinator.add_service(router);
        coordinator.start().await;
        // create the controller
        let controller = self.controller.create(self.controller_config);
        let router = controller.add_service(router);
        let coordinator_client = if self.controller_use_remote_client {
            CoordinatorClient::from_endpoint(endpoint.clone()).await
        } else {
            CoordinatorClient::Local(coordinator.clone())
        };
        controller.start(coordinator_client).await;
        // create a handle to shutdown the server
        let (tx, rx) = oneshot::channel::<()>();
        // lastly, create the simulator and start it. the simulator acts as a client to the services
        let simulator = self.simulator.create(self.simulator_config);
        let controller_client = if self.simulator_use_remote_client {
            controller::ControllerClient::remote(endpoint)
        } else {
            controller::ControllerClient::Local(controller)
        };
        let simulator_task = tokio::spawn(simulator.start(controller_client, tx));

        // serve the gRPC requests
        router.serve_with_incoming_shutdown(incoming, rx.map(drop)).await.unwrap();

        let simulator_result = simulator_task.await;
        #[cfg(feature = "cli")]
        crate::misc::fastrace::flush();
        simulator_result.expect("simulator task failed").expect("simulation failed");
    }

    fn create_decoders(&self) -> (decoder::DynDecoder, Option<decoder::DynDecoder>) {
        let gap_config = validate_gap_decoder_config(self.gap_decoder_config.clone().unwrap_or_else(|| json!({})))
            .expect("invalid gap decoder configuration");
        let hard = self.decoder.create(self.decoder_config.clone());
        let gap = if self.gap_decoder.is_none() && self.gap_decoder_config.is_none() {
            None
        } else {
            Some(
                self.gap_decoder
                    .unwrap_or(self.decoder)
                    .create_with_executor(gap_config, hard.executor().cloned()),
            )
        };
        (hard, gap)
    }

    /// Build an in-process [`LocalServer`] from this config without binding to
    /// a network address. The `controller_use_remote_client` flag is ignored;
    /// in-process callers have no reason to pay gRPC overhead. Use
    /// [`LocalServer::bind_grpc`] to optionally expose a network endpoint on top.
    ///
    /// # Panics
    /// Panics if [`Self::validate`] rejects the configuration or its workers
    /// cannot start.
    pub async fn build_local(mut self) -> Arc<LocalServer> {
        self.controller_use_remote_client = false;
        if let Err(error) = self.validate() {
            panic!("invalid server configuration: {error}");
        }
        let (decoder, gap_decoder) = self.create_decoders();
        let coordinator = self
            .coordinator
            .create_with_gap_decoder(self.coordinator_config, decoder.clone(), gap_decoder);
        coordinator.start().await;
        let controller = self.controller.create(self.controller_config);
        let coordinator_client = CoordinatorClient::Local(coordinator.clone());
        controller.start(coordinator_client).await;
        Arc::new(LocalServer {
            decoder,
            coordinator,
            controller,
            bind_state: Mutex::new(BindState::Unbound),
        })
    }
}

/// State tracking the optional gRPC binding of a [`LocalServer`].
enum BindState {
    /// Not bound to any network address.
    Unbound,
    /// Bound: holds the shutdown signal and the join handle for the serve loop.
    Bound {
        shutdown_tx: oneshot::Sender<()>,
        serve_handle: tokio::task::JoinHandle<Result<(), tonic::transport::Error>>,
        bound_port: u16,
        url: String,
    },
    /// Shutdown has been triggered; the serve handle is still available to await.
    ShuttingDown {
        serve_handle: tokio::task::JoinHandle<Result<(), tonic::transport::Error>>,
    },
    /// Finished serving and joined.
    Finished,
}

/// A locally constructed `deq` runtime that owns the decoder, coordinator and
/// (optional) controller services in process. Local clients call directly into
/// the service traits with no serialization; an optional gRPC server can be
/// bound on top so remote clients can connect concurrently.
pub struct LocalServer {
    decoder: decoder::DynDecoder,
    coordinator: coordinator::DynCoordinator,
    controller: controller::DynController,
    bind_state: Mutex<BindState>,
}

impl LocalServer {
    /// In-process client to the coordinator service. Always available because
    /// every server is configured with one.
    pub fn coordinator_client(&self) -> CoordinatorClient {
        CoordinatorClient::Local(self.coordinator.clone())
    }

    /// Access the underlying decoder.
    pub fn decoder(&self) -> &decoder::DynDecoder {
        &self.decoder
    }

    /// Access the (possibly None) controller.
    pub fn controller(&self) -> &controller::DynController {
        &self.controller
    }

    /// In-process handle to the JIT controller, when one is configured.
    /// Returns `None` for `controller="none"` or `controller="static"`.
    pub fn jit_controller(&self) -> Option<Arc<controller::JitController>> {
        match &self.controller {
            controller::DynController::Jit(c) => Some(c.clone()),
            _ => None,
        }
    }

    /// In-process handle to the static controller, when one is configured.
    pub fn static_controller(&self) -> Option<Arc<controller::StaticController>> {
        match &self.controller {
            controller::DynController::Static(c) => Some(c.clone()),
            _ => None,
        }
    }

    /// Bind a gRPC server on `addr`. Returns the actual URL clients should use
    /// to connect (with the unspecified-address rewrite applied).
    pub async fn bind_grpc(self: &Arc<Self>, addr: core::net::SocketAddr) -> Result<String, BindError> {
        let mut guard = self.bind_state.lock().await;
        if !matches!(*guard, BindState::Unbound) {
            return Err(BindError::AlreadyBound);
        }

        let mut server = tonic::transport::Server::builder();
        let tcp_nodelay = true;
        let tcp_keepalive = None;
        let incoming = tonic::transport::server::TcpIncoming::bind(addr)
            .map_err(|e| BindError::Bind(e.to_string()))?
            .with_nodelay(Some(tcp_nodelay))
            .with_keepalive(tcp_keepalive);
        let bound_addr = incoming.local_addr().map_err(|e| BindError::Bind(e.to_string()))?;
        let client_ip = match bound_addr.ip() {
            std::net::IpAddr::V6(ip) if ip.is_unspecified() => std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
            std::net::IpAddr::V4(ip) if ip.is_unspecified() => std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            other => other,
        };
        let client_addr = std::net::SocketAddr::new(client_ip, bound_addr.port());
        let url = format!("http://{client_addr}");

        let router =
            server.add_service(server_server::ServerServer::new(ServerState {}).max_decoding_message_size(usize::MAX));
        let router = self.decoder.add_service(router);
        let router = self.coordinator.add_service(router);
        let router = self.controller.add_service(router);

        let (tx, rx) = oneshot::channel::<()>();
        let serve_handle = tokio::spawn(async move { router.serve_with_incoming_shutdown(incoming, rx.map(drop)).await });

        *guard = BindState::Bound {
            shutdown_tx: tx,
            serve_handle,
            bound_port: bound_addr.port(),
            url: url.clone(),
        };
        Ok(url)
    }

    /// Returns the bound port if a gRPC server is currently bound.
    pub fn bound_port(&self) -> Option<u16> {
        match self.bind_state.try_lock() {
            Ok(g) => match &*g {
                BindState::Bound { bound_port, .. } => Some(*bound_port),
                _ => None,
            },
            Err(_) => None,
        }
    }

    /// Returns the URL that should be used to connect to the bound server.
    pub async fn bound_url(&self) -> Option<String> {
        match &*self.bind_state.lock().await {
            BindState::Bound { url, .. } => Some(url.clone()),
            _ => None,
        }
    }

    /// Signal the gRPC server to shut down. Returns immediately; await
    /// [`Self::serve_handle`] to wait for the serve loop to finish.
    pub async fn shutdown_grpc(&self) {
        let mut guard = self.bind_state.lock().await;
        let state = std::mem::replace(&mut *guard, BindState::Unbound);
        match state {
            BindState::Bound {
                shutdown_tx,
                serve_handle,
                ..
            } => {
                let _ = shutdown_tx.send(());
                *guard = BindState::ShuttingDown { serve_handle };
            }
            other => *guard = other,
        }
    }

    /// Fully shut the runtime down: propagate cancellation into the
    /// controller and coordinator services so any in-flight RPCs (notably
    /// `decode` calls waiting on an open frontier) return promptly, then
    /// stop the gRPC serve loop (if bound) and await it.
    ///
    /// The coordinator side is unblocked by issuing a `Reset`: every
    /// `coordinator_server::Coordinator` implementation (built-in or
    /// third-party) is already required to cancel pending `decode()` calls as
    /// part of handling `Reset`, so there is no need for a separate
    /// cancellation RPC. The extra state-clearing `Reset` does beyond that is
    /// harmless here since the server is being torn down right after. The
    /// block coordinator only stops its shot, because its `Reset` starts the
    /// next shot's pinned threads.
    ///
    /// After this returns, in-process Python callers awaiting any service
    /// method receive `Status::cancelled` rather than hanging forever, so the
    /// Python event loop can finalize cleanly without leaked pending tasks.
    pub async fn shutdown(&self) -> Result<(), String> {
        self.controller.cancel_pending().await;
        match &self.coordinator {
            coordinator::DynCoordinator::None => {}
            coordinator::DynCoordinator::Block(block) => block.cancel_pending().await,
            coordinator => {
                if let Err(error) = coordinator
                    .inner()
                    .reset(Request::new(coordinator::ResetRequest::default()))
                    .await
                {
                    eprintln!("coordinator reset (during shutdown) failed: {error}");
                }
            }
        }
        self.shutdown_grpc().await;
        self.serve_handle().await
    }

    /// Wait for the serve loop (if one was bound) to finish. Returns Ok(()) if
    /// no server is bound or once the serve task completes.
    pub async fn serve_handle(&self) -> Result<(), String> {
        let mut guard = self.bind_state.lock().await;
        let state = std::mem::replace(&mut *guard, BindState::Finished);
        match state {
            BindState::Unbound | BindState::Finished => {
                *guard = BindState::Finished;
                Ok(())
            }
            BindState::Bound {
                shutdown_tx,
                serve_handle,
                ..
            } => {
                drop(shutdown_tx);
                let res = serve_handle.await.map_err(|e| e.to_string())?;
                res.map_err(|e| e.to_string())
            }
            BindState::ShuttingDown { serve_handle } => {
                let res = serve_handle.await.map_err(|e| e.to_string())?;
                res.map_err(|e| e.to_string())
            }
        }
    }
}

/// Error returned by [`LocalServer::bind_grpc`].
#[derive(Debug)]
pub enum BindError {
    AlreadyBound,
    Bind(String),
}

impl std::fmt::Display for BindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BindError::AlreadyBound => write!(f, "gRPC server is already bound"),
            BindError::Bind(msg) => write!(f, "failed to bind: {msg}"),
        }
    }
}

impl std::error::Error for BindError {}

pub struct ServerState {
    // pub shutdown_tx,
}

#[tonic::async_trait]
impl server_server::Server for ServerState {
    async fn shutdown(&self, _request: Request<()>) -> std::result::Result<Response<()>, Status> {
        unimplemented!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn shutdown_resets_the_custom_coordinator() {
        let mut server = ServerConfigs::parse_from(["server"]).build_local().await;
        let custom = coordinator::MockCoordinator::new();
        Arc::get_mut(&mut server).unwrap().coordinator = coordinator::DynCoordinator::Custom(custom.clone());
        let client = server.coordinator_client();
        client
            .load_library(crate::bin::Library {
                gadget_types: vec![crate::bin::GadgetType::default()],
                ..Default::default()
            })
            .await
            .unwrap();
        client
            .execute(crate::bin::Instruction {
                create: Some(crate::bin::instruction::Create::Gadget(crate::bin::Gadget::default())),
            })
            .await
            .unwrap();
        assert_eq!(custom.state.read().await.gadgets.len(), 1);
        server.shutdown().await.unwrap();
        let state = custom.state.read().await;
        assert!(state.gadgets.is_empty());
        assert_eq!(state.gadget_types.len(), 1);
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn shared_decoder_thread_pool_preserves_separate_configs() {
        for explicit_type in [false, true] {
            let mut arguments = vec![
                "server",
                "--decoder",
                "black-box-relay-bp",
                "--decoder-config",
                "{\"parallel\":2,\"seed\":17}",
                "--gap-decoder-config",
                "{\"seed\":23}",
            ];
            if explicit_type {
                arguments.extend(["--gap-decoder", "black-box-relay-bp"]);
            }
            let config = ServerConfigs::try_parse_from(arguments).unwrap();
            let (hard, gap) = config.create_decoders();
            let decoder::DynDecoder::Native(hard) = hard else {
                panic!("expected a native hard decoder")
            };
            let Some(decoder::DynDecoder::Native(gap)) = gap else {
                panic!("expected a native gap decoder")
            };
            assert!(!Arc::ptr_eq(&hard, &gap));
            assert!(Arc::ptr_eq(hard.executor(), gap.executor()));
            assert_eq!(gap.executor().capacity(), 2);
            for decoder in [&hard, &gap] {
                assert!(decoder.backend().name().contains("RelayBPDecoderInstance"));
            }
            assert_eq!(hard.backend().configuration()["seed"], 17);
            assert_eq!(gap.backend().configuration()["seed"], 23);
        }
    }

    #[tokio::test]
    async fn shared_decoder_thread_pool_supports_different_backends() {
        let backends: &[&str] = &[
            #[cfg(feature = "mwpm")]
            "mwpm",
            #[cfg(feature = "mwpf")]
            "mwpf",
            #[cfg(feature = "mwpm")]
            "uf",
            #[cfg(feature = "mwpf")]
            "huf",
            #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
            "pymatching",
            #[cfg(feature = "relay-bp")]
            "relay-bp",
            #[cfg(feature = "relay-bp")]
            "relay-bp-f32",
            #[cfg(feature = "tesseract")]
            "tesseract",
        ];
        for &hard_type in backends {
            for &gap_type in backends {
                let config = ServerConfigs::try_parse_from([
                    "server",
                    "--decoder",
                    hard_type,
                    "--decoder-config",
                    "{\"parallel\":1}",
                    "--gap-decoder",
                    gap_type,
                ])
                .unwrap();
                let (hard, gap) = config.create_decoders();
                let gap = gap.unwrap();
                assert!(Arc::ptr_eq(hard.thread_pool().unwrap(), gap.thread_pool().unwrap()));
                assert_eq!(gap.thread_pool().unwrap().current_num_threads(), 1);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_pool_hard_and_gap_decoders_share_one_executor() {
        let cpu = unsafe { libc::sched_getcpu() };
        assert!(cpu >= 0);
        let pools = serde_json::json!({"pools": [{"cpus": cpu.to_string()}]}).to_string();
        let config = ServerConfigs::try_parse_from([
            "server",
            "--decoder",
            "relay-bp",
            "--decoder-config",
            &pools,
            "--gap-decoder",
            "relay-bp-f32",
        ])
        .unwrap();
        let (hard, gap) = config.create_decoders();
        let gap = gap.unwrap();
        let (Some(hard_executor), Some(gap_executor)) = (hard.executor(), gap.executor()) else {
            panic!("expected native decoders");
        };
        assert!(matches!(hard_executor.as_ref(), decoder::DecoderExecutor::PinnedPools(_)));
        assert!(Arc::ptr_eq(hard_executor, gap_executor));
        assert_eq!(hard.execution_capacity(), Some(1));
        assert_eq!(gap.execution_capacity(), Some(1));
        assert!(validate_gap_decoder_config(serde_json::json!({"pools": []})).is_err());
    }

    #[test]
    fn decoder_cli_accepts_short_and_legacy_names() {
        let names = [
            ("naive", "black-box-naive", decoder::DecoderType::BlackBoxNaive),
            #[cfg(feature = "mwpm")]
            ("mwpm", "black-box-mwpm", decoder::DecoderType::BlackBoxMwpm),
            #[cfg(feature = "mwpf")]
            ("mwpf", "black-box-mwpf", decoder::DecoderType::BlackBoxMwpf),
            #[cfg(feature = "mwpm")]
            ("uf", "black-box-uf", decoder::DecoderType::BlackBoxUf),
            #[cfg(feature = "mwpf")]
            ("huf", "black-box-huf", decoder::DecoderType::BlackBoxHuf),
            #[cfg(all(feature = "pymatching", not(all(windows, target_arch = "aarch64"))))]
            ("pymatching", "black-box-pymatching", decoder::DecoderType::BlackBoxPyMatching),
            #[cfg(feature = "relay-bp")]
            ("relay-bp", "black-box-relay-bp", decoder::DecoderType::BlackBoxRelayBP),
            #[cfg(feature = "relay-bp")]
            (
                "relay-bp-f32",
                "black-box-relay-bp-f32",
                decoder::DecoderType::BlackBoxRelayBpF32,
            ),
            #[cfg(feature = "python")]
            ("python", "black-box-python", decoder::DecoderType::BlackBoxPython),
            #[cfg(feature = "tesseract")]
            ("tesseract", "black-box-tesseract", decoder::DecoderType::BlackBoxTesseract),
            #[cfg(feature = "dylib")]
            ("dyn-lib", "black-box-dyn-lib", decoder::DecoderType::BlackBoxDynLib),
        ];
        for (short, legacy, expected) in names {
            for name in [short, legacy] {
                let config = ServerConfigs::try_parse_from(["server", "--decoder", name]).unwrap();
                assert_eq!(config.decoder, expected);
            }
        }
    }

    #[cfg(feature = "relay-bp")]
    #[tokio::test]
    async fn shared_decoder_thread_pool_keeps_caches_and_resets_separate() {
        use crate::decoder::blackbox_decoder::{DecodingHypergraph, Hyperedge, LoadedDecodingProblem, ResetRequest};
        use crate::util::BitVector;

        let config = ServerConfigs::try_parse_from([
            "server",
            "--decoder",
            "black-box-relay-bp",
            "--decoder-config",
            "{\"parallel\":1}",
            "--gap-decoder",
            "black-box-relay-bp-f32",
        ])
        .unwrap();
        let (hard, gap) = config.create_decoders();
        let gap = gap.unwrap();
        let hard_graph = DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![Hyperedge {
                observable_flips: None,
                vertices: vec![0],
                probability: 0.1,
            }],
        };
        let gap_graph = DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![],
                    probability: 0.0,
                },
                Hyperedge {
                    observable_flips: None,
                    vertices: vec![0],
                    probability: 0.2,
                },
            ],
        };
        let problem = |hid| LoadedDecodingProblem {
            hid,
            syndrome: Some(BitVector {
                size: 1,
                data: vec![0x80],
            }),
            ..Default::default()
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let (hard_load, gap_load) =
                tokio::join!(hard.load_hypergraph(hard_graph.clone()), gap.load_hypergraph(gap_graph));
            let hard_hid = hard_load.unwrap().hid;
            let gap_hid = gap_load.unwrap().hid;
            assert_eq!(hard_hid, gap_hid);
            let (hard_result, gap_result) =
                tokio::join!(hard.decode_loaded(problem(hard_hid)), gap.decode_loaded(problem(gap_hid)));
            assert_eq!(hard_result.unwrap().subgraph, vec![0]);
            assert_eq!(gap_result.unwrap().subgraph, vec![1]);

            let reset = ResetRequest {
                reset_hypergraphs: true,
                ..Default::default()
            };
            hard.reset(reset.clone()).await.unwrap();
            assert_eq!(
                hard.decode_loaded(problem(hard_hid)).await.unwrap_err().code(),
                tonic::Code::NotFound
            );
            assert_eq!(gap.decode_loaded(problem(gap_hid)).await.unwrap().subgraph, vec![1]);
            let reloaded = hard.load_hypergraph(hard_graph).await.unwrap().hid;
            gap.reset(reset).await.unwrap();
            assert_eq!(hard.decode_loaded(problem(reloaded)).await.unwrap().subgraph, vec![0]);
        })
        .await
        .expect("shared-pool decoding and reset must not deadlock");
    }

    #[test]
    fn gap_decoder_config_rejects_pool_size() {
        for parallel in [json!(0), json!(1), json!(2), json!(null), json!("auto")] {
            let gap_config = json!({"parallel": parallel}).to_string();
            for explicit_type in [false, true] {
                let mut arguments = vec![
                    "server",
                    "--decoder",
                    "naive",
                    "--decoder-config",
                    "{\"parallel\":2}",
                    "--gap-decoder-config",
                    &gap_config,
                ];
                if explicit_type {
                    arguments.extend(["--gap-decoder", "naive"]);
                }
                let error = ServerConfigs::try_parse_from(arguments).unwrap_err();
                assert!(error.to_string().contains("parallel"));
                assert!(error.to_string().contains("--decoder-config"));
            }
        }
    }

    #[test]
    fn omitted_gap_options_reuse_the_hard_decoder() {
        let config = ServerConfigs::try_parse_from(["server", "--decoder", "mock"]).unwrap();
        let (hard, gap) = config.create_decoders();
        assert!(backend_name(&hard).contains("MockDecoderInstance"));
        assert!(gap.is_none());
    }

    fn backend_name(decoder: &decoder::DynDecoder) -> &'static str {
        let decoder::DynDecoder::Native(decoder) = decoder else {
            panic!("expected a native decoder")
        };
        decoder.backend().name()
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn explicit_gap_decoder_does_not_inherit_unrelated_config() {
        let config = ServerConfigs::try_parse_from([
            "server",
            "--decoder",
            "black-box-relay-bp",
            "--decoder-config",
            "{\"parallel\":1}",
            "--gap-decoder",
            "mock",
        ])
        .unwrap();
        let (hard, gap) = config.create_decoders();
        assert!(backend_name(&hard).contains("RelayBPDecoderInstance"));
        assert!(backend_name(&gap.unwrap()).contains("MockDecoderInstance"));
    }

    #[test]
    fn gap_config_only_selects_the_primary_decoder_type() {
        let config = ServerConfigs::try_parse_from(["server", "--decoder", "mock", "--gap-decoder-config", "{}"]).unwrap();
        let (hard, gap) = config.create_decoders();
        let gap = gap.unwrap();
        assert!(backend_name(&hard).contains("MockDecoderInstance"));
        assert!(backend_name(&gap).contains("MockDecoderInstance"));
        let (decoder::DynDecoder::Native(hard), decoder::DynDecoder::Native(gap)) = (hard, gap) else {
            panic!("expected native decoders")
        };
        assert!(!Arc::ptr_eq(&hard, &gap));
    }

    #[test]
    fn block_coordinators_accept_any_client_but_the_jit_controller() {
        let parse = |extra: &[&str]| {
            let mut arguments = vec!["server", "--coordinator", "block"];
            arguments.extend_from_slice(extra);
            ServerConfigs::try_parse_from(arguments).unwrap()
        };
        assert!(parse(&["--controller", "static"]).validate().is_ok());
        assert!(parse(&[]).validate().is_ok());
        assert!(parse(&["--controller", "jit"]).validate().is_err());
        assert!(
            parse(&["--controller", "static", "--controller-use-remote-client"])
                .validate()
                .is_ok()
        );
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn block_coordinator_decoder_defaults_depend_on_the_platform() {
        let validated = |arguments: &[&str]| {
            let mut config = ServerConfigs::try_parse_from(arguments).unwrap();
            config.validate().unwrap();
            config.decoder_config
        };
        let block = ["server", "--coordinator", "block", "--controller", "static"];
        let with = |extra: &[&'static str]| [block.as_slice(), extra].concat();
        let default_config = if cfg!(target_os = "linux") {
            json!({"pools": "auto"})
        } else {
            json!({})
        };
        assert_eq!(validated(&with(&["--decoder", "black-box-relay-bp"])), default_config);
        assert_eq!(
            validated(&with(&[
                "--decoder",
                "black-box-relay-bp",
                "--decoder-config",
                "{\"parallel\":2}"
            ])),
            json!({"parallel": 2})
        );
        assert_eq!(validated(&with(&["--decoder", "mock"])), default_config);
        assert_eq!(
            validated(&with(&[
                "--decoder",
                "deadline",
                "--decoder-config",
                "{\"decoder\":\"mock\"}"
            ])),
            json!({"decoder": "mock", "decoder_config": default_config})
        );
        assert_eq!(validated(&["server", "--decoder", "black-box-relay-bp"]), json!({}));
    }

    #[test]
    fn default_block_configuration_constructs_its_decoders() {
        let mut config = ServerConfigs::try_parse_from(["server", "--coordinator", "block", "--decoder", "mock"]).unwrap();
        config.validate().unwrap();
        let (hard, gap) = config.create_decoders();
        assert!(gap.is_none());
        let executor = hard.executor().unwrap();
        if cfg!(target_os = "linux") {
            assert!(matches!(executor.as_ref(), decoder::DecoderExecutor::PinnedPools(_)));
        } else {
            assert!(matches!(executor.as_ref(), decoder::DecoderExecutor::Rayon(_)));
        }
    }

    #[test]
    fn a_gap_decoder_cannot_have_a_deadline() {
        let validated = |gap| {
            ServerConfigs::try_parse_from(["server", "--decoder", "mock", "--gap-decoder", gap])
                .unwrap()
                .validate()
        };
        assert!(validated("mock").is_ok());
        assert!(validated("deadline").unwrap_err().contains("deadline"));
    }

    #[test]
    fn a_decoder_with_a_deadline_needs_an_object_and_no_forced_gap() {
        let validated = |coordinator, decoder| {
            let options = ["--coordinator-config", coordinator, "--decoder-config", decoder];
            ServerConfigs::try_parse_from(["server", "--decoder", "deadline"].into_iter().chain(options))
                .unwrap()
                .validate()
        };
        let mock = r#"{"decoder": "mock", "deadline_us": 5}"#;
        for coordinator in ["{}", r#"{"forced_gap": false}"#] {
            assert!(validated(coordinator, mock).is_ok());
        }
        assert!(validated(r#"{"forced_gap": true}"#, mock).unwrap_err().contains("confidence"));
        for decoder in ["[]", "3"] {
            assert!(validated("{}", decoder).unwrap_err().contains("JSON object"));
        }
    }

    #[test]
    fn decoder_pools_require_linux() {
        let pools = "{\"pools\":\"auto\"}";
        let nested = format!("{{\"decoder\":\"mock\",\"decoder_config\":{pools}}}");
        for (coordinator, decoder, config) in [
            ("block", "mock", pools),
            ("naive", "mock", pools),
            ("naive", "deadline", &nested),
        ] {
            let mut config = ServerConfigs::try_parse_from([
                "server",
                "--coordinator",
                coordinator,
                "--decoder",
                decoder,
                "--decoder-config",
                config,
            ])
            .unwrap();
            let result = config.validate();
            if cfg!(target_os = "linux") {
                assert!(result.is_ok());
            } else {
                assert!(result.unwrap_err().contains("'parallel'"));
            }
        }
    }
}
