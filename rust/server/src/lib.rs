use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Exact,
    Performance,
    Approx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Loading,
    Idle,
    Prefill,
    Decode,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// Result of a tool call.
    Tool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON text.
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    pub reasoning: Option<String>,
    /// Assistant only.
    pub tool_calls: Vec<ToolCall>,
    /// Tool only: the call this answers.
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GenerateRequest {
    pub messages: Vec<Message>,
    pub mode: Option<Mode>,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: Option<u32>,
    pub seed: Option<u64>,
    /// None: thinking off. Some(1..=100): reasoning effort.
    pub reasoning_effort: Option<u8>,
    /// OpenAI entries, checked: `{"type":"function","function":{"name",…}}`.
    pub tools: Vec<serde_json::Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Reasoning(String),
    Content(String),
    /// The model starts a call of this tool. Its arguments follow.
    ToolCall(String),
    ToolArguments(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    ContextTooLong { tokens: u32, max: u32 },
    NotReady,
    Internal(String),
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Metrics {
    pub state: State,
    pub mode: Mode,
    pub ttft_ms: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub average_tps: Option<f64>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
    pub ram_used: Option<u64>,
    pub ram_total: Option<u64>,
    pub ssd_read_bytes_per_s: Option<f64>,
    pub experts_vram: Option<u32>,
    pub experts_ram: Option<u32>,
    pub experts_loaded_from_ssd: Option<u64>,
    pub cache_hit_rate: Option<f64>,
    pub speculative_accept_rate: Option<f64>,
    pub skipped_weight: Option<f64>,
    pub cpu_percent: Option<f64>,
    pub gpu_percent: Option<f64>,
    pub context_tokens: u32,
    pub context_max: u32,
}

impl Metrics {
    /// Before there is anything to measure.
    pub fn empty(state: State, mode: Mode) -> Self {
        Self {
            state,
            mode,
            ttft_ms: None,
            prefill_tps: None,
            decode_tps: None,
            average_tps: None,
            vram_used: None,
            vram_total: None,
            ram_used: None,
            ram_total: None,
            ssd_read_bytes_per_s: None,
            experts_vram: None,
            experts_ram: None,
            experts_loaded_from_ssd: None,
            cache_hit_rate: None,
            speculative_accept_rate: None,
            skipped_weight: None,
            cpu_percent: None,
            gpu_percent: None,
            context_tokens: 0,
            context_max: 0,
        }
    }
}

/// A model that can be loaded.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub modes: Vec<Mode>,
    pub engine: String,
    pub loaded: bool,
    pub path: std::path::PathBuf,
    /// None: a file is missing.
    pub bytes: Option<u64>,
}
/// Why the model in memory, or its folder, was not changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    /// An answer is being written, or a model loads.
    Busy,
    Unknown,
    /// For the user, in French.
    Invalid(String),
}

pub trait Engine: Send + Sync + 'static {
    fn model_id(&self) -> String;
    /// Cheap; may be called while a generation runs, from another thread.
    fn metrics(&self) -> Metrics;
    /// JSON of a probe of the contract MOTEURS, at any time. None: this engine does not have it.
    /// "timeline" makes the engine measure for a while: ask for it only when someone looks.
    fn probe(&self, _name: &str) -> Option<serde_json::Value> {
        None
    }
    /// Whether requests may carry tools. True while this is not known yet.
    fn tools(&self) -> bool {
        false
    }
    /// Name of the engine in memory. None: the application has only one.
    fn engine(&self) -> Option<String> {
        None
    }
    /// Every model, loaded or not. Empty: only `model_id`, for ever.
    fn models(&self) -> Vec<ModelInfo> {
        Vec::new()
    }
    /// Puts this model in memory in place of the present one. Returns at once: see the state in `metrics`.
    fn load(&self, _id: &str) -> Result<(), Change> {
        Err(Change::Unknown)
    }
    /// Folder of a model, for the next time it is loaded.
    fn set_path(&self, _id: &str, _folder: &std::path::Path) -> Result<(), Change> {
        Err(Change::Unknown)
    }
    /// Blocking. Calls `sink` for each piece of text, in order. Must return soon after `Flow::Stop`.
    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError>;
}

#[derive(Clone)]
pub struct ServerConfig {
    pub addr: SocketAddr,             // default 127.0.0.1:8080
    pub api_key: Option<String>, // when set: "Authorization: Bearer <key>" required, except on /health
    pub allowed_origins: Vec<String>, // default empty: any request with an Origin header is refused
    pub max_body_bytes: usize,   // default 32 MiB
    pub max_connections: usize,  // default 64
    pub max_queue: usize,        // default 8 waiting generations
    pub read_timeout: Duration,  // default 30 s, for headers and body
    pub write_timeout: Duration, // default 30 s
    pub tailnet: Option<Tailnet>, // default none: no second listener
}

mod http;
mod protocol;
mod tailnet;
pub use tailnet::Tailnet;

use std::collections::VecDeque;
use std::io;
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::{self, JoinHandle};

impl std::fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerConfig")
            .field("addr", &self.addr)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("allowed_origins", &self.allowed_origins)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("max_connections", &self.max_connections)
            .field("max_queue", &self.max_queue)
            .field("read_timeout", &self.read_timeout)
            .field("write_timeout", &self.write_timeout)
            .field("tailnet", &self.tailnet)
            .finish()
    }
}
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            addr: SocketAddr::from(([127, 0, 0, 1], 8080)),
            api_key: None,
            allowed_origins: Vec::new(),
            max_body_bytes: 32 << 20,
            max_connections: 64,
            max_queue: 8,
            read_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(30),
            tailnet: None,
        }
    }
}
#[derive(Default)]
struct Queue {
    running: bool,
    waiters: VecDeque<u64>,
}
struct Shared {
    config: ServerConfig,
    engine: Arc<dyn Engine>,
    stopped: AtomicBool,
    next: AtomicU64,
    queue: Mutex<Queue>,
    wake: Condvar,
    tailnet_addr: Mutex<Option<SocketAddr>>,
}
/// Where a connection came in.
#[derive(Clone, Copy)]
struct Door {
    addr: SocketAddr,
    /// Through Tailscale: listed devices only, and only the routes a client of the model needs.
    remote: bool,
}
struct Permit<'a>(&'a Shared);
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap().running = false;
        self.0.wake.notify_all();
    }
}
impl Shared {
    fn lists(&self, peer: SocketAddr) -> bool {
        let tailnet = self.config.tailnet.as_ref();
        tailnet.is_some_and(|t| t.devices.contains(&peer.ip()))
    }
    fn enter(&self, disconnected: impl Fn() -> bool) -> Result<Option<Permit<'_>>, ()> {
        let mut queue = self.queue.lock().unwrap();
        if self.stopped.load(Ordering::Acquire) {
            return Ok(None);
        }
        if !queue.running && queue.waiters.is_empty() {
            queue.running = true;
            return Ok(Some(Permit(self)));
        }
        if queue.waiters.len() >= self.config.max_queue {
            return Err(());
        }
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        queue.waiters.push_back(ticket);
        loop {
            if disconnected() || self.stopped.load(Ordering::Acquire) {
                queue.waiters.retain(|id| *id != ticket);
                self.wake.notify_all();
                return Ok(None);
            }
            if !queue.running && queue.waiters.front() == Some(&ticket) {
                queue.waiters.pop_front();
                queue.running = true;
                return Ok(Some(Permit(self)));
            }
            queue = self
                .wake
                .wait_timeout(queue, Duration::from_millis(20))
                .unwrap()
                .0;
        }
    }
}
pub struct Server {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}
/// Serves connections until the server stops, the listener fails or `open` says no, then closes them all.
fn accept_until(
    state: &Arc<Shared>,
    listener: &TcpListener,
    door: Door,
    max_connections: usize,
    open: &mut dyn FnMut() -> bool,
) {
    let mut workers: Vec<(TcpStream, JoinHandle<()>)> = Vec::new();
    while !state.stopped.load(Ordering::Acquire) && open() {
        let mut index = 0;
        while index < workers.len() {
            if workers[index].1.is_finished() {
                let (_, worker) = workers.swap_remove(index);
                let _ = worker.join();
            } else {
                index += 1;
            }
        }
        if workers.len() >= max_connections {
            thread::park_timeout(Duration::from_millis(10));
            continue;
        }
        match listener.accept() {
            Ok((_, peer)) if door.remote && !state.lists(peer) => {}
            Ok((socket, _)) => {
                if let Ok(control) = socket.try_clone() {
                    let context = Arc::clone(state);
                    if let Ok(worker) =
                        thread::Builder::new().spawn(move || http::serve(socket, &context, door))
                    {
                        workers.push((control, worker));
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::park_timeout(Duration::from_millis(10))
            }
            Err(_) => break,
        }
    }
    if !door.remote {
        state.stopped.store(true, Ordering::Release);
        state.wake.notify_all();
    }
    for (socket, _) in &workers {
        let _ = socket.shutdown(Shutdown::Both);
    }
    for (_, worker) in workers {
        let _ = worker.join();
    }
}
impl Server {
    pub fn start(config: ServerConfig, engine: Arc<dyn Engine>) -> io::Result<Self> {
        if config.tailnet.as_ref().is_some_and(|t| !t.valid()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid Tailscale configuration",
            ));
        }
        Self::launch(config, engine, tailnet::own_address)
    }
    fn launch(
        mut config: ServerConfig,
        engine: Arc<dyn Engine>,
        find: fn(&[IpAddr]) -> Option<IpAddr>,
    ) -> io::Result<Self> {
        if (!config.addr.ip().is_loopback() && config.api_key.is_none())
            || config
                .api_key
                .as_ref()
                .is_some_and(|s| s.is_empty() || !s.bytes().all(|b| (33..127).contains(&b)))
            || config.max_connections == 0
            || config.read_timeout.is_zero()
            || config.write_timeout.is_zero()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid server configuration",
            ));
        }
        let listener = TcpListener::bind(config.addr)?;
        config.addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let shared = Arc::new(Shared {
            config,
            engine,
            stopped: AtomicBool::new(false),
            next: AtomicU64::new(1),
            queue: Mutex::new(Queue::default()),
            wake: Condvar::new(),
            tailnet_addr: Mutex::new(None),
        });
        let state = Arc::clone(&shared);
        let local = thread::Builder::new()
            .name("eng-http-listener".into())
            .spawn(move || {
                let door = Door {
                    addr: state.config.addr,
                    remote: false,
                };
                accept_until(
                    &state,
                    &listener,
                    door,
                    state.config.max_connections,
                    &mut || true,
                );
            })?;
        let mut server = Self {
            shared,
            threads: vec![local],
        };
        if let Some(tailnet) = server.shared.config.tailnet.clone() {
            let state = Arc::clone(&server.shared);
            server.threads.push(
                thread::Builder::new()
                    .name("eng-http-tailnet".into())
                    .spawn(move || tailnet::run(&state, &tailnet, find))?,
            );
        }
        Ok(server)
    }
    /// Address of the second listener. None: not configured, or Tailscale is not up yet.
    pub fn tailnet_addr(&self) -> Option<SocketAddr> {
        *self.shared.tailnet_addr.lock().unwrap()
    }
    pub fn local_addr(&self) -> SocketAddr {
        self.shared.config.addr
    }
    pub fn shutdown(self) {
        drop(self);
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.shared.stopped.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        for worker in &self.threads {
            worker.thread().unpark();
        }
        for worker in self.threads.drain(..) {
            let _ = worker.join();
        }
    }
}
