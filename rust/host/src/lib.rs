mod abi;
mod hub;
use eng_server::{
    Engine, EngineError, Event, Finish, FinishReason, Flow, GenerateRequest, Metrics, Mode, Role,
    State,
};
use eng_tools::nemochonk::{self, CallReader, Effort, Piece, Speaker};
pub use hub::{Hub, HubConfig, HubEngine};
use std::ffi::c_void;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostConfig {
    pub version: u32,
    pub model: PathBuf,
    pub engram: Option<PathBuf>,
    pub draft: Option<PathBuf>,
    pub search_dirs: Vec<PathBuf>,
    pub listen: std::net::SocketAddr,
    /// Second listener, through Tailscale only. Absent: this computer only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tailscale: Option<eng_server::Tailnet>,
    pub allowed_origins: Vec<String>,
    pub default_mode: Mode,
    pub vram_limit_mib: Option<u64>,
    pub ram_limit_mib: Option<u64>,
    pub context_max: Option<u32>,
    pub cpu_threads: Option<u32>,
    pub max_skipped_weight: f32,
    pub speculation: bool,
}
#[derive(Debug)]
pub enum HostError {
    Config(String),
    Core { code: i32, message: String },
    Io(std::io::Error),
}
impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(s) => f.write_str(s),
            Self::Core { code, message } => write!(f, "Cœur ({code}) : {message}"),
            Self::Io(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for HostError {}
impl From<std::io::Error> for HostError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl HostConfig {
    pub fn load(path: &Path) -> Result<Self, HostError> {
        let path = path.canonicalize()?;
        let mut config: Self = serde_json::from_slice(&std::fs::read(&path)?)
            .map_err(|e| HostError::Config(e.to_string()))?;
        let parent = path
            .parent()
            .ok_or_else(|| HostError::Config("Dossier de configuration introuvable".into()))?;
        for entry in std::iter::once(&mut config.model)
            .chain(config.engram.iter_mut())
            .chain(config.draft.iter_mut())
            .chain(&mut config.search_dirs)
        {
            if entry.is_relative() && !entry.as_os_str().is_empty() {
                *entry = parent.join(&*entry);
            }
        }
        config.validate()?;
        Ok(config)
    }
    pub fn validate(&self) -> Result<(), HostError> {
        if self.version != 1
            || self.model.as_os_str().is_empty()
            || !(0. ..=1.).contains(&self.max_skipped_weight)
            || self.context_max == Some(0)
            || self.cpu_threads == Some(0)
            || self.tailscale.as_ref().is_some_and(|t| !t.valid())
            || [self.vram_limit_mib, self.ram_limit_mib]
                .into_iter()
                .flatten()
                .any(|n| n == 0 || n > u64::MAX >> 20)
        {
            return Err(HostError::Config(
                "Configuration invalide ou version non prise en charge".into(),
            ));
        }
        for file in std::iter::once(&self.model)
            .chain(self.engram.iter())
            .chain(self.draft.iter())
        {
            if !file.is_file() || file.to_str().is_none_or(|s| s.contains('\0')) {
                return Err(HostError::Config(format!(
                    "Fichier de modèle invalide : {}",
                    file.display()
                )));
            }
        }
        for dir in &self.search_dirs {
            if !dir.is_dir() || dir.to_str().is_none_or(|s| s.contains('\0')) {
                return Err(HostError::Config(format!(
                    "Dossier de recherche invalide : {}",
                    dir.display()
                )));
            }
        }
        Ok(())
    }
}
type Create = unsafe extern "C" fn(
    *const abi::Options,
    abi::Progress,
    *mut c_void,
    *mut *mut c_void,
    *mut u8,
    usize,
) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Generate = unsafe extern "C" fn(
    *mut c_void,
    *const abi::Request,
    abi::Text,
    *mut c_void,
    *mut abi::Finish,
    *mut u8,
    usize,
) -> i32;
type GenerateSegments = unsafe extern "C" fn(
    *mut c_void,
    *const abi::Request,
    *const abi::Segment,
    usize,
    abi::Text,
    *mut c_void,
    *mut abi::Finish,
    *mut u8,
    usize,
) -> i32;
type Probe = unsafe extern "C" fn(*mut c_void, *const u8, *mut u8, usize) -> usize;
type GetMetrics = unsafe extern "C" fn(*mut c_void, *mut abi::Metrics) -> i32;
type ModelId = unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> usize;
pub struct CoreLibrary {
    create: Create,
    destroy: Destroy,
    generate: Generate,
    cancel: Destroy,
    metrics: GetMetrics,
    model_id: ModelId,
    /// Optional exports, see include/eng_segments.h.
    generate_segments: Option<GenerateSegments>,
    probe: Option<Probe>,
}
impl CoreLibrary {
    #[cfg(windows)]
    pub fn load(path: &Path) -> Result<Arc<Self>, HostError> {
        use std::os::windows::ffi::OsStrExt;
        use windows::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
            LoadLibraryExW,
        };
        use windows::core::{PCSTR, PCWSTR};
        if !path.is_absolute() {
            return Err(HostError::Config("Chemin DLL absolu requis".into()));
        }
        let wide: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
        if wide[..wide.len() - 1].contains(&0) {
            return Err(HostError::Config("Chemin DLL invalide".into()));
        }
        // SAFETY: the UTF-16 path is terminated and the restricted search flags apply to dependencies.
        let module = unsafe {
            LoadLibraryExW(
                PCWSTR(wide.as_ptr()),
                None,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        }
        .map_err(|e| HostError::Core {
            code: 4,
            message: e.to_string(),
        })?;
        type Symbol = unsafe extern "system" fn() -> isize;
        let resolve = |name: &'static [u8]| {
            // SAFETY: every name passed below is a terminated ASCII symbol and the module stays loaded.
            unsafe { GetProcAddress(module, PCSTR(name.as_ptr())) }.ok_or_else(|| HostError::Core {
                code: 8,
                message: format!(
                    "Symbole DLL absent : {}",
                    String::from_utf8_lossy(&name[..name.len() - 1])
                ),
            })
        };
        // SAFETY: the version symbol has the fixed no-argument signature in eng_core.h.
        let version: unsafe extern "C" fn() -> u32 = unsafe {
            std::mem::transmute::<Symbol, unsafe extern "C" fn() -> u32>(resolve(
                b"eng_abi_version\0",
            )?)
        };
        // SAFETY: this call has no parameters and requires no engine state.
        let version = unsafe { version() };
        if version != 1 {
            return Err(HostError::Core {
                code: 8,
                message: format!("Version ABI incompatible : {version}"),
            });
        }
        // SAFETY: each function pointer is bound to the corresponding declared ABI v1 signature.
        unsafe {
            Ok(Arc::new(Self {
                create: std::mem::transmute::<Symbol, Create>(resolve(b"eng_create\0")?),
                destroy: std::mem::transmute::<Symbol, Destroy>(resolve(b"eng_destroy\0")?),
                generate: std::mem::transmute::<Symbol, Generate>(resolve(b"eng_generate\0")?),
                cancel: std::mem::transmute::<Symbol, Destroy>(resolve(b"eng_cancel\0")?),
                metrics: std::mem::transmute::<Symbol, GetMetrics>(resolve(b"eng_get_metrics\0")?),
                model_id: std::mem::transmute::<Symbol, ModelId>(resolve(b"eng_model_id\0")?),
                generate_segments: resolve(b"eng_generate_segments\0")
                    .ok()
                    .map(|f| std::mem::transmute::<Symbol, GenerateSegments>(f)),
                probe: resolve(b"eng_probe\0")
                    .ok()
                    .map(|f| std::mem::transmute::<Symbol, Probe>(f)),
            }))
        }
    }
    #[cfg(not(windows))]
    pub fn load(_: &Path) -> Result<Arc<Self>, HostError> {
        Err(HostError::Config(
            "Le chargement de eng_core.dll nécessite Windows".into(),
        ))
    }
}
impl CoreLibrary {
    /// Name and modes of the engine, before anything is loaded.
    pub fn about(&self) -> Option<serde_json::Value> {
        // SAFETY: "about" uses no engine.
        unsafe { self.ask(std::ptr::null_mut(), "about") }
    }
    /// # Safety
    /// `engine` is live throughout the call, or null while eng_create runs.
    unsafe fn ask(&self, engine: *mut c_void, name: &str) -> Option<serde_json::Value> {
        let probe = self.probe?;
        let name = std::ffi::CString::new(name).ok()?;
        let mut buffer = vec![0_u8; 16 << 10];
        // The answer may grow between two calls: try again with room to spare, not for ever.
        for _ in 0..4 {
            // SAFETY: the name is terminated and the buffer holds the given size.
            let length = unsafe {
                probe(
                    engine,
                    name.as_ptr().cast(),
                    buffer.as_mut_ptr(),
                    buffer.len(),
                )
            };
            if length == 0 || length > 16 << 20 {
                return None;
            }
            if length < buffer.len() {
                return serde_json::from_slice(&buffer[..length]).ok();
            }
            buffer.resize(length * 2, 0);
        }
        None
    }
}
struct Loaded {
    ptr: usize,
    name: String,
    /// The host writes the prompt itself and reads the tool calls.
    segments: Option<GenerateSegments>,
}
struct Loading {
    finished: bool,
    error: Option<(i32, String)>,
    progress: Option<(u64, u64)>,
}
pub struct CoreEngine {
    dll: Arc<CoreLibrary>,
    config: HostConfig,
    state: RwLock<Option<Loaded>>,
    loading: Mutex<Loading>,
    ready: Condvar,
    stopping: AtomicBool,
    generating: AtomicBool,
}
fn mode(mode: Mode) -> i32 {
    match mode {
        Mode::Exact => 1,
        Mode::Performance => 2,
        Mode::Approx => 3,
    }
}
fn message(bytes: &[u8]) -> String {
    let len = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}
unsafe extern "C" fn progress(user: *mut c_void, done: u64, total: u64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: eng_create receives a pointer to a live CoreEngine for this synchronous ABI call.
        let engine = unsafe { &*user.cast::<CoreEngine>() };
        engine.loading.lock().unwrap().progress = (total > 0).then_some((done.min(total), total));
        i32::from(engine.stopping.load(Ordering::Acquire))
    }))
    .unwrap_or(1)
}
impl CoreEngine {
    pub fn start(library: Arc<CoreLibrary>, config: HostConfig) -> Arc<Self> {
        let engine = Arc::new(Self {
            dll: library,
            config,
            state: RwLock::new(None),
            ready: Condvar::new(),
            loading: Mutex::new(Loading {
                finished: false,
                error: None,
                progress: None,
            }),
            stopping: AtomicBool::new(false),
            generating: AtomicBool::new(false),
        });
        let worker = Arc::clone(&engine);
        if let Err(e) = std::thread::Builder::new()
            .name("eng-core-load".into())
            .spawn(move || {
                let result = worker.open();
                let mut loading = worker.loading.lock().unwrap();
                loading.error = result.err();
                loading.finished = true;
                worker.ready.notify_all();
            })
        {
            let mut loading = engine.loading.lock().unwrap();
            loading.error = Some((8, e.to_string()));
            loading.finished = true;
            engine.ready.notify_all();
        }
        engine
    }
    fn segments(&self, engine: *mut c_void) -> Option<GenerateSegments> {
        let generate = self.dll.generate_segments?;
        // SAFETY: the caller has just created this engine and has not published it yet.
        let answer = unsafe { self.dll.ask(engine, "tools") }?;
        (answer["format"] == "nemochonk").then_some(generate)
    }
    fn open(&self) -> Result<(), (i32, String)> {
        self.config.validate().map_err(|e| (1, e.to_string()))?;
        let c = &self.config;
        let p = |path: Option<&Path>| {
            path.map(|s| s.to_string_lossy())
                .unwrap_or_default()
                .into_owned()
        };
        let model = p(Some(&c.model));
        let engram = p(c.engram.as_deref());
        let draft = p(c.draft.as_deref());
        let dirs: Vec<_> = c.search_dirs.iter().map(|dir| p(Some(dir))).collect();
        let search: Vec<_> = dirs
            .iter()
            .map(|dir| abi::EngStr::from(dir.as_str()))
            .collect();
        let options = abi::Options {
            struct_size: size_of::<abi::Options>() as u32,
            default_mode: mode(c.default_mode),
            model: model.as_str().into(),
            engram: engram.as_str().into(),
            draft: draft.as_str().into(),
            search_dirs: search.as_ptr(),
            search_dir_count: search.len(),
            vram_limit_bytes: c.vram_limit_mib.unwrap_or(0) << 20,
            ram_limit_bytes: c.ram_limit_mib.unwrap_or(0) << 20,
            context_max: c.context_max.unwrap_or(0),
            cpu_threads: c.cpu_threads.unwrap_or(0),
            max_skipped_weight: c.max_skipped_weight,
            speculation: u32::from(c.speculation),
        };
        let mut ptr = std::ptr::null_mut();
        let mut error = [0; 1024];
        // SAFETY: all options and their borrowed strings live until eng_create returns.
        let status = unsafe {
            (self.dll.create)(
                &options,
                progress,
                std::ptr::from_ref(self).cast_mut().cast(),
                &mut ptr,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 || ptr.is_null() {
            return Err((if status == 0 { 8 } else { status }, message(&error)));
        }
        if self.stopping.load(Ordering::Acquire) {
            // SAFETY: the handle was just created and was never published.
            unsafe { (self.dll.destroy)(ptr) };
            return Err((7, "Chargement annulé".into()));
        }
        let mut name = vec![0; 4096];
        // SAFETY: the live engine and bounded writable buffer remain valid throughout the call.
        unsafe { (self.dll.model_id)(ptr, name.as_mut_ptr(), name.len()) };
        *self.state.write().unwrap() = Some(Loaded {
            ptr: ptr as usize,
            name: message(&name),
            segments: self.segments(ptr),
        });
        Ok(())
    }
    pub fn progress(&self) -> Option<(u64, u64)> {
        self.loading.lock().unwrap().progress
    }
    pub fn wait_ready(&self) -> Result<(), HostError> {
        let loading = self
            .ready
            .wait_while(self.loading.lock().unwrap(), |s| !s.finished)
            .unwrap();
        loading.error.as_ref().map_or(Ok(()), |(code, message)| {
            Err(HostError::Core {
                code: *code,
                message: message.clone(),
            })
        })
    }
    pub fn stop(&self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(inner) = &*self.state.read().unwrap() {
            // SAFETY: the read lock keeps the engine alive and the ABI allows concurrent cancellation.
            unsafe { (self.dll.cancel)(inner.ptr as *mut c_void) };
        }
        let _ = self.wait_ready();
        if let Some(inner) = self.state.write().unwrap().take() {
            // SAFETY: exclusive access excludes all ongoing engine calls.
            unsafe { (self.dll.destroy)(inner.ptr as *mut c_void) };
        }
    }
}
impl Drop for CoreEngine {
    fn drop(&mut self) {
        self.stop();
    }
}
struct Sink<'a> {
    callback: &'a mut dyn FnMut(Event) -> Flow,
    stopping: &'a AtomicBool,
    /// Set when the request carries tools.
    calls: Option<CallReader>,
}
fn event(piece: Piece) -> Event {
    match piece {
        Piece::Text(text) => Event::Content(text),
        Piece::Call(name) => Event::ToolCall(name),
        Piece::Arguments(text) => Event::ToolArguments(text),
    }
}
unsafe extern "C" fn text(user: *mut c_void, kind: i32, bytes: *const u8, length: usize) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the callback pointer refers to the stack context of the blocking eng_generate call.
        let sink = unsafe { &mut *user.cast::<Sink<'_>>() };
        if sink.stopping.load(Ordering::Acquire) || length > 16 * 1024 * 1024 {
            return 1;
        }
        if length == 0 {
            return 0;
        }
        if bytes.is_null() {
            return 1;
        }
        // SAFETY: the C ABI guarantees readable text storage for the callback duration.
        let slice = unsafe { std::slice::from_raw_parts(bytes, length) };
        let text = String::from_utf8_lossy(slice).into_owned();
        let event = match (kind, &mut sink.calls) {
            (0, _) => Event::Reasoning(text),
            (1, None) => Event::Content(text),
            (1 | 2, Some(calls)) => match calls.push(&text, kind == 2) {
                Some(piece) => event(piece),
                None => return 0,
            },
            (2, None) => return 0,
            _ => return 1,
        };
        i32::from((sink.callback)(event) == Flow::Stop)
    }))
    .unwrap_or(1)
}
impl Engine for CoreEngine {
    fn model_id(&self) -> String {
        self.state.read().unwrap().as_ref().map_or_else(
            || {
                self.config
                    .model
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "local".into())
            },
            |s| s.name.clone(),
        )
    }
    fn probe(&self, name: &str) -> Option<serde_json::Value> {
        let state = self.state.read().unwrap();
        if let Some(engine) = state.as_ref() {
            // SAFETY: the read lock keeps the engine alive and the ABI allows probes at any time.
            return unsafe { self.dll.ask(engine.ptr as *mut c_void, name) };
        }
        if name != "loading" {
            return None;
        }
        let (done, total) = {
            let loading = self.loading.lock().unwrap();
            if loading.finished {
                return None;
            }
            loading.progress.unwrap_or((0, 0))
        };
        // SAFETY: null stands for the engine that eng_create is making.
        unsafe { self.dll.ask(std::ptr::null_mut(), name) }.or_else(|| {
            Some(serde_json::json!({"items":[{"id":"total","done":done,"total":total}]}))
        })
    }
    fn tools(&self) -> bool {
        let state = self.state.read().unwrap();
        state.as_ref().is_none_or(|s| s.segments.is_some())
    }
    fn metrics(&self) -> Metrics {
        // SAFETY: Metrics contains only integers and floats, for which zero is a valid bit pattern.
        let mut raw = unsafe { std::mem::zeroed::<abi::Metrics>() };
        raw.struct_size = size_of::<abi::Metrics>() as u32;
        let state = self.state.read().unwrap();
        let usable = state.as_ref().is_some_and(|s| {
            // SAFETY: the read lock protects the live engine and the ABI permits concurrent metrics.
            unsafe { (self.dll.metrics)(s.ptr as *mut c_void, &mut raw) == 0 }
        });
        let state = if usable {
            match raw.state {
                0 => State::Loading,
                1 => State::Idle,
                2 => State::Prefill,
                3 => State::Decode,
                _ => State::Error,
            }
        } else if self.loading.lock().unwrap().finished {
            State::Error
        } else {
            State::Loading
        };
        let mode = if usable {
            match raw.mode {
                1 => Mode::Exact,
                2 => Mode::Performance,
                3 => Mode::Approx,
                _ => self.config.default_mode,
            }
        } else {
            self.config.default_mode
        };
        let floating = |n: f64| (usable && n.is_finite()).then_some(n);
        let integer = |n: u64| (usable && n != u64::MAX).then_some(n);
        let small = |n| integer(n).map(|x| x.min(u64::from(u32::MAX)) as u32);
        Metrics {
            state,
            mode,
            ttft_ms: floating(raw.ttft_ms),
            prefill_tps: floating(raw.prefill_tps),
            decode_tps: floating(raw.decode_tps),
            average_tps: floating(raw.average_tps),
            vram_used: integer(raw.vram_used),
            vram_total: integer(raw.vram_total),
            ram_used: integer(raw.ram_used),
            ram_total: integer(raw.ram_total),
            ssd_read_bytes_per_s: floating(raw.ssd_read_bytes_per_s),
            experts_vram: small(raw.experts_vram),
            experts_ram: small(raw.experts_ram),
            experts_loaded_from_ssd: integer(raw.experts_loaded_from_ssd),
            cache_hit_rate: floating(raw.cache_hit_rate),
            speculative_accept_rate: floating(raw.speculative_accept_rate),
            skipped_weight: floating(raw.skipped_weight),
            cpu_percent: floating(raw.cpu_percent),
            gpu_percent: floating(raw.gpu_percent),
            context_tokens: raw.context_tokens,
            context_max: raw.context_max,
        }
    }
    fn generate(
        &self,
        r: &GenerateRequest,
        callback: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        if self.stopping.load(Ordering::Acquire) {
            return Err(EngineError::NotReady);
        }
        if self.generating.swap(true, Ordering::AcqRel) {
            return Err(EngineError::Internal(
                "Une génération est déjà active".into(),
            ));
        }
        struct Reset<'a>(&'a AtomicBool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _reset = Reset(&self.generating);
        let state = self.state.read().unwrap();
        let engine = state.as_ref().ok_or_else(|| {
            if self.loading.lock().unwrap().error.is_some() {
                EngineError::Internal("Le chargement a échoué".into())
            } else {
                EngineError::NotReady
            }
        })?;
        let content: Vec<_> = r
            .messages
            .iter()
            .map(|m| {
                (
                    m.content.replace('\0', "�"),
                    m.reasoning.as_deref().map(|s| s.replace('\0', "�")),
                )
            })
            .collect();
        let messages: Vec<_> = r
            .messages
            .iter()
            .zip(&content)
            .map(|(m, (content, reasoning))| abi::Message {
                role: match m.role {
                    Role::System => 0,
                    Role::User => 1,
                    Role::Assistant => 2,
                    // Such a request is refused before it comes here.
                    Role::Tool => 1,
                },
                has_reasoning: u32::from(reasoning.is_some()),
                content: content.as_str().into(),
                reasoning: reasoning.as_deref().unwrap_or("").into(),
            })
            .collect();
        let prompt = engine.segments.map(|_| prompt(r)).unwrap_or_default();
        let segments: Vec<_> = prompt
            .iter()
            .map(|s| abi::Segment {
                text: s.text.as_str().into(),
                control: u32::from(s.control),
                reserved: 0,
            })
            .collect();
        let whole = engine.segments.is_none();
        let request = abi::Request {
            struct_size: size_of::<abi::Request>() as u32,
            mode: r.mode.map_or(0, mode),
            messages: if whole {
                messages.as_ptr()
            } else {
                std::ptr::null()
            },
            message_count: if whole { messages.len() } else { 0 },
            temperature: r.temperature,
            top_p: r.top_p,
            max_tokens: r.max_tokens.unwrap_or(0),
            reasoning_effort: if whole {
                u32::from(r.reasoning_effort.unwrap_or(0))
            } else {
                0
            },
            has_seed: u32::from(r.seed.is_some()),
            reserved: 0,
            seed: r.seed.unwrap_or(0),
        };
        let mut finish = abi::Finish {
            struct_size: size_of::<abi::Finish>() as u32,
            ..Default::default()
        };
        let mut context = Sink {
            callback,
            stopping: &self.stopping,
            calls: (!whole && !r.tools.is_empty()).then(CallReader::default),
        };
        let mut error = [0; 1024];
        // SAFETY: the read lock protects the engine and all ABI buffers live throughout the blocking call.
        let status = unsafe {
            let handle = engine.ptr as *mut c_void;
            let user = std::ptr::from_mut(&mut context).cast();
            let (buffer, size) = (error.as_mut_ptr(), error.len());
            match engine.segments {
                Some(generate) => generate(
                    handle,
                    &request,
                    segments.as_ptr(),
                    segments.len(),
                    text,
                    user,
                    &mut finish,
                    buffer,
                    size,
                ),
                None => {
                    (self.dll.generate)(handle, &request, text, user, &mut finish, buffer, size)
                }
            }
        };
        if status == 0
            && let Some(piece) = context.calls.as_mut().and_then(CallReader::end)
        {
            (context.callback)(event(piece));
        }
        let reason = match status {
            0 => match finish.reason {
                0 => FinishReason::Stop,
                1 => FinishReason::Length,
                2 => FinishReason::Cancelled,
                _ => return Err(EngineError::Internal("Motif de fin inconnu".into())),
            },
            2 => return Err(EngineError::NotReady),
            3 => {
                return Err(EngineError::ContextTooLong {
                    tokens: finish.prompt_tokens,
                    max: finish.context_max,
                });
            }
            7 => FinishReason::Cancelled,
            _ => return Err(EngineError::Internal(message(&error))),
        };
        Ok(Finish {
            reason,
            prompt_tokens: finish.prompt_tokens,
            completion_tokens: finish.completion_tokens,
        })
    }
}
/// The whole conversation in the format of NemoChonk.
fn prompt(r: &GenerateRequest) -> Vec<eng_tools::Segment> {
    let clean = |s: &str| s.replace('\0', "\u{fffd}");
    let turns: Vec<_> = r
        .messages
        .iter()
        .map(|m| nemochonk::Turn {
            speaker: match m.role {
                Role::System => Speaker::System,
                Role::User => Speaker::User,
                Role::Assistant => Speaker::Assistant,
                Role::Tool => Speaker::Tool,
            },
            content: clean(&m.content),
            reasoning: clean(m.reasoning.as_deref().unwrap_or_default()),
            calls: m
                .tool_calls
                .iter()
                .map(|c| nemochonk::Call {
                    id: c.id.clone(),
                    name: clean(&c.name),
                    arguments: clean(&c.arguments),
                })
                .collect(),
            answers: m.tool_call_id.clone(),
        })
        .collect();
    // This model has no setting without reasoning: the lowest one stands in.
    let effort = match r.reasoning_effort {
        None | Some(..=50) => Effort::Low,
        Some(51..=75) => Effort::High,
        Some(76..) => Effort::Max,
    };
    nemochonk::render(&turns, &r.tools, effort)
}
#[cfg(test)]
mod tests {
    use super::abi::*;
    #[test]
    fn layout_x64() {
        assert_eq!(size_of::<EngStr>(), 16);
        assert_eq!(size_of::<Options>(), 104);
        assert_eq!(std::mem::offset_of!(Options, search_dirs), 56);
        assert_eq!(size_of::<Message>(), 40);
        assert_eq!(size_of::<Request>(), 56);
        assert_eq!(std::mem::offset_of!(Request, seed), 48);
        assert_eq!(size_of::<Finish>(), 20);
        assert_eq!(size_of::<Segment>(), 24);
        assert_eq!(size_of::<Metrics>(), 160);
        assert_eq!(std::mem::offset_of!(Metrics, vram_used), 104);
    }
}
