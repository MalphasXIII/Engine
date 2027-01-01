use eng_host::{CoreEngine, CoreLibrary, HostConfig, Hub, HubConfig, HubEngine};
use eng_server::{Engine, Event, Flow, GenerateRequest, Message, Mode, Role, Server, ServerConfig};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

static INTERRUPTS: AtomicU8 = AtomicU8::new(0);

#[cfg(windows)]
fn install_handler() -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::Foundation::BOOL;
    use windows::Win32::System::Console::SetConsoleCtrlHandler;
    unsafe extern "system" fn handler(reason: u32) -> BOOL {
        if matches!(reason, 0 | 1 | 2 | 5 | 6) {
            if INTERRUPTS.fetch_add(1, Ordering::AcqRel) > 0 {
                std::process::exit(130);
            }
            if reason >= 2 {
                let started = std::time::Instant::now();
                while INTERRUPTS.load(Ordering::Acquire) == 1
                    && started.elapsed() < Duration::from_secs(4)
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            BOOL(1)
        } else {
            BOOL(0)
        }
    }
    // SAFETY: the handler is a static callback with the signature required by Windows.
    unsafe { SetConsoleCtrlHandler(Some(handler), true)? };
    Ok(())
}
#[cfg(not(windows))]
fn install_handler() -> Result<(), Box<dyn std::error::Error>> {
    Ok(())
}

#[cfg(windows)]
struct Instance(windows::Win32::Foundation::HANDLE);
#[cfg(windows)]
impl Instance {
    fn open(path: &Path) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError};
        use windows::Win32::System::Threading::CreateMutexW;
        let key = path.canonicalize()?.to_string_lossy().to_lowercase();
        let fingerprint = key.bytes().fold(14695981039346656037u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(1099511628211)
        });
        let name: Vec<_> = format!("Local\\KrollEngine-{fingerprint:016x}")
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: the terminated name remains alive and the handle is closed on every path.
        unsafe {
            let handle = CreateMutexW(None, false, windows::core::PCWSTR(name.as_ptr()))?;
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = CloseHandle(handle);
                return Ok(None);
            }
            Ok(Some(Self(handle)))
        }
    }
}
#[cfg(windows)]
impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: this instance owns the mutex handle.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.0);
        }
    }
}
#[cfg(not(windows))]
struct Instance;
#[cfg(not(windows))]
impl Instance {
    fn open(path: &Path) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        path.metadata()?;
        Ok(Some(Self))
    }
}
/// A file of version 1 has one engine, version 2 several.
enum Settings {
    One(Arc<CoreLibrary>, Box<HostConfig>),
    Several(HubConfig),
}
enum App {
    One(Arc<CoreEngine>),
    Several(Arc<Hub>),
}
impl App {
    fn engine(&self) -> Arc<dyn Engine> {
        match self {
            Self::One(engine) => Arc::clone(engine) as Arc<dyn Engine>,
            Self::Several(hub) => Arc::new(HubEngine(Arc::clone(hub))),
        }
    }
    /// Why nothing is loaded. Only once the state is an error.
    fn error(&self) -> Option<String> {
        match self {
            Self::One(engine) => {
                let failed = engine.metrics().state == eng_server::State::Error;
                failed
                    .then(|| engine.wait_ready().err())?
                    .map(|e| e.to_string())
            }
            Self::Several(hub) => hub.error(),
        }
    }
    fn stop(&self) {
        match self {
            Self::One(engine) => engine.stop(),
            Self::Several(hub) => hub.stop(),
        }
    }
}
fn run() -> Result<i32, Box<dyn std::error::Error>> {
    let exe = std::env::current_exe()?;
    let dir = exe.parent().ok_or("Dossier exécutable introuvable")?;
    let mut args = std::env::args_os().skip(1);
    let command = args.next().ok_or("Commande requise")?;
    let command = command.to_str().ok_or("Commande invalide")?;
    if !matches!(command, "serve" | "run" | "check" | "init") {
        return Err("Commande inconnue".into());
    }
    let mut file = dir.join("config").join("engine.json");
    let mut model = None;
    let (mut mode, mut max_tokens, mut temperature, mut seed) = (None, None, 1_f32, None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("Valeur manquante")?;
        match flag.to_str() {
            Some("--config") => file = PathBuf::from(value),
            Some("--model") if command == "init" => model = Some(PathBuf::from(value)),
            Some("--mode") if command == "run" => {
                mode = Some(match value.to_str() {
                    Some("exact") => Mode::Exact,
                    Some("performance") => Mode::Performance,
                    Some("approx") => Mode::Approx,
                    _ => return Err("Mode inconnu".into()),
                });
            }
            Some("--max-tokens") if command == "run" => {
                max_tokens = Some(
                    value
                        .to_str()
                        .ok_or("Nombre de tokens invalide")?
                        .parse::<u32>()?,
                );
                if max_tokens == Some(0) {
                    return Err("Nombre de tokens invalide".into());
                }
            }
            Some("--temperature") if command == "run" => {
                temperature = value.to_str().ok_or("Température invalide")?.parse()?;
                if !(0. ..=2.).contains(&temperature) {
                    return Err("Température invalide".into());
                }
            }
            Some("--seed") if command == "run" => {
                seed = Some(value.to_str().ok_or("Graine invalide")?.parse::<u64>()?)
            }
            _ => return Err("Paramètre inconnu".into()),
        }
    }
    if command == "init" {
        let model = model.ok_or("--model requis")?.canonicalize()?;
        let config = HostConfig {
            version: 1,
            model,
            engram: None,
            draft: None,
            search_dirs: Vec::new(),
            listen: ([127, 0, 0, 1], 8080).into(),
            tailscale: None,
            allowed_origins: Vec::new(),
            default_mode: Mode::Approx,
            vram_limit_mib: None,
            ram_limit_mib: None,
            context_max: None,
            cpu_threads: None,
            max_skipped_weight: 0.35,
            speculation: true,
        };
        config.validate()?;
        let json = serde_json::to_vec_pretty(&config)?;
        if let Some(parent) = file.parent().filter(|path| !path.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut dest = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(file)?;
        dest.write_all(&json)?;
        dest.sync_all()?;
        return Ok(0);
    }
    let settings = match HubConfig::load(&file)? {
        Some(config) => Settings::Several(config),
        None => {
            let config = HostConfig::load(&file)?;
            let dll = CoreLibrary::load(&dir.join("eng_core.dll"))?;
            Settings::One(dll, Box::new(config))
        }
    };
    if command == "check" {
        println!("Configuration et ABI vérifiées.");
        return Ok(0);
    }
    let Some(_instance) = Instance::open(&file)? else {
        eprintln!("Une instance utilise déjà cette configuration.");
        return Ok(2);
    };
    install_handler()?;
    let (listen, tailnet, allowed_origins) = match &settings {
        Settings::One(_, c) => (c.listen, c.tailscale.clone(), c.allowed_origins.clone()),
        Settings::Several(c) => (c.listen, c.tailscale.clone(), c.allowed_origins.clone()),
    };
    let app = match settings {
        Settings::One(dll, config) => App::One(CoreEngine::start(dll, *config)),
        Settings::Several(config) => App::Several(Hub::start(&file, dir, config)),
    };
    let engine = app.engine();
    if command == "serve" {
        let settings = ServerConfig {
            addr: listen,
            tailnet,
            allowed_origins,
            api_key: std::env::var("ENG_API_KEY").ok(),
            ..Default::default()
        };
        let server = Server::start(settings, Arc::clone(&engine))?;
        log("INFO", &format!("Écoute sur {}", server.local_addr()));
        let mut announced = false;
        let mut tailnet = None;
        while INTERRUPTS.load(Ordering::Acquire) == 0 {
            let failed = engine.metrics().state == eng_server::State::Error;
            if failed
                && !announced
                && let Some(error) = app.error()
            {
                log("ERREUR", &error);
            }
            announced = failed;
            if server.tailnet_addr() != tailnet {
                tailnet = server.tailnet_addr();
                match tailnet {
                    Some(addr) => log("INFO", &format!("Écoute Tailscale sur {addr}")),
                    None => log("INFO", "Tailscale absent : écoute locale seulement"),
                }
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        let shutdown = std::thread::spawn(move || server.shutdown());
        // Shutting down the sockets lets the generation callback return Stop.
        let _ = shutdown.join();
        app.stop();
    } else {
        let mut content = String::new();
        io::stdin().read_to_string(&mut content)?;
        while engine.metrics().state == eng_server::State::Loading {
            if INTERRUPTS.load(Ordering::Acquire) > 0 {
                app.stop();
                return Ok(130);
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        if let Some(error) = app.error() {
            return Err(error.into());
        }
        let request = GenerateRequest {
            messages: vec![Message {
                role: Role::User,
                reasoning: None,
                content,
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
            mode,
            temperature,
            top_p: 1.,
            max_tokens,
            seed,
            reasoning_effort: Some(75),
            tools: Vec::new(),
        };
        let finish = engine.generate(&request, &mut |event| {
            if INTERRUPTS.load(Ordering::Acquire) > 0 {
                return Flow::Stop;
            }
            let result = match event {
                Event::Content(text) => {
                    let mut out = io::stdout().lock();
                    out.write_all(text.as_bytes()).and_then(|_| out.flush())
                }
                // Without tools in the request, there is no call.
                Event::ToolCall(_) | Event::ToolArguments(_) => Ok(()),
                Event::Reasoning(text) => {
                    let mut out = io::stderr().lock();
                    out.write_all(text.as_bytes()).and_then(|_| out.flush())
                }
            };
            if result.is_ok() {
                Flow::Continue
            } else {
                Flow::Stop
            }
        });
        if let Err(error) = finish {
            return Err(format!("Génération échouée : {error:?}").into());
        }
        eprintln!("\n{}", serde_json::to_string(&engine.metrics())?);
        app.stop();
    }
    let interrupted = INTERRUPTS.swap(3, Ordering::AcqRel) > 0;
    Ok(if interrupted { 130 } else { 0 })
}
fn log(level: &str, message: &str) {
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    eprintln!("{time} {level} {message}");
}
fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            log("ERREUR", &error.to_string());
            std::process::exit(1);
        }
    }
}
