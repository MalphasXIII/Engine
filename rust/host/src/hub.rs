//! One application, several engines, one of them in memory at a time. See docs/contracts/MOTEURS.md.
use crate::{CoreEngine, CoreLibrary, HostConfig, HostError};
use eng_server::{
    Change, Engine, EngineError, Event, Finish, Flow, GenerateRequest, Metrics, Mode, ModelInfo,
    State,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Settings of one engine: those of version 1, less what belongs to the server.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineConfig {
    core: PathBuf,
    /// Name of the model for the clients. Absent: the key of the engine.
    #[serde(default)]
    id: Option<String>,
    model: PathBuf,
    #[serde(default)]
    engram: Option<PathBuf>,
    #[serde(default)]
    draft: Option<PathBuf>,
    #[serde(default)]
    search_dirs: Vec<PathBuf>,
    default_mode: Mode,
    #[serde(default)]
    vram_limit_mib: Option<u64>,
    #[serde(default)]
    ram_limit_mib: Option<u64>,
    #[serde(default)]
    context_max: Option<u32>,
    #[serde(default)]
    cpu_threads: Option<u32>,
    #[serde(default = "skipped")]
    max_skipped_weight: f32,
    #[serde(default = "yes")]
    speculation: bool,
}
fn skipped() -> f32 {
    0.35
}
fn yes() -> bool {
    true
}
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HubConfig {
    version: u32,
    pub listen: std::net::SocketAddr,
    #[serde(default)]
    pub tailscale: Option<eng_server::Tailnet>,
    #[serde(default)]
    pub allowed_origins: Vec<String>,
    active: String,
    engines: BTreeMap<String, EngineConfig>,
}
impl HubConfig {
    /// None: the file is of another version. Files of the models are checked when they are loaded.
    pub fn load(path: &Path) -> Result<Option<Self>, HostError> {
        let bad = |s: String| HostError::Config(s);
        let path = path.canonicalize()?;
        let raw: Value =
            serde_json::from_slice(&std::fs::read(&path)?).map_err(|e| bad(e.to_string()))?;
        if raw["version"] != 2 {
            return Ok(None);
        }
        let mut config: Self = serde_json::from_value(raw).map_err(|e| bad(e.to_string()))?;
        let parent = path.parent().unwrap_or(Path::new("."));
        for engine in config.engines.values_mut() {
            for entry in std::iter::once(&mut engine.model)
                .chain(engine.engram.iter_mut())
                .chain(engine.draft.iter_mut())
                .chain(&mut engine.search_dirs)
            {
                if entry.is_relative() && !entry.as_os_str().is_empty() {
                    *entry = parent.join(&*entry);
                }
            }
        }
        let mut ids: Vec<_> = config.engines.iter().map(|(k, e)| name(k, e)).collect();
        ids.sort();
        ids.dedup();
        if config.version != 2
            || !config.engines.contains_key(&config.active)
            || ids.len() != config.engines.len()
            || config.tailscale.as_ref().is_some_and(|t| !t.valid())
        {
            return Err(bad("Configuration invalide".into()));
        }
        Ok(Some(config))
    }
    fn of(&self, engine: &EngineConfig) -> HostConfig {
        let e = engine.clone();
        HostConfig {
            version: 1,
            model: e.model,
            engram: e.engram,
            draft: e.draft,
            search_dirs: e.search_dirs,
            listen: self.listen,
            tailscale: None,
            allowed_origins: Vec::new(),
            default_mode: e.default_mode,
            vram_limit_mib: e.vram_limit_mib,
            ram_limit_mib: e.ram_limit_mib,
            context_max: e.context_max,
            cpu_threads: e.cpu_threads,
            max_skipped_weight: e.max_skipped_weight,
            speculation: e.speculation,
        }
    }
}
fn name(key: &str, engine: &EngineConfig) -> String {
    engine.id.clone().unwrap_or_else(|| key.into())
}
/// Size of a model, with the other parts of a file named …-00001-of-00005.gguf. None: a part is missing.
fn size(model: &Path) -> Option<u64> {
    let file = model.file_name()?.to_str()?;
    let parts = file.strip_suffix(".gguf").and_then(|s| {
        let (start, count) = s.rsplit_once("-of-")?;
        let (start, _) = start.rsplit_once('-')?;
        Some((start, count, count.parse::<u32>().ok()?))
    });
    let Some((start, count, total)) = parts else {
        return model
            .metadata()
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
    };
    (1..=total.min(1000)).try_fold(0, |sum, n| {
        let part = model.with_file_name(format!("{start}-{n:05}-of-{count}.gguf"));
        Some(sum + part.metadata().ok()?.len())
    })
}

struct Current {
    key: String,
    engine: Option<Arc<CoreEngine>>,
    /// Model file the engine was started with.
    model: PathBuf,
    error: Option<String>,
}
pub struct Hub {
    file: PathBuf,
    dir: PathBuf,
    config: Mutex<HubConfig>,
    current: RwLock<Current>,
    libraries: Mutex<BTreeMap<String, Arc<CoreLibrary>>>,
    /// A change of engine is under way, or an answer is being written.
    busy: AtomicBool,
    stopping: AtomicBool,
}
struct Hold<'a>(&'a AtomicBool);
impl Drop for Hold<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
impl Hub {
    /// `dir` holds the DLLs. The active engine starts to load at once.
    pub fn start(file: &Path, dir: &Path, config: HubConfig) -> Arc<Self> {
        let key = config.active.clone();
        let hub = Arc::new(Self {
            file: file.into(),
            dir: dir.into(),
            current: RwLock::new(Current {
                model: config.engines[&key].model.clone(),
                key: key.clone(),
                engine: None,
                error: None,
            }),
            config: Mutex::new(config),
            libraries: Mutex::new(BTreeMap::new()),
            busy: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
        });
        hub.open(&key);
        hub
    }
    fn library(&self, key: &str) -> Result<Arc<CoreLibrary>, HostError> {
        let mut libraries = self.libraries.lock().unwrap();
        if let Some(dll) = libraries.get(key) {
            return Ok(Arc::clone(dll));
        }
        let core = self.config.lock().unwrap().engines[key].core.clone();
        let dll = CoreLibrary::load(&self.dir.join(core))?;
        libraries.insert(key.into(), Arc::clone(&dll));
        Ok(dll)
    }
    /// Starts the engine `key`. The one before must be gone.
    fn open(&self, key: &str) {
        let settings = {
            let config = self.config.lock().unwrap();
            config.of(&config.engines[key])
        };
        let library = self.library(key);
        let mut current = self.current.write().unwrap();
        if self.stopping.load(Ordering::Acquire) {
            return;
        }
        current.model.clone_from(&settings.model);
        match library {
            Ok(dll) => current.engine = Some(CoreEngine::start(dll, settings)),
            Err(e) => current.error = Some(e.to_string()),
        }
    }
    fn engine(&self) -> Option<Arc<CoreEngine>> {
        self.current.read().unwrap().engine.clone()
    }
    fn key(&self, id: &str) -> Option<String> {
        let config = self.config.lock().unwrap();
        let mut engines = config.engines.iter();
        engines
            .find(|(k, e)| name(k, e) == id)
            .map(|(k, _)| k.clone())
    }
    /// Why the last loading failed.
    pub fn error(&self) -> Option<String> {
        let current = self.current.read().unwrap();
        if let Some(error) = &current.error {
            return Some(error.clone());
        }
        let engine = current.engine.clone()?;
        drop(current);
        if engine.metrics().state != State::Error {
            return None;
        }
        engine.wait_ready().err().map(|e| e.to_string())
    }
    pub fn stop(&self) {
        self.stopping.store(true, Ordering::Release);
        let engine = self.current.write().unwrap().engine.take();
        if let Some(engine) = engine {
            engine.stop();
        }
    }
    fn change(self: Arc<Self>, id: &str) -> Result<(), Change> {
        let key = self.key(id).ok_or(Change::Unknown)?;
        if self.busy.swap(true, Ordering::AcqRel) {
            return Err(Change::Busy);
        }
        let hold = Hold(&self.busy);
        let state = self.metrics().state;
        if !matches!(state, State::Idle | State::Error) {
            return Err(Change::Busy);
        }
        let wanted = self.config.lock().unwrap().engines[&key].model.clone();
        {
            let current = self.current.read().unwrap();
            if current.key == key && current.model == wanted && state == State::Idle {
                return Ok(());
            }
        }
        // Without an engine nor an error, the state is "loading".
        let old = {
            let mut current = self.current.write().unwrap();
            current.key.clone_from(&key);
            current.error = None;
            current.engine.take()
        };
        std::mem::forget(hold);
        let hub = Arc::clone(&self);
        let started = std::thread::Builder::new()
            .name("eng-change".into())
            .spawn(move || {
                let _hold = Hold(&hub.busy);
                if let Some(old) = old {
                    old.stop();
                }
                hub.open(&key);
                if let Err(e) = hub.write(|raw| raw["active"] = json!(key)) {
                    eprintln!("Configuration non enregistrée : {e}");
                }
            });
        if let Err(e) = started {
            self.current.write().unwrap().error = Some(e.to_string());
            self.busy.store(false, Ordering::Release);
        }
        Ok(())
    }
    /// Changes the file of the configuration, whole or not at all.
    fn write(&self, change: impl FnOnce(&mut Value)) -> std::io::Result<()> {
        let _one_at_a_time = self.config.lock().unwrap();
        let mut raw: Value = serde_json::from_slice(&std::fs::read(&self.file)?)?;
        change(&mut raw);
        let new = self.file.with_extension("json.new");
        let mut to = std::fs::File::create(&new)?;
        to.write_all(&serde_json::to_vec_pretty(&raw)?)?;
        to.sync_all()?;
        drop(to);
        std::fs::rename(new, &self.file)
    }
    fn moved(&self, id: &str, folder: &Path) -> Result<(), Change> {
        let key = self.key(id).ok_or(Change::Unknown)?;
        let invalid = |s: &str| Err(Change::Invalid(s.into()));
        if !folder.is_absolute() || folder.to_str().is_none_or(|s| s.contains('\0')) {
            return invalid("Il faut le chemin complet d'un dossier.");
        }
        if !folder.is_dir() {
            return invalid("Ce dossier n'existe pas.");
        }
        let old = self.config.lock().unwrap().engines[&key].clone();
        let Some(model) = old.model.file_name().map(|f| folder.join(f)) else {
            return invalid("Le modèle n'a pas de nom de fichier.");
        };
        if !model.is_file() {
            return Err(Change::Invalid(format!(
                "Le fichier {} n'est pas dans ce dossier.",
                model.file_name().unwrap_or_default().to_string_lossy()
            )));
        }
        if size(&model).is_none() {
            return invalid("Il manque une partie du modèle dans ce dossier.");
        }
        // The other files follow if they were beside the model and are in the new folder too, else stay where they are.
        let follow = |file: &Option<PathBuf>| -> Option<PathBuf> {
            let file = file.as_ref()?;
            let inside = file.strip_prefix(old.model.parent()?).ok()?;
            Some(folder.join(inside)).filter(|f| f.is_file())
        };
        let (draft, engram) = (follow(&old.draft), follow(&old.engram));
        let written = self.write(|raw| {
            let entry = &mut raw["engines"][&key];
            entry["model"] = json!(model);
            for (k, v) in [("draft", &draft), ("engram", &engram)] {
                if let Some(v) = v {
                    entry[k] = json!(v);
                }
            }
        });
        if let Err(e) = written {
            return Err(Change::Invalid(format!(
                "Configuration non enregistrée : {e}"
            )));
        }
        let mut config = self.config.lock().unwrap();
        if let Some(entry) = config.engines.get_mut(&key) {
            entry.model = model;
            entry.draft = draft.or(old.draft);
            entry.engram = engram.or(old.engram);
        }
        Ok(())
    }
}
/// What the server holds: a change of engine outlives the request that asks for it.
pub struct HubEngine(pub Arc<Hub>);
impl Engine for Hub {
    fn model_id(&self) -> String {
        let key = self.current.read().unwrap().key.clone();
        name(&key, &self.config.lock().unwrap().engines[&key])
    }
    fn metrics(&self) -> Metrics {
        if let Some(engine) = self.engine() {
            return engine.metrics();
        }
        let current = self.current.read().unwrap();
        let failed = current.error.is_some();
        let key = current.key.clone();
        drop(current);
        Metrics::empty(
            if failed { State::Error } else { State::Loading },
            self.config.lock().unwrap().engines[&key].default_mode,
        )
    }
    fn probe(&self, name: &str) -> Option<Value> {
        if let Some(engine) = self.engine() {
            return engine.probe(name);
        }
        // Between two engines: the one before is leaving the memory.
        let waiting = name == "loading" && self.current.read().unwrap().error.is_none();
        waiting.then(|| json!({"items":[{"id":"total","done":0,"total":0}]}))
    }
    fn tools(&self) -> bool {
        self.engine().is_none_or(|e| e.tools())
    }
    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        if self.busy.swap(true, Ordering::AcqRel) {
            return Err(EngineError::NotReady);
        }
        let _hold = Hold(&self.busy);
        let engine = self.engine().ok_or_else(|| {
            if self.current.read().unwrap().error.is_some() {
                EngineError::Internal("Le chargement a échoué".into())
            } else {
                EngineError::NotReady
            }
        })?;
        engine.generate(request, sink)
    }
}
impl Engine for HubEngine {
    fn model_id(&self) -> String {
        self.0.model_id()
    }
    fn metrics(&self) -> Metrics {
        self.0.metrics()
    }
    fn probe(&self, name: &str) -> Option<Value> {
        self.0.probe(name)
    }
    fn tools(&self) -> bool {
        self.0.tools()
    }
    fn engine(&self) -> Option<String> {
        Some(self.0.current.read().unwrap().key.clone())
    }
    fn models(&self) -> Vec<ModelInfo> {
        let hub = &self.0;
        let config = hub.config.lock().unwrap().clone();
        let current = hub.current.read().unwrap().key.clone();
        let ready = !matches!(self.metrics().state, State::Loading | State::Error);
        let all = config.engines.iter().map(|(key, e)| {
            let about = hub.library(key).ok().and_then(|dll| dll.about());
            let about = about.unwrap_or(Value::Null);
            let bytes = size(&e.model);
            ModelInfo {
                id: name(key, e),
                name: about["name"].as_str().unwrap_or(key).into(),
                modes: serde_json::from_value(about["modes"].clone())
                    .unwrap_or_else(|_| vec![e.default_mode]),
                engine: key.clone(),
                loaded: ready && *key == current,
                path: e.model.parent().unwrap_or(Path::new("")).into(),
                bytes,
            }
        });
        all.collect()
    }
    fn load(&self, id: &str) -> Result<(), Change> {
        Arc::clone(&self.0).change(id)
    }
    fn set_path(&self, id: &str, folder: &Path) -> Result<(), Change> {
        self.0.moved(id, folder)
    }
    fn generate(
        &self,
        request: &GenerateRequest,
        sink: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        self.0.generate(request, sink)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn size_counts_every_part() {
        let dir = std::env::temp_dir().join(format!("eng-hub-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in 1..=2 {
            std::fs::write(dir.join(format!("m-{n:05}-of-00002.gguf")), b"abc").unwrap();
        }
        let first = dir.join("m-00001-of-00002.gguf");
        assert_eq!(size(&first), Some(6));
        std::fs::remove_file(dir.join("m-00002-of-00002.gguf")).unwrap();
        assert_eq!(size(&first), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
