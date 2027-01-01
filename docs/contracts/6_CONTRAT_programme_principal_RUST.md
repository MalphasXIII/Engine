# Contrat de module : `host`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : Rust stable 1.101, édition 2024, cible `x86_64-pc-windows-msvc`. Doit passer `cargo build --release`, `cargo test` et `cargo clippy --all-targets -- -D warnings`. Dépendances autorisées, et aucune autre : `windows` (crate officielle de Microsoft), `serde` (avec `derive`) et `serde_json`, et la crate locale `eng-server`. `unsafe` seulement là où il est indispensable, avec un commentaire `// SAFETY:`.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Le programme principal, `kroll-engine.exe`. Il lit la configuration, charge le cœur de calcul C++ (`eng_core.dll`) par une interface C, et le relie au serveur HTTP. Le cœur et le serveur sont écrits par ailleurs : tu écris seulement ce qui les relie.

## 2. Fichiers

```
rust/host/Cargo.toml                 (paquet : eng-host, bibliothèque eng_host, exécutable kroll-engine)
rust/host/README.md
rust/host/include/eng_core.h         (copie exacte de l'en-tête ci-dessous)
rust/host/src/lib.rs, main.rs, *.rs
rust/host/tests/*.rs
rust/host/testcore/                  (paquet séparé : cdylib qui imite eng_core.dll, annoncé comme factice)
```

Dépendance locale : `eng-server = { path = "../server" }`.

## 3. Interfaces figées

### Cœur de calcul : `eng_core.h`

```c
#ifndef ENG_CORE_H
#define ENG_CORE_H
#include <stddef.h>
#include <stdint.h>

#if defined(ENG_CORE_BUILD)
#define ENG_API __declspec(dllexport)
#else
#define ENG_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* All strings are UTF-8 with an explicit length and may contain any byte except NUL.
   struct_size is set by the caller to sizeof the structure. */
#define ENG_ABI_VERSION 1u
#define ENG_U64_UNKNOWN UINT64_MAX     /* not measured; an unknown double is NaN */

typedef struct eng_engine eng_engine;
typedef struct { const char* data; size_t size; } eng_str;

enum { ENG_MODE_DEFAULT = 0, ENG_MODE_EXACT = 1, ENG_MODE_PERFORMANCE = 2, ENG_MODE_APPROX = 3 };
enum { ENG_STATE_LOADING = 0, ENG_STATE_IDLE = 1, ENG_STATE_PREFILL = 2, ENG_STATE_DECODE = 3, ENG_STATE_ERROR = 4 };
enum { ENG_ROLE_SYSTEM = 0, ENG_ROLE_USER = 1, ENG_ROLE_ASSISTANT = 2 };
enum { ENG_TEXT_REASONING = 0, ENG_TEXT_CONTENT = 1 };
enum { ENG_FINISH_STOP = 0, ENG_FINISH_LENGTH = 1, ENG_FINISH_CANCELLED = 2 };
enum {
    ENG_OK = 0, ENG_E_INVALID = 1, ENG_E_NOT_READY = 2, ENG_E_CONTEXT = 3, ENG_E_FILE = 4,
    ENG_E_MEMORY = 5, ENG_E_GPU = 6, ENG_E_CANCELLED = 7, ENG_E_INTERNAL = 8
};

typedef struct {
    uint32_t struct_size;
    int32_t default_mode;              /* ENG_MODE_*, not DEFAULT */
    eng_str model;                     /* first shard */
    eng_str engram;                    /* may be empty */
    eng_str draft;                     /* DSpark file, may be empty */
    const eng_str* search_dirs;        /* where the other shards may be */
    size_t search_dir_count;
    uint64_t vram_limit_bytes;         /* 0 = automatic */
    uint64_t ram_limit_bytes;          /* 0 = automatic */
    uint32_t context_max;              /* 0 = automatic */
    uint32_t cpu_threads;              /* 0 = automatic */
    float max_skipped_weight;          /* approximate mode, 0..1 */
    uint32_t speculation;              /* 0 = off, 1 = on */
} eng_options;

typedef struct {
    int32_t role;
    uint32_t has_reasoning;
    eng_str content;
    eng_str reasoning;
} eng_message;

typedef struct {
    uint32_t struct_size;
    int32_t mode;
    const eng_message* messages;
    size_t message_count;
    float temperature;
    float top_p;
    uint32_t max_tokens;               /* 0 = engine limit */
    uint32_t reasoning_effort;         /* 0 = thinking off, else 1..100 */
    uint32_t has_seed;
    uint32_t reserved;                 /* 0 */
    uint64_t seed;
} eng_request;

typedef struct {
    uint32_t struct_size;
    int32_t reason;                    /* ENG_FINISH_* */
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    uint32_t context_max;              /* also set with ENG_E_CONTEXT; prompt_tokens too */
} eng_finish;

typedef struct {
    uint32_t struct_size;
    int32_t state;
    int32_t mode;
    uint32_t context_tokens;
    uint32_t context_max;
    uint32_t reserved;
    double ttft_ms, prefill_tps, decode_tps, average_tps;
    double ssd_read_bytes_per_s, cache_hit_rate, speculative_accept_rate, skipped_weight;
    double cpu_percent, gpu_percent;
    uint64_t vram_used, vram_total, ram_used, ram_total;
    uint64_t experts_vram, experts_ram, experts_loaded_from_ssd;
} eng_metrics;

/* Whole UTF-8 characters only. Called on the thread of eng_generate. Return 0 to go on, else stop. */
typedef int32_t (*eng_text_fn)(void* user, int32_t kind, const char* text, size_t size);
/* Loading progress, on the thread of eng_create. Return 0 to go on, else cancel. */
typedef int32_t (*eng_progress_fn)(void* user, uint64_t done_bytes, uint64_t total_bytes);

ENG_API uint32_t eng_abi_version(void);

/* Blocking, may take a minute. On failure *out is NULL. `error` receives a NUL-terminated message,
   cut to error_size; it may be NULL when error_size is 0. */
ENG_API int32_t eng_create(const eng_options* options, eng_progress_fn progress, void* user,
                           eng_engine** out, char* error, size_t error_size);
/* No other call may be running. NULL is allowed. */
ENG_API void eng_destroy(eng_engine* engine);

/* Blocking. One generation at a time: ENG_E_INVALID otherwise. */
ENG_API int32_t eng_generate(eng_engine* engine, const eng_request* request, eng_text_fn text, void* user,
                             eng_finish* finish, char* error, size_t error_size);
/* From any thread; stops the running generation, does nothing otherwise. */
ENG_API void eng_cancel(eng_engine* engine);
/* From any thread, also during a generation. Cheap. */
ENG_API int32_t eng_get_metrics(eng_engine* engine, eng_metrics* out);
/* Returns the length without NUL; copies at most size - 1 bytes and a NUL. */
ENG_API size_t eng_model_id(eng_engine* engine, char* buffer, size_t size);

#ifdef __cplusplus
}
#endif
#endif
```

### Serveur : crate `eng_server`

Cette crate existe déjà. Voici son interface publique ; ne la réécris pas, sauf en version minimale dans un dossier de test si tu en as besoin.

```rust
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode { Exact, Performance, Approx }

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State { Loading, Idle, Prefill, Decode, Error }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role { System, User, Assistant }

#[derive(Clone, Debug, PartialEq)]
pub struct Message { pub role: Role, pub content: String, pub reasoning: Option<String> }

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
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event { Reasoning(String), Content(String) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow { Continue, Stop }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason { Stop, Length, Cancelled }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Finish { pub reason: FinishReason, pub prompt_tokens: u32, pub completion_tokens: u32 }

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError { ContextTooLong { tokens: u32, max: u32 }, NotReady, Internal(String) }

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

pub trait Engine: Send + Sync + 'static {
    fn model_id(&self) -> String;
    /// Cheap; may be called while a generation runs, from another thread.
    fn metrics(&self) -> Metrics;
    /// Blocking. Calls `sink` for each piece of text, in order. Must return soon after `Flow::Stop`.
    fn generate(&self, request: &GenerateRequest, sink: &mut dyn FnMut(Event) -> Flow) -> Result<Finish, EngineError>;
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub addr: SocketAddr,                 // default 127.0.0.1:8080
    pub api_key: Option<String>,          // when set: "Authorization: Bearer <key>" required, except on /health
    pub allowed_origins: Vec<String>,     // default empty: any request with an Origin header is refused
    pub max_body_bytes: usize,            // default 32 MiB
    pub max_connections: usize,           // default 64
    pub max_queue: usize,                 // default 8 waiting generations
    pub read_timeout: Duration,           // default 30 s, for headers and body
    pub write_timeout: Duration,          // default 30 s
}

impl Default for ServerConfig { /* the values above */ }

pub struct Server { /* private */ }

impl Server {
    /// Binds and starts serving in background threads. Port 0 picks a free port.
    pub fn start(config: ServerConfig, engine: Arc<dyn Engine>) -> std::io::Result<Server>;
    pub fn local_addr(&self) -> SocketAddr;
    /// Stops accepting, cancels generations, joins every thread.
    /// Returns within 5 s if the engine honours Flow::Stop.
    pub fn shutdown(self);
}
```

### Bibliothèque `eng_host`

```rust
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostConfig {
    pub version: u32,                    // 1
    pub model: PathBuf,
    pub engram: Option<PathBuf>,
    pub draft: Option<PathBuf>,
    pub search_dirs: Vec<PathBuf>,
    pub listen: std::net::SocketAddr,
    pub allowed_origins: Vec<String>,
    pub default_mode: eng_server::Mode,
    pub vram_limit_mib: Option<u64>,
    pub ram_limit_mib: Option<u64>,
    pub context_max: Option<u32>,
    pub cpu_threads: Option<u32>,
    pub max_skipped_weight: f32,
    pub speculation: bool,
}

#[derive(Debug)]
pub enum HostError { Config(String), Core { code: i32, message: String }, Io(std::io::Error) }

impl HostConfig {
    /// Relative paths are resolved against the folder of the configuration file.
    pub fn load(path: &Path) -> Result<Self, HostError>;
    pub fn validate(&self) -> Result<(), HostError>;
}

/// A loaded eng_core.dll. Checks eng_abi_version before anything else.
pub struct CoreLibrary { /* private */ }
impl CoreLibrary {
    /// Absolute path only.
    pub fn load(path: &Path) -> Result<Arc<Self>, HostError>;
}

/// Answers at once with State::Loading, creates the engine on a background thread.
pub struct CoreEngine { /* private */ }
impl CoreEngine {
    pub fn start(library: Arc<CoreLibrary>, config: HostConfig) -> Arc<Self>;
    /// Bytes loaded and total, once known.
    pub fn progress(&self) -> Option<(u64, u64)>;
    /// Blocks until loading succeeded or failed.
    pub fn wait_ready(&self) -> Result<(), HostError>;
    /// Cancels loading or the running generation, then destroys the engine. Idempotent.
    pub fn stop(&self);
}
impl eng_server::Engine for CoreEngine { /* ... */ }
```

## 4. Comportement

**Ligne de commande.**
- `kroll-engine serve [--config fichier]` : charge et sert jusqu'à Ctrl+C.
- `kroll-engine run [--config fichier] [--mode exact|performance|approx] [--max-tokens n] [--temperature t] [--seed n]` : lit la question sur l'entrée standard, écrit la réponse au fil de l'eau sur la sortie standard et la réflexion sur la sortie d'erreur, puis les mesures.
- `kroll-engine check [--config fichier]` : vérifie la configuration, les fichiers et la DLL sans charger le modèle. Code de sortie 0 ou 1.
- `kroll-engine init --model <fichier> [--config fichier]` : écrit une configuration par défaut, sans jamais remplacer un fichier existant.

Configuration par défaut : `config\engine.json` à côté de l'exécutable. Adresse `127.0.0.1:8080`, mode `approx`, `max_skipped_weight` 0.35, spéculation active. La clé d'API vient de la variable `ENG_API_KEY`, jamais du fichier.

**Interface C.**
- `LoadLibraryExW` avec un chemin absolu et `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32`. Par défaut, `eng_core.dll` à côté de l'exécutable. Une fonction absente ou une autre version : erreur claire. La DLL n'est jamais déchargée.
- Toutes les structures sont en `#[repr(C)]`, avec un test des tailles et des décalages, dont les valeurs attendues sont calculées à la main pour x64.
- Une panique Rust ne traverse jamais une fonction appelée par le C : `catch_unwind`, puis arrêt de la génération.
- Les données venant du cœur ne sont pas supposées justes : UTF-8 invalide, valeur d'énumération inconnue ou longueur nulle avec un pointeur nul ne provoquent ni panique ni comportement indéfini.
- `NaN` et `ENG_U64_UNKNOWN` deviennent `None`. Un compteur trop grand pour `u32` est plafonné.
- Un caractère NUL dans un message est remplacé par U+FFFD.

**Correspondance des erreurs.** `ENG_E_NOT_READY` ou chargement en cours : `NotReady`. `ENG_E_CONTEXT` : `ContextTooLong`, avec `prompt_tokens` et `context_max`. `ENG_E_CANCELLED` : `Finish` avec `Cancelled`. Le reste : `Internal`. Si le chargement échoue, le serveur reste ouvert, `/metrics` indique `error`, et le message complet va dans la console.

**Arrêt.** Ctrl+C, fermeture de la console et fin de session annulent la génération, arrêtent le serveur, puis détruisent le moteur, dans cet ordre. Un deuxième Ctrl+C quitte tout de suite. `eng_destroy` n'est jamais appelé pendant un autre appel.

**Une seule instance par fichier de configuration**, avec un mutex nommé dérivé du chemin. Sinon, message clair et code 2.

**Journal.** Sur la sortie d'erreur : heure, niveau, message. Jamais le texte d'une conversation ni la clé d'API.

## 5. Tests à livrer

Avec `testcore`, dont le comportement est choisi par le nom du modèle : réponse normale, lente, erreur de chaque type, UTF-8 invalide, valeurs inconnues, mauvaise version.
1. Tailles et décalages de toutes les structures.
2. Configuration : aller-retour, champ inconnu, valeurs limites, chemins relatifs, version future.
3. Chargement, progression, annulation du chargement, échec du chargement.
4. Génération complète, caractères sur plusieurs octets, arrêt par le client, panique dans le récepteur.
5. Mesures lues en continu par 4 threads pendant une génération.
6. Chaque erreur du cœur donne la bonne erreur du serveur.
7. `stop` avant, pendant et après une génération, appelé deux fois.
8. Les commandes, lancées comme de vrais processus, avec leurs codes de sortie.
