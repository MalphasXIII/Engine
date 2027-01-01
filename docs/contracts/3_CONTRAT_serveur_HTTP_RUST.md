# Contrat de module : `server`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : Rust stable 1.101, édition 2024, cible `x86_64-pc-windows-msvc`. Doit passer `cargo build --release`, `cargo test` et `cargo clippy --all-targets -- -D warnings`. Dépendances autorisées, et aucune autre : `serde` (avec `derive`) et `serde_json`. `unsafe` seulement là où il est indispensable, avec un commentaire `// SAFETY:`.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Serveur HTTP/1.1 local, compatible avec l'API de type OpenAI, avec streaming des tokens. Il ne contient aucun calcul : il traduit des requêtes vers un trait `Engine`, dont la vraie implémentation sera branchée plus tard. HTTP écrit directement sur `std::net` et des threads, sans framework ni runtime asynchrone.

## 2. Fichiers

```
rust/server/Cargo.toml               (paquet : eng-server, bibliothèque eng_server)
rust/server/README.md
rust/server/src/lib.rs
rust/server/src/*.rs
rust/server/examples/mock.rs         (serveur de démonstration avec un moteur factice, annoncé comme tel)
rust/server/tests/*.rs
```

## 3. Interface figée

Tous ces éléments sont exportés à la racine de `eng_server`.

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

`start` renvoie une erreur `InvalidInput` si `addr` n'est pas une adresse de bouclage et que `api_key` est absent. `Debug` sur `ServerConfig` ne doit pas afficher la clé : écris-le à la main si besoin, le trait reste disponible.

## 4. Protocole HTTP

### `POST /v1/chat/completions`

Requête : le sous-ensemble suivant de l'API OpenAI.

| Champ | Type | Règle |
|---|---|---|
| `model` | chaîne | Obligatoire ; doit être l'id renvoyé par `/v1/models`, sinon 404 `model_not_found` |
| `messages` | tableau | Obligatoire, non vide. `role` : `system`, `user` ou `assistant`. `content` : chaîne, ou tableau d'éléments `{"type":"text","text":"..."}` à concaténer. Un message `assistant` peut porter `reasoning_content` |
| `stream` | booléen | Faux par défaut |
| `stream_options.include_usage` | booléen | Ajoute un dernier morceau avec `usage` et `choices: []` |
| `temperature` | 0 à 2 | 1.0 par défaut ; 0 = glouton |
| `top_p` | ]0, 1] | 1.0 par défaut |
| `max_tokens` ou `max_completion_tokens` | entier ≥ 1 | Absent = limite du moteur |
| `stop` | chaîne, ou tableau de 1 à 4 chaînes | Le texte d'arrêt n'est pas renvoyé |
| `seed` | entier u64 | Optionnel |
| `reasoning_effort` | entier 1 à 100, ou `"none"`, `"low"` (50), `"high"` (75), `"max"` (100) | `"none"` désactive la réflexion ; `"high"` par défaut |
| `x_mode` | `"exact"`, `"performance"`, `"approx"` | Extension : mode d'inférence. Absent = mode par défaut du moteur |

`tools`, `functions`, une image, ou `n` différent de 1 : 400 `unsupported_parameter`, avec le nom du champ. Les autres champs inconnus sont ignorés.

Réponse sans flux : objet `chat.completion` standard (`id`, `object`, `created`, `model`, `choices[0].message` avec `role`, `content` et `reasoning_content` si présent, `finish_reason` = `stop` ou `length`, `usage`).

Réponse en flux : `Content-Type: text/event-stream`. Chaque événement est `data: <chat.completion.chunk>\n\n`. Premier morceau : `delta: {"role":"assistant"}`. Ensuite `delta.reasoning_content` ou `delta.content`. Dernier morceau : `delta: {}` avec `finish_reason`, suivi du morceau `usage` s'il est demandé. Puis `data: [DONE]\n\n`. Une erreur pendant le flux est envoyée comme `data: {"error": {...}}`, puis la connexion se ferme sans `[DONE]`.

### Autres routes

- `GET /v1/models` : liste OpenAI avec un seul modèle.
- `GET /health` : 200 `{"status":"ok"}`, ou 503 `{"status":"loading"}`.
- `GET /metrics` : l'objet JSON des mesures, ci-dessous.

Erreurs : `{"error":{"message":"...","type":"invalid_request_error | server_error | rate_limit_error","param":null,"code":"..."}}`.

### Mesures

```json
{
  "state": "loading | idle | prefill | decode | error",
  "mode": "exact | performance | approx",
  "ttft_ms": 0.0, "prefill_tps": 0.0, "decode_tps": 0.0, "average_tps": 0.0,
  "vram_used": 0, "vram_total": 0, "ram_used": 0, "ram_total": 0,
  "ssd_read_bytes_per_s": 0.0,
  "experts_vram": 0, "experts_ram": 0, "experts_loaded_from_ssd": 0,
  "cache_hit_rate": 0.0, "speculative_accept_rate": 0.0, "skipped_weight": 0.0,
  "cpu_percent": 0.0, "gpu_percent": 0.0,
  "context_tokens": 0, "context_max": 0
}
```

Tailles en octets, taux entre 0 et 1, pourcentages entre 0 et 100. `ttft_ms`, `prefill_tps`, `decode_tps` et `average_tps` concernent la dernière génération. `null` signifie « non mesuré », jamais 0.

## 5. Règles de fonctionnement

- **Une seule génération à la fois.** Les autres attendent dans une file, dans l'ordre d'arrivée. File pleine : 429 `queue_full` avec `Retry-After`. Un client parti quitte la file. `/metrics`, `/health` et `/v1/models` répondent toujours sans attendre.
- **Annulation.** La déconnexion d'un client en flux arrête la génération : `sink` renvoie `Flow::Stop` au plus tard à l'événement suivant. Sans flux, détecter aussi la déconnexion pendant la génération.
- **Latence.** Chaque événement est envoyé immédiatement, avec `TCP_NODELAY`. Surcoût visé : moins de 100 µs par token, sans copie inutile. Un client lent ne doit pas faire grossir la mémoire sans limite : au-delà de 1 Mio en attente ou de `write_timeout`, la génération est annulée.
- **Textes d'arrêt.** Détectés même s'ils sont répartis sur plusieurs événements. Le texte qui peut être le début d'un arrêt est retenu, puis envoyé s'il n'en est pas un. Ils s'appliquent au contenu, pas à la réflexion. `finish_reason` vaut alors `stop`.
- **HTTP/1.1 robuste.** Connexions persistantes, `Content-Length` et `Transfer-Encoding: chunked` en entrée, `Expect: 100-continue`. Refuse les en-têtes de plus de 64 Kio (431), les corps trop grands (413), les longueurs contradictoires ou multiples (400), une méthode inconnue sur une route connue (405 avec `Allow`), une route inconnue (404), un JSON invalide (400), un type autre que `application/json` (415).
- **Sécurité locale.** L'en-tête `Host` doit être `localhost`, `127.0.0.1`, `[::1]` ou l'adresse d'écoute, avec le bon port, sinon 403 : protection contre le DNS rebinding. Une requête avec un `Origin` non autorisé reçoit 403. Les origines autorisées reçoivent les en-têtes CORS et une réponse au `OPTIONS` préliminaire. La clé est comparée en temps constant et n'apparaît jamais dans un journal.
- **Erreurs du moteur.** `ContextTooLong` : 400 `context_length_exceeded`. `NotReady` : 503. `Internal` : 500, avec un message générique pour le client. Une panique du moteur ne doit pas arrêter le serveur.
- Aucun contenu de conversation n'est écrit sur disque ni dans un journal.

## 6. Tests à livrer

Tests d'intégration avec un moteur factice, sur le port 0, avec un client écrit sur `TcpStream` :
1. Réponse simple et réponse en flux, comparées octet par octet pour le format des événements, avec accents et émojis.
2. Chaque champ et chaque erreur du tableau.
3. Requête envoyée octet par octet, corps en morceaux, plusieurs requêtes sur une connexion, deux requêtes envoyées d'un coup.
4. Texte d'arrêt coupé en deux, trois morceaux, et faux début.
5. Annulation par déconnexion pendant la file, pendant le flux et sans flux.
6. File : ordre respecté, 429, mesures disponibles pendant une génération.
7. Client qui ne lit plus : mémoire bornée et annulation.
8. `Host`, `Origin`, clé d'API, adresse non locale sans clé.
9. Panique du moteur, puis requête suivante réussie.
10. 10 000 requêtes aléatoirement malformées : aucune panique, le serveur répond encore ensuite.
11. `shutdown` pendant une génération.
