# Serveur HTTP local

Depuis la racine de l’archive.

```powershell
cargo build --manifest-path rust/server/Cargo.toml --release
cargo test --manifest-path rust/server/Cargo.toml
cargo clippy --manifest-path rust/server/Cargo.toml --all-targets -- -D warnings
cargo run --manifest-path rust/server/Cargo.toml --example mock
```

Le serveur démarre sur la boucle locale par défaut. `Server::start` reçoit le moteur par `Arc<dyn Engine>`. Chaque connexion est traitée sur un thread borné par configuration. Un ticket FIFO protège l’unique génération active. Le serveur lit les métriques directement via `Engine::metrics`. Pour l’arrêt, le moteur doit appeler le callback et respecter `Flow::Stop`.

La sortie SSE utilise des écritures synchrones et le découpage HTTP/1.1 en morceaux. La détection d’une fermeture TCP pendant la génération ou dans la file surveille la socket en parallèle. Tant que la socket contient une autre requête pipelinée, les octets en attente peuvent masquer une fermeture jusqu’à la reprise de la lecture HTTP. Le débit réel, les clients très lents et les délais de fermeture sous Windows restent à mesurer.

Le serveur encadre les paniques du moteur. Si le processus installe un hook global de panique, celui-ci peut encore recevoir le contenu associé à la panique. Le moteur ne doit pas placer de texte de conversation ou de secret dans ce contenu. Le serveur ne journalise pas la requête.

## Accès par Tailscale

Facultatif, éteint par défaut. Dans `config\engine.json`, au premier niveau :

```json
"tailscale": { "port": 8080, "devices": ["100.100.0.5"] }
```

- Une deuxième écoute s'ouvre sur l'adresse Tailscale de ce PC, jamais sur le réseau local ni sur toutes les adresses. L'écoute locale (`listen`) ne change pas, et les deux partagent la même file.
- `devices` contient les adresses Tailscale des machines autorisées. Une autre machine est coupée sans réponse. Tailscale lie chaque adresse à la clé d'une machine : il n'y a donc pas de mot de passe à gérer. Si `ENG_API_KEY` est définie, elle est demandée aussi.
- Routes ouvertes : `/v1/chat/completions`, `/v1/models`, `/health`. Le reste est réservé à ce PC. Le nom de modèle demandé est accepté quel qu'il soit : le modèle chargé répond. Une page web (en-tête `Origin`) est toujours refusée.
- Si Tailscale est arrêté, le serveur marche en local et ouvre la deuxième écoute dès que Tailscale revient (contrôle toutes les 3 s).
- Une version du programme antérieure à ce réglage refuse le fichier qui le contient.

## Appels d'outils

Le format OpenAI (`tools`, `tool_calls`, messages `tool`) est accepté si `Engine::tools` rend vrai, refusé en 400 sinon. `tool_choice` : `auto` ou `none` ; `required`, un outil nommé et `parallel_tool_calls: false` sont refusés, car rien ne force le modèle. Les arguments sont transmis tels que le modèle les écrit, sans contrôle du JSON. Le format propre au modèle est dans `rust/tools/src/nemochonk.rs`, vérifié par des invites produites avec le modèle de conversation du fichier GGUF.

## Sondes

`GET /metrics` ajoute les sondes du contrat `MOTEURS.md` que le moteur possède (`Engine::probe`) : `probes`, `cycles`, `timeline`, et `loading` pendant un chargement. `timeline` n'est demandée au moteur qu'avec `?timeline=1`, sinon elle vaut `null`. Les champs que le moteur dit ne pas avoir (`lacks`) sont absents. `/metrics` reste réservé à ce PC.
