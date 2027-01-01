# Interface Win32

Depuis la racine de l’archive, avec Rust 1.101 et la chaîne MSVC.

```powershell
cargo build --manifest-path rust/ui/Cargo.toml --release --bin eng-ui
cargo test --manifest-path rust/ui/Cargo.toml
cargo clippy --manifest-path rust/ui/Cargo.toml --all-targets -- -D warnings
cargo run --manifest-path rust/ui/Cargo.toml --bin mock_server
```

Dans un autre terminal.

```powershell
cargo run --manifest-path rust/ui/Cargo.toml --bin eng-ui -- --url http://127.0.0.1:8080 --data-dir .\essai-ui
```

La fenêtre dessine elle-même sa barre de titre, ses pages et ses mesures avec Direct2D et DirectWrite, en noir et or ou en clair. Seules la recherche, la saisie et le changement de titre utilisent les contrôles d’édition de Windows. Rien n’est redessiné quand rien ne change.

- **Discussion** (Ctrl+1) : les conversations par jour à gauche, la réponse au centre, les mesures à droite.
- **Live** (Ctrl+2) : écriture, lecture, cycles, mémoire et activité, sur 1, 5 ou 15 minutes.
- **Modèles** (Ctrl+3) : le modèle en mémoire, son dossier, et le bouton pour en charger un autre.
- **Réglages** (Ctrl+4).

Le code est dans `src/native.rs` (fenêtre, discussion, réglages), `src/native/live.rs` (mesures), `src/paint.rs` (couleurs, formes, mise en page du texte) et `src/strings.rs` (tous les textes).

## Ce que le serveur peut fournir en plus

La fenêtre ne suppose rien du modèle : noms, modes, nombre de couches et mesures viennent du moteur. Une clé absente de `/metrics` s’affiche « indisponible », une clé à `null` s’affiche « – ». Tous ces champs sont facultatifs. Un élément de `timeline` ou de `loading` peut donner son nom avec `name`.

- `GET /metrics` : `"cycles":[{"n":1574,"ms":97.2,"rows":4,"kept":3}]`, les derniers cycles avec leur numéro, leur durée, les positions vérifiées et les tokens gardés.
- `GET /metrics` : `"timeline"`, le travail et l'attente pendant un cycle, découpé en tranches égales : `ms`, `tracks` (`cpu`, `gpu`, `vram`, `ram`, `pcie_down`, `pcie_up`, avec `load`, `computed` et `busy`) et `steps` (avec `ms` et `busy`). `busy` donne la part de travail de chaque tranche, entre 0 et 1. La fenêtre en fait la moyenne sur 2 secondes. Le champ vaut `null` tant que rien n’est mesuré ; s’il est présent, la fenêtre demande `/metrics?timeline=1` tant que la page Live est ouverte, et seulement alors.
- `GET /metrics` pendant un chargement : `"loading":{"model":"<id>","items":[{"id":"layer","n":12,"done":310000000,"total":587000000}]}`, en octets, avec tous les éléments dès le début. `done` ne recule pas. Les barres suivent ces nombres et ne les devancent jamais.
- `GET /v1/models` : tous les modèles, chargés ou non, et pour chacun `x_name` (nom affiché), `x_modes` (modes proposés), `x_loaded`, `x_path`, `x_found` et `x_bytes`.
- `POST /x/models/load` avec `{"model":"<id>"}` : répond 202, puis `/metrics` donne l’état `loading` pendant le chargement.
- `POST /x/models/path` avec `{"model":"<id>","path":"<dossier>"}` : 200, ou 400 avec la raison dans `error.message`.

## Lancement

`tools/launch/launch.cpp` ouvre la fenêtre. S’il trouve un serveur du même programme déjà lancé, il s’y rattache, quel que soit son port local, et ne l’arrête pas en fermant : Hermes peut s’en servir. Sinon il lance le sien et l’arrête avec la fenêtre. Avec `-` à la place du serveur, il n’en lance jamais. Si la fenêtre est déjà ouverte, il la ramène devant.

```
cl /utf-8 /std:c++20 /O2 /MT /W4 /EHsc /DUNICODE /D_UNICODE launch.cpp /Fe:kroll-launch.exe user32.lib shell32.lib iphlpapi.lib winhttp.lib
```

`kroll-launch.exe charger` et `kroll-launch.exe decharger` chargent et déchargent le moteur. La commande du serveur est la première ligne de `moteur.txt`, à côté du programme. Le serveur ainsi lancé survit à la fenêtre. Avec ces deux fichiers à côté de `eng-ui.exe`, la fenêtre montre les boutons « Charger » et « Décharger » ; décharger demande confirmation si le moteur travaille. Seul le programme nommé dans `moteur.txt` est arrêté, jamais un autre moteur du même nom.

## Essais manuels

1. Démarrer le serveur factice et l’interface. Créer une conversation. Saisir « été 🌞 », essayer une touche morte ou un IME, puis Maj+Entrée et Entrée.
2. Sélectionner une partie de la réponse au clavier puis à la souris. Copier avec Ctrl+C et coller dans le Bloc-notes. Vérifier les accents et l’émoji.
3. Déplacer la fenêtre entre deux moniteurs de DPI différents. Vérifier la lisibilité et la navigation au clavier. Répéter en contraste élevé et en bureau à distance.
4. Envoyer `/long`. Remonter pendant la réponse, revenir en bas, puis essayer Échap, la régénération et le changement de conversation.
5. Ouvrir le Gestionnaire des tâches après la génération et observer CPU, mémoire et GPU pendant une minute. Fermer puis relancer le serveur factice et vérifier que l’interface reste utilisable et reprend les mesures.
