# Programme principal

```powershell
cargo test --manifest-path rust/host/Cargo.toml
cargo clippy --manifest-path rust/host/Cargo.toml --all-targets -- -D warnings
cargo build --manifest-path rust/host/Cargo.toml --release
```

Placer la DLL réelle `eng_core.dll` à côté de `kroll-engine.exe`. Le dossier `testcore` fournit une DLL factice pour les essais de liaison. Construire ce dossier avec Cargo, puis utiliser une copie de la DLL à côté d’un exécutable de test. Le modèle factice peut être un fichier vide. Son nom détermine les modes `slow`, `load-error`, `bad-utf8` ou `error-N`.

```powershell
kroll-engine init --model .\modele.gguf
kroll-engine check
kroll-engine serve
```

Le chargement est réalisé sur un thread de travail. Un verrou en lecture protège la durée de vie du pointeur sans bloquer la lecture des métriques pendant la génération. L’arrêt publie d’abord une demande d’annulation. Le verrou exclusif protège la destruction. La configuration de la DLL est lue avec la recherche restreinte de LoadLibraryExW. Le module reste chargé jusqu’à la fin du processus.

La vraie DLL de calcul doit être fournie par le projet parent. Les contrôles d’ABI couvrent la taille et certains décalages sur x64. La gestion de fermeture de session et la liaison à la vraie DLL restent à vérifier sous Windows.

Pour lancer le test d’intégration de la DLL factice, utiliser la même architecture que l’hôte.

```powershell
cargo build --manifest-path rust/host/testcore/Cargo.toml
$env:ENG_TESTCORE_DLL = (Resolve-Path rust/host/testcore/target/debug/eng_core.dll).Path
cargo test --manifest-path rust/host/Cargo.toml --test dll -- --ignored
```
