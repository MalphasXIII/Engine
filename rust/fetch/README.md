# Téléchargement et vérification

```powershell
cargo test --manifest-path rust/fetch/Cargo.toml
cargo build --manifest-path rust/fetch/Cargo.toml --release
eng-fetch plan --manifest .\model.json
eng-fetch get --manifest .\model.json --connections 4 --json
eng-fetch verify --manifest .\model.json
eng-fetch copy --manifest .\model.json
```

Sous Windows, le réseau utilise WinHTTP et SHA-256 est calculé par CNG. Les segments de 8 Mio sont demandés en parallèle par lots bornés, puis écrits dans l’ordre logique. Le journal est remplacé seulement après synchronisation des données. Une empreinte incorrecte marque le journal pour forcer le redémarrage à zéro. Un fichier sans empreinte connue reste en .part, avec son empreinte calculée.

Le code contrôle les longueurs et les intervalles serveur. Les redirections sont explicites, et HF_TOKEN est limité à l’origine HTTPS huggingface.co:443. Le téléchargement de secours par réponse 200 nécessite une ressource entière. La copie est relue avec un tampon aligné et FILE_FLAG_NO_BUFFERING. Cette option suppose un stockage acceptant les lectures alignées de 4 Kio et doit être vérifiée pour le volume cible. Les dates HTTP de Retry-After et les campagnes d’interruption Windows restent à compléter.
