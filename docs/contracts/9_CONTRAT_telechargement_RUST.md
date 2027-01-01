# Contrat de module : `fetch`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : Rust stable 1.101, édition 2024, cible `x86_64-pc-windows-msvc`. Doit passer `cargo build --release`, `cargo test` et `cargo clippy --all-targets -- -D warnings`. Dépendances autorisées, et aucune autre : `windows` (crate officielle de Microsoft), `serde` (avec `derive`) et `serde_json`. `unsafe` seulement là où il est indispensable, avec un commentaire `// SAFETY:`.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Télécharger, vérifier et copier les fichiers du modèle, environ 225 Go en 7 fichiers. Il remplace des scripts provisoires. La connexion se coupe parfois après plusieurs Go : la reprise doit être parfaite, et un fichier non vérifié ne doit jamais passer pour bon.

## 2. Fichiers

```
rust/fetch/Cargo.toml                (paquet : eng-fetch, bibliothèque eng_fetch, exécutable eng-fetch.exe)
rust/fetch/README.md
rust/fetch/src/lib.rs, main.rs, *.rs
rust/fetch/tests/*.rs                (avec un serveur HTTP local écrit pour les tests)
```

HTTP et TLS passent par WinHTTP, donc par les certificats de Windows. SHA-256 passe par CNG (`bcrypt`). N'écris pas de cryptographie.

## 3. Interface figée

### Commandes

- `eng-fetch get --manifest <fichier> [--only <nom>]... [--connections 4] [--json]`
- `eng-fetch verify --manifest <fichier> [--only <nom>]... [--json]`
- `eng-fetch copy --manifest <fichier> [--only <nom>]... [--json]`
- `eng-fetch plan --manifest <fichier>` : affiche ce qui serait fait et la place nécessaire, sans rien écrire.

Codes de sortie : 0 tout est bon, 1 au moins un échec, 2 mauvaise utilisation, 3 place insuffisante, 130 interrompu.

### Manifeste

```json
{
  "version": 1,
  "min_free_bytes": 32212254720,
  "files": [
    {
      "name": "model-00001-of-00005.gguf",
      "url": "https://huggingface.co/<dépôt>/resolve/<révision>/model-00001-of-00005.gguf",
      "size": 5779749,
      "sha256": "64 caractères hexadécimaux",
      "directory": "D:\\Models",
      "copies": ["C:\\Models"]
    },
    {
      "name": "extrait.bin",
      "url": "https://huggingface.co/<dépôt>/resolve/<révision>/gros-fichier.gguf",
      "size": 3000,
      "sha256": null,
      "ranges": [{"offset": 4096, "size": 1000}, {"offset": 90000, "size": 2000}],
      "directory": "D:\\extraits",
      "copies": []
    }
  ]
}
```

Avec `ranges`, seules ces parties sont téléchargées et écrites à la suite ; `size` est leur somme. Sans empreinte connue, le programme calcule et affiche l'empreinte, et annonce le fichier comme « non vérifié ».

### Progression `--json`

Un objet par ligne sur la sortie standard : `{"event":"start|progress|retry|verify|done|error","file":"...","bytes":0,"total":0,"bytes_per_s":0.0,"message":null}`. `progress` au plus deux fois par seconde.

## 4. Comportement

- **Noms sûrs.** `name` est un simple nom de fichier : ni séparateur, ni `..`, ni nom réservé de Windows, ni flux `:`. Manifeste invalide : rien n'est écrit.
- **Écriture.** Dans `<nom>.part`, avec un journal `<nom>.part.json` des segments terminés. Le journal n'annonce un segment qu'après l'écriture réelle sur disque. Le fichier prend son vrai nom seulement après la vérification complète de l'empreinte.
- **Reprise.** Après une coupure du réseau, du programme ou du courant. Un journal absent, abîmé ou d'un autre fichier : repartir proprement. Un `.part` sans journal, laissé par un autre outil, est considéré comme un début continu et contrôlé par l'empreinte finale.
- **Empreinte fausse.** Le fichier reste en `.part`, l'erreur est claire, et une nouvelle exécution le reprend de zéro.
- **Fichier final déjà présent.** `get` le garde si sa taille est bonne, avec l'indication « présent, non revérifié ». `verify` relit tout.
- **Connexions.** Plusieurs segments en parallèle pour un fichier, un seul fichier à la fois par disque. Écritures groupées, pour ne pas faire travailler un disque dur dans tous les sens. Un serveur qui ignore `Range` (réponse 200) : une seule connexion, sans jamais mélanger les données. Contrôle de `Content-Range` et de la taille totale annoncée.
- **Erreurs.** Nouvel essai avec attente croissante et part aléatoire pour les coupures, 408, 429 (en respectant `Retry-After`) et 5xx. Une connexion qui ne donne rien pendant 60 s est coupée. 401, 403 et 404 : arrêt avec un message utile, sauf si l'adresse de redirection a expiré, auquel cas elle est redemandée.
- **Redirections.** Traitées à la main, 10 au plus, HTTPS obligatoire, sauf vers une adresse locale pour les tests. Le jeton `HF_TOKEN`, optionnel, vient de l'environnement. Il n'est envoyé qu'à `huggingface.co`, jamais à une autre adresse, et n'apparaît jamais dans un message.
- **Agent.** `User-Agent: eng-fetch/<version>`, sans aucune donnée personnelle.
- **Copie.** Relit la source, calcule son empreinte pendant la copie, puis relit la copie sans le cache de Windows et la vérifie. Même règle du `.part`. La source n'est jamais modifiée ni supprimée.
- **Place.** Vérifiée avant et pendant : il doit toujours rester `min_free_bytes` sur chaque disque.
- **Ctrl+C.** Journal enregistré, arrêt en moins de 3 secondes, code 130.

## 5. Performance

La vitesse doit être limitée par la connexion ou le disque. Mémoire sous 200 Mo. Au plus une copie des données entre WinHTTP et le disque. Empreinte calculée pendant la relecture, avec un thread qui lit et un autre qui calcule.

## 6. Tests à livrer

Avec un serveur local qui sait couper, ralentir, mentir et rediriger :
1. Téléchargement simple et par segments, fichier vide, taille non multiple du segment.
2. Coupure à des positions aléatoires, 500 fois, avec redémarrage du programme : résultat toujours exact.
3. Processus tué pendant l'écriture, puis reprise.
4. Serveur sans `Range`, mauvais `Content-Range`, taille différente, données corrompues.
5. 429 avec `Retry-After`, 503, 404, adresse redirigée expirée.
6. Le jeton n'est pas transmis après une redirection vers un autre hôte.
7. Extraits par `ranges`, dans le désordre et adjacents.
8. Copie corrompue détectée, place insuffisante simulée.
9. Noms dangereux et manifestes invalides refusés.
