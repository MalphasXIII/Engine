# Contrat de module : `install`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : script PowerShell, compatible Windows PowerShell 5.1 et PowerShell 7. Aucun module externe. C'est la seule partie du projet qui a le droit d'être un script. Fichiers en UTF-8 avec BOM.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Un script unique, `kroll.ps1`, pour vérifier la machine, compiler le projet, installer le résultat, le lancer et tout retirer proprement. Il ne contient aucune logique du moteur.

## 2. Fichiers

```
install/kroll.ps1
install/README.md
install/tests/test_kroll.ps1         (sans module externe)
```

## 3. Interface figée

```
.\install\kroll.ps1 -Action Check|Build|Test|Install|Launch|Uninstall
    [-Root <dossier du projet>]            défaut : dossier parent du script
    [-InstallDir <dossier>]                défaut : <Root>\dist
    [-VulkanSdk <dossier>]                 défaut : $env:VULKAN_SDK
    [-RustHome <dossier>]                  défaut : <Root>\toolchain, sinon cargo du PATH
    [-ModelManifest <fichier>]             optionnel : contrôle la présence et la taille des fichiers du modèle
    [-Jobs <n>]                            défaut : nombre de cœurs physiques
    [-NoUi] [-Json] [-WhatIf]
```

Codes de sortie : 0 réussi, 1 échec, 2 mauvaise utilisation, 3 élément manquant.

Projet à compiler :
- C++ : `<Root>\CMakeLists.txt`, avec Ninja et MSVC x64, dans `<Root>\build\release`, en `Release`. Options `-DENG_VULKAN_SDK=<dossier>` et `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`.
- Rust : les paquets `rust\server`, `rust\host`, `rust\ui`, `rust\bench` et `rust\fetch`, chacun avec son `Cargo.toml`. Compilation avec `cargo build --release --locked --target-dir <Root>\build\cargo`.
- Un paquet absent est signalé et ignoré par `Build`, mais fait échouer `Install` s'il s'agit de `host`.

Fichiers installés dans `<InstallDir>` : `kroll-engine.exe`, `eng_core.dll`, `eng-ui.exe`, `eng-bench.exe`, `eng-fetch.exe`, le dossier `config`, et `install-manifest.json` avec la liste, la taille et l'empreinte SHA-256 de chaque fichier posé.

`Launch` démarre `kroll-engine.exe serve`, attend que `http://127.0.0.1:8080/health` réponde, puis ouvre `eng-ui.exe`. L'adresse est lue dans `config\engine.json`, champ `listen`. Une réponse 503 veut dire « en cours de chargement » : c'est un succès.

Manifeste du modèle : `{"version":1,"files":[{"name":"...","size":0,"directory":"...","copies":["..."]}]}`.

## 4. Comportement

- **`Check`** ne modifie rien. Il affiche, avec un état bon, absent ou à surveiller : version de Windows, processeur, RAM totale et libre, espace libre des disques utilisés, carte graphique et pilote, présence de `vulkan-1.dll`, Visual Studio Build Tools 2022 avec les outils C++ x64 (par `vswhere`), CMake et Ninja (ceux de Visual Studio conviennent), Rust, `glslc`, fichiers du modèle. Pour chaque élément absent : la page officielle où le trouver.
- **Ne télécharge et n'installe aucun outil.** Ne demande jamais les droits administrateur, ne touche ni au registre, ni au PATH permanent, ni à la politique d'exécution, ni aux exclusions de l'antivirus.
- L'environnement MSVC est chargé par `vcvars64.bat` dans un processus enfant, puis repris pour les seules commandes du script.
- **`Uninstall`** retire uniquement les fichiers du manifeste dont l'empreinte n'a pas changé. Un fichier modifié ou ajouté, la configuration et le modèle sont conservés et listés. Aucune suppression récursive d'un dossier.
- **`Install`** remplace les binaires de façon sûre : copie à côté, contrôle, puis remplacement. Refuse si le moteur installé tourne, sans l'arrêter lui-même. Une configuration existante n'est jamais remplacée.
- Tous les chemins acceptent les espaces, les accents, les crochets et l'apostrophe : `-LiteralPath` partout, arguments passés en tableau, jamais `Invoke-Expression`.
- Une commande native qui échoue arrête le script, avec la fin de sa sortie. Sortie complète dans `<Root>\build\logs`. Attention à Windows PowerShell 5.1, qui transforme la sortie d'erreur des programmes en erreurs.
- `-WhatIf` montre tout sans rien écrire. `-Json` donne un seul objet JSON sur la sortie standard.
- Messages en français.

## 5. Tests à livrer

`test_kroll.ps1` travaille dans un dossier temporaire avec de petits programmes factices, et renvoie 0 ou 1 :
1. Analyse des paramètres et codes de sortie.
2. Installation, réinstallation, configuration conservée.
3. Désinstallation avec un fichier modifié et un fichier ajouté : les deux restent.
4. Chemins avec espace, accent, crochets et apostrophe.
5. Commande native en échec : code et message corrects dans les deux versions de PowerShell.
6. `-WhatIf` ne change rien : comparer l'arborescence avant et après.
7. Manifeste d'installation abîmé, ou qui contient un chemin hors du dossier : refusé.
