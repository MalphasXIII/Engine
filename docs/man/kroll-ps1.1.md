# kroll-ps1(1) - compile, teste, installe et lance Kroll Engine

## Synopsis

```
install\kroll.ps1 -Action Check|Build|Test|Install|Launch|Uninstall [-Engine MOTEUR] [options]
```

## Description

Script PowerShell pour Windows 11. Il travaille dans le dossier du dépôt et ne modifie ni le PATH ni le registre.

## Actions

`Check`
: Montre le matériel et les outils présents ou absents.

`Build`
: Compile la DLL du moteur choisi et les programmes Rust.

`Test`
: Compile, puis lance les tests C++ et Rust.

`Install`
: Copie les programmes dans le dossier d'installation et contrôle chaque copie. Une configuration existante est conservée.

`Launch`
: Démarre le serveur installé, attend sa réponse, puis ouvre la fenêtre.

`Uninstall`
: Retire les programmes installés et inchangés. Le modèle, la configuration et les fichiers modifiés restent.

## Options

`-Engine` *MOTEUR*
: `nemochonk` (par défaut) ou `deepseek`. La DLL est installée sous le nom `eng_core.dll`.

`-InstallDir` *DOSSIER*
: Par défaut : `dist`.

`-VulkanSdk` *DOSSIER*
: SDK Vulkan. Par défaut : la variable `VULKAN_SDK`.

`-RustHome` *DOSSIER*
: Outils Rust locaux. Par défaut : `toolchain`, puis le PATH.

`-ModelManifest` *FICHIER*
: Liste des fichiers du modèle, à contrôler aussi. Voir `model-manifest`(5).

`-Jobs` *N*
: Compilations en parallèle. 0 : un par cœur.

`-Root` *DOSSIER*
: Racine du dépôt, si ce n'est pas le dossier parent du script.

`-NoUi`
: Avec `Launch` : sans la fenêtre.

`-Json`
: Bilan en JSON.

`-WhatIf`
: Montre l'action sans la faire.

## Code de sortie

`0`
: Réussite.

`1`
: Échec d'une étape.

`2`
: Argument ou configuration invalide.

`3`
: Outil ou fichier manquant.

## Voir aussi

`kroll-engine`(1), `engine.json`(5)
