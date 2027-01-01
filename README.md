# Kroll Engine

**Faire tourner sur un seul PC des modèles à experts bien plus gros que la mémoire de la carte graphique.**

[English](README.en.md) · [Description complète](docs/DESCRIPTION.md) · [Manuel](docs/man/README.md) · [Documentation](docs/README.md) · [Citer](#citer-ce-projet)

Kroll Engine est un moteur d'inférence écrit en C++20 et en Rust, avec des calculs en Vulkan sur la carte et en AVX2 / AVX-512 sur le processeur. Il n'embarque aucun autre moteur et n'utilise ni CUDA ni HIP. Il sert une réponse à la fois et vise la vitesse d'écriture.

![Fenêtre de Kroll Engine, page Discussion](docs/images/discussion.png)

*Fenêtre avec des données de démonstration : les vitesses affichées ici ne sont pas des mesures.*

## Deux moteurs séparés

| | NemoChonk | DeepSeek |
|---|---|---|
| Modèle | NemoChonk Nano 95B-A7B, 55,2 Go | DeepSeek-V4.1-Flash, 103,8 Go et une table de 110,6 Go |
| État | **Utilisé au quotidien** | **Développement arrêté** le 31 décembre 2026 : sous l'objectif de 20 tokens/s |
| Experts placés dans | VRAM et RAM | VRAM, RAM et SSD |
| Brouillon | DFlash 2 | DSpark |
| Écriture mesurée | environ 30 tokens/s en usage réel, 35 à 43 en banc | 16 à 16,5 tokens/s en mode rapide, 7 à 9 en mode exact |
| Lecture mesurée | 182 tokens/s sur 256 tokens, 643 sur 4 096 | 8 tokens par passe au plus |

Mesures faites sur une seule machine : Xeon W-2123 (4 cœurs, AVX-512), 64 Go de RAM, Radeon RX 7600 XT 16 Go, Windows 11. **C'est la seule configuration essayée.** Toutes les vitesses et la méthode sont dans la [description complète](docs/DESCRIPTION.md#9-toutes-les-vitesses).

## Comment ça marche

1. Les parties toujours utilisées du modèle restent sur la carte.
2. Les experts les plus demandés du moment y sont aussi, et ce choix suit la conversation.
3. Le processeur calcule les autres experts là où ils sont, en RAM, pendant que la carte travaille.
4. Un petit modèle brouillon propose plusieurs tokens, vérifiés en une seule passe. La règle d'acceptation conserve la loi du grand modèle.
5. Pour NemoChonk, la sortie est calculée en deux temps avec [CASPEeR](https://github.com/MalphasXIII/CASPEeR) : un tri rapide à 2 bits, puis un recalcul avec les vrais poids.

![Un cycle réel de NemoChonk : travail de la carte, du processeur et des mémoires](docs/images/nemochonk-cycle.png)

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| [`engines/nemochonk`](engines/nemochonk) | Moteur NemoChonk : C++, shaders, tests, outils. Le cœur est dans `src/nemo` |
| [`engines/deepseek`](engines/deepseek) | Moteur DeepSeek : C++, shaders, tests, outils |
| [`rust`](rust) | Programme principal, serveur HTTP, fenêtre, appels d'outils, banc de mesure, téléchargement |
| [`install`](install) | Compilation et installation par PowerShell |
| [`tools`](tools) | Lanceur, mesures du matériel, lecture des en-têtes GGUF |
| [`docs`](docs), [`man`](man) | Documentation et pages de manuel |

Chaque moteur a **sa propre copie** des modules communs : une modification faite pour l'un n'atteint jamais l'autre. La copie de `engines/nemochonk` contient donc aussi les modules DeepSeek dont elle est partie.

## Compiler

Il faut Windows 11, Visual Studio Build Tools 2022 (C++), CMake 3.28 ou plus, Ninja, Rust 1.101 et le SDK Vulkan 1.4.

```powershell
$env:VULKAN_SDK = "C:\VulkanSDK\1.4.370.0"
.\install\kroll.ps1 -Action Check
.\install\kroll.ps1 -Action Build -Engine nemochonk
.\install\kroll.ps1 -Action Install -Engine nemochonk
```

Les programmes arrivent dans `dist`. Pour le moteur DeepSeek : `-Engine deepseek`. Détails : [kroll-ps1(1)](docs/man/kroll-ps1.1.md).

## Lancer

Les modèles ne sont pas fournis. Liens et licences : [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

```powershell
.\dist\kroll-engine.exe init --model C:\Models\NemoChonk\modele-00001-of-00002.gguf
```

Dans `dist\config\engine.json`, indiquer le brouillon (`draft`) et, pour NemoChonk, `"default_mode": "exact"`. Exemple complet : [engine.json(5)](docs/man/engine.json.5.md). Puis :

```powershell
.\install\kroll.ps1 -Action Launch
```

Le serveur accepte le format OpenAI sur `http://127.0.0.1:8080/v1/chat/completions`. Avec NemoChonk, il accepte aussi les appels d'outils. Voir [kroll-http(7)](docs/man/kroll-http.7.md).

## Charger et décharger le moteur

Le modèle occupe la mémoire tant que le serveur tourne. La fenêtre a deux boutons pour cela :

- **Charger** : sur la page Discussion quand le moteur est éteint, et dans Modèles. Une animation suit le chargement, couche par couche.
- **Décharger** : à côté du modèle chargé, en bas à gauche, et dans Modèles. Il libère la RAM et la mémoire de la carte. Si le moteur est en train de répondre, la fenêtre demande confirmation, car **la réponse sera coupée**.

Fermer la fenêtre ne décharge pas un moteur chargé par ce bouton.

Les boutons n'apparaissent que si `kroll-launch.exe` et `moteur.txt` sont **à côté de `eng-ui.exe`**. La première ligne de `moteur.txt` est la commande du serveur. L'installateur ne les crée pas encore. Après l'installation, depuis le dossier du dépôt, dans « Developer PowerShell for VS 2022 » :

```powershell
cl /utf-8 /std:c++20 /O2 /MT /W4 /EHsc /DUNICODE /D_UNICODE tools\launch\launch.cpp /Fo:build\ /Fe:dist\kroll-launch.exe user32.lib shell32.lib iphlpapi.lib winhttp.lib
"`"$((Resolve-Path .\dist\kroll-engine.exe).Path)`" serve" | Set-Content .\dist\moteur.txt -Encoding utf8
```

Ouvrir ensuite `dist\eng-ui.exe`. Essai avec le vrai NemoChonk sur la machine de mesure : déchargé en 7 s, rechargé en 58 s. Détails : [eng-ui(1)](docs/man/eng-ui.1.md) et [kroll-launch(1)](docs/man/kroll-launch.1.md).

## Ce qui est vérifié, et ce qui ne l'est pas

- Le moteur NemoChonk et le serveur ont servi de vraies conversations. La version en service précède d'un commit celle publiée ici ; l'ajout est un réglage de mesure, éteint par défaut.
- L'application avec **deux moteurs au choix** (configuration version 2) n'a été testée qu'avec un moteur factice.
- Le moteur DeepSeek publié contient un petit ajout (`eng_probe`) à la dernière version testée. Sa DLL complète n'a pas été recompilée depuis.
- Ce dépôt réunit quatre copies de travail. **L'ensemble n'a pas encore été recompilé sous cette forme.** Les sources des moteurs sont identiques à leurs copies d'origine, à un commentaire près ; le script d'installation a été adapté au nouveau rangement, et seuls ses propres tests ont été relancés.
- Limites connues : [description, partie 11](docs/DESCRIPTION.md#11-limites-connues-et-suite-prévue).

## Citer ce projet

Si vous utilisez ce moteur, son code ou ses mesures, **merci de le citer** :

> G. Biesse (2027). *Kroll Engine: inference of large mixture-of-experts models on one PC, with a Xeon and Vulkan*. https://github.com/MalphasXIII/Engine

```bibtex
@software{biesse_kroll_engine_2027,
  author = {Biesse, G.},
  title  = {Kroll Engine: inference of large mixture-of-experts models on one PC, with a Xeon and Vulkan},
  year   = {2027},
  url    = {https://github.com/MalphasXIII/Engine}
}
```

GitHub propose aussi la citation par le bouton « Cite this repository », grâce à [CITATION.cff](CITATION.cff). Pour la sortie en deux temps, citez aussi [CASPEeR](https://github.com/MalphasXIII/CASPEeR).

## Licence

[MIT](LICENSE). La licence impose de garder la notice de copyright. La citation dans un article ou un projet est une demande, pas une condition. Les éléments de tiers et les modèles ont leurs propres licences : [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
