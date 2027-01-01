# Éléments de tiers

Le code de Kroll Engine est sous licence MIT (voir [LICENSE](LICENSE)). Les éléments ci-dessous viennent d'ailleurs et gardent leur propre licence.

## Inclus dans ce dépôt

| Élément | Fichiers | Origine et licence |
|---|---|---|
| Tables fixes des formats GGUF (IQ1, IQ2, IQ4) | `engines/*/src/quant/src/codebooks_ggml.cpp` | [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), MIT, « Copyright (c) 2023-2026 The ggml authors ». Le texte complet est en tête du fichier |
| Valeurs de contrôle du décodage | `engines/*/src/quant/tests/fixtures_ggml.inc` | Produites par le code de ggml, même origine |
| Exemples de découpage du texte | `engines/*/src/tok/tests/data/ref_cases.txt` | Produits avec le vocabulaire de [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), MIT |
| Consigne des appels d'outils DSML | `rust/tools/src/instructions.txt` | Format de conversation de DeepSeek-V4.1-Flash, modèle publié sous MIT |
| Invites de contrôle de NemoChonk | `rust/tools/tests/nemochonk.json` | Produites avec le modèle de conversation du fichier GGUF de [NemoChonk](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Réponses servant à comparer les brouillons | `engines/nemochonk/src/nemo/bench/answers.*` | Écrites par NemoChonk |
| Classes de caractères | `engines/*/src/tok/src/unicode_table.inc` | Calculées depuis Unicode 15.0.0, [licence Unicode](https://www.unicode.org/license.txt) |

Les bibliothèques Rust (`serde_json`, `windows`, etc.) sont listées dans les fichiers `Cargo.lock`. Cargo les télécharge à la compilation ; elles ne sont pas copiées ici. Le SDK Vulkan est nécessaire à la compilation et n'est pas inclus.

## Modèles : non inclus

Aucun poids n'est distribué ici. Chaque modèle se télécharge chez son auteur, sous sa licence. **Lisez-la avant tout usage.**

| Modèle | Auteur | Licence annoncée |
|---|---|---|
| [NemoChonk Nano 95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Mistral AI | `mistral-5-ecosystem-open-weight-license` (ce n'est pas MIT) |
| [Version GGUF utilisée](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF) | LM Studio Community | « other », suit le modèle |
| [DFlash 2 en service](https://huggingface.co/RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2) | RedHatAI | non annoncée dans les étiquettes de la page ; à vérifier |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | DeepSeek | MIT |
| [Version GSQ-RCO, avec DSpark et Engram](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | ISTA DASLab | MIT |

Autres brouillons DFlash 2 mesurés : tlwu, andginja, TensorFold, ARRANCORE (SWIM), sh0wie et DominicVonk.

## Méthodes et références

- **CASPEeR** (sortie en deux temps) est une méthode de G. Biesse : [article et données](https://github.com/MalphasXIII/CASPEeR).
- **DFlash 2** et **DSpark** sont des méthodes de tiers. Le code qui les exécute ici est écrit pour ce projet.
- **llama.cpp** a servi à vérifier les résultats. Il n'est pas intégré au moteur.

## Écriture du code

Projet conçu et dirigé par G. Biesse (Kroll). Le code a été écrit avec Claude (Anthropic). Plusieurs modules ont été écrits par ChatGPT (OpenAI) à partir des contrats de [docs/contracts](docs/contracts), puis relus, compilés, corrigés et testés. Leur liste est dans [docs/historique/ROADMAP.md](docs/historique/ROADMAP.md).
