# eng-bench(1) - mesure la vitesse et la qualité d'un serveur

## Synopsis

```
eng-bench run --suite FICHIER --out DOSSIER [--url ADRESSE] [--mode MODE] [--label TEXTE] [--repeat N]
eng-bench compare RAPPORT RAPPORT [--fail-if-slower POURCENT]
eng-bench report RAPPORT...
```

## Description

Pose les questions d'une suite à un serveur et enregistre `report.json`. Les suites `speed.json` et `quality.json` sont dans `rust/bench/suites`. Les passages d'échauffement sont enregistrés, mais ne comptent pas dans les médianes.

`compare` signale un écart quand il dépasse deux fois la somme des écarts absolus médians. C'est une règle descriptive, pas un test statistique.

## Options

`--suite` *FICHIER*
: Suite à jouer.

`--out` *DOSSIER*
: Dossier du rapport.

`--url` *ADRESSE*
: Serveur. Par défaut : `http://127.0.0.1:8080`.

`--mode` *MODE*
: `exact` (par défaut), `performance` ou `approx`.

`--label` *TEXTE*
: Nom donné au rapport.

`--repeat` *N*
: Nombre de passages, à la place de celui de la suite.

`--fail-if-slower` *POURCENT*
: Avec `compare` : échoue si le deuxième rapport est plus lent de plus de ce pourcentage.

## Environnement

`ENG_API_KEY`
: Clé envoyée au serveur.

## Code de sortie

`0`
: Réussite.

`1`
: Erreur, réponse manquante ou comparaison non acceptée.

`2`
: Arguments incorrects.

## Voir aussi

`kroll-engine`(1), `nemo-tools`(1), `deepseek-tools`(1)
