# kroll-engine(1) - serveur d'inférence local de Kroll Engine

## Synopsis

```
kroll-engine init --model FICHIER [--config FICHIER]
kroll-engine check [--config FICHIER]
kroll-engine serve [--config FICHIER]
kroll-engine run [--config FICHIER] [--mode MODE] [--max-tokens N] [--temperature X] [--seed N]
```

## Description

Programme principal. Il lit la configuration, charge la DLL d'un moteur, puis répond en HTTP ou écrit une seule réponse dans la console. Il ne fait aucun calcul lui-même.

Une seule instance peut utiliser un fichier de configuration donné. Une seule réponse est écrite à la fois.

## Commandes

`init`
: Crée un fichier de configuration de version 1 pour le modèle donné. Refuse de remplacer un fichier existant.

`check`
: Lit la configuration et s'arrête. En version 1, vérifie aussi les fichiers du modèle et la DLL.

`serve`
: Charge le modèle et ouvre le serveur HTTP. Voir `kroll-http`(7). Ctrl+C l'arrête proprement ; un deuxième Ctrl+C l'arrête tout de suite.

`run`
: Lit une question sur l'entrée standard, écrit la réponse sur la sortie standard. La réflexion du modèle, puis les mesures en JSON, vont sur la sortie d'erreur.

## Options

`--config` *FICHIER*
: Configuration à utiliser. Par défaut : `config\engine.json` à côté du programme. Voir `engine.json`(5).

`--model` *FICHIER*
: Avec `init` seulement : premier fichier GGUF du modèle.

`--mode` *MODE*
: Avec `run` seulement : `exact`, `performance` ou `approx`. NemoChonk n'a que `exact`.

`--max-tokens` *N*
: Avec `run` seulement : longueur maximale de la réponse, au moins 1.

`--temperature` *X*
: Avec `run` seulement : de 0 à 2. Par défaut : 1.

`--seed` *N*
: Avec `run` seulement : graine du tirage.

## Environnement

`ENG_API_KEY`
: Clé demandée aux clients, dans l'en-tête `Authorization: Bearer`. Obligatoire si `listen` n'est pas une adresse locale.

`ENG_LAYER_LOG`, `ENG_RAM_SKIP`, `ENG_WAVES`, `ENG_VERBOSE`
: Essais et diagnostics du moteur DeepSeek : journal par couche dans le fichier donné, part des experts légers de la RAM sautée en mode rapide, limite du découpage des matrices, messages détaillés.

`NEMO_BY_8`, `NEMO_CARRIERS`, `NEMO_COPY`, `NEMO_BOTH`, `NEMO_DRAFT_EXACT`, `ROWS`
: Essais du moteur NemoChonk. Ne pas définir en usage normal.

## Charger et décharger

Le modèle reste en mémoire tant que `serve` tourne. Pour le charger dans une fenêtre réduite, depuis le dossier du programme :

```
Start-Process conhost.exe -ArgumentList "`"$PWD\kroll-engine.exe`" serve" -WindowStyle Minimized
```

Fermer cette fenêtre arrête le moteur. Si un serveur utilise déjà la même configuration, le nouveau s'arrête avec le code 2.

Pour savoir s'il est prêt (`ok`), en adaptant le port à la configuration :

```
(Invoke-RestMethod http://127.0.0.1:8080/health).status
```

`loading` ou une erreur veut dire que le moteur charge encore ou qu'il est arrêté.

Pour décharger, Ctrl+C dans la fenêtre du serveur est l'arrêt propre. La commande suivante arrête aussitôt tous les serveurs ouverts, quel que soit leur moteur, et coupe une réponse en cours :

```
taskkill /F /IM kroll-engine.exe
```

Le README donne de quoi créer deux icônes sur le Bureau pour ces actions.

## Code de sortie

`0`
: Tout s'est bien passé.

`1`
: Erreur : configuration, fichier, DLL ou génération. Le message est sur la sortie d'erreur.

`2`
: Une autre instance utilise déjà cette configuration.

`130`
: Arrêt demandé par Ctrl+C.

## Exemples

```
kroll-engine init --model C:\Models\NemoChonk\modele-00001-of-00002.gguf
kroll-engine check
kroll-engine serve
echo Bonjour | kroll-engine run --max-tokens 200
```

## Voir aussi

`engine.json`(5), `kroll-http`(7), `kroll-launch`(1), `eng-ui`(1), `eng_core`(3)
