# kroll-launch(1) - ouvre la fenêtre, charge et décharge le moteur

## Synopsis

```
kroll-launch NOM SERVEUR INTERFACE
kroll-launch charger [muet]
kroll-launch decharger [muet]
```

## Description

La première forme ouvre la fenêtre. Ses trois arguments sont obligatoires. Les deux autres sont les commandes des boutons de la fenêtre.

Si un serveur du même programme tourne déjà, la fenêtre s'y rattache, quel que soit son port local. Ce serveur n'est pas arrêté à la fermeture. Sinon, le serveur est démarré sans console, puis arrêté avec la fenêtre. Si la fenêtre est déjà ouverte, elle revient au premier plan.

## Arguments

*NOM*
: Nom de ce lancement. Le journal du serveur est `%LOCALAPPDATA%\KrollEngine\NOM.log`.

*SERVEUR*
: Ligne de commande du serveur, entre guillemets. `-` : ne jamais démarrer de serveur.

*INTERFACE*
: Ligne de commande de la fenêtre, entre guillemets. Le port de `http://127.0.0.1:PORT` est remplacé par celui du serveur trouvé.

## Commandes

`charger`
: Démarre le serveur nommé dans `moteur.txt`. Il survit à la fenêtre. Ne fait rien s'il tourne déjà, et refuse si un autre serveur du même nom tourne. Journal : `%LOCALAPPDATA%\KrollEngine\serveur.log`.

`decharger`
: Arrête ce serveur et libère sa mémoire : Ctrl+C d'abord, puis arrêt forcé après 20 secondes. Demande confirmation si le moteur travaille. Seul le programme nommé dans `moteur.txt` est arrêté, jamais un autre moteur du même nom.

`muet`
: N'affiche rien et ne demande rien. Une réponse en cours est alors coupée sans avertissement.

## Fichiers

`moteur.txt`
: À côté de `kroll-launch.exe`. Commande du serveur, sur la première ligne. Voir `eng-ui`(1).

## Code de sortie

`0`
: Fenêtre fermée ou déjà ouverte ; commande faite, inutile ou annulée.

`1`
: Le serveur ou la fenêtre n'a pas démarré, ou le moteur n'a pas pu être arrêté.

`2`
: Arguments incorrects.

## Exemple

```
kroll-launch.exe kroll "kroll-engine.exe serve" "eng-ui.exe --url http://127.0.0.1:8080"
kroll-launch.exe charger
kroll-launch.exe decharger muet
```

## Voir aussi

`kroll-engine`(1), `eng-ui`(1)
