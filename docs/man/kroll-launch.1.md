# kroll-launch(1) - ouvre la fenêtre, et le serveur s'il ne tourne pas

## Synopsis

```
kroll-launch NOM SERVEUR INTERFACE
```

## Description

Destiné à un raccourci Windows. Les trois arguments sont obligatoires.

Si un serveur du même programme tourne déjà, la fenêtre s'y rattache, quel que soit son port local. Ce serveur n'est pas arrêté à la fermeture. Sinon, le serveur est démarré sans console, puis arrêté avec la fenêtre. Si la fenêtre est déjà ouverte, elle revient au premier plan.

## Arguments

*NOM*
: Nom de ce lancement. Le journal du serveur est `%LOCALAPPDATA%\KrollEngine\NOM.log`.

*SERVEUR*
: Ligne de commande du serveur, entre guillemets. `-` : ne jamais démarrer de serveur.

*INTERFACE*
: Ligne de commande de la fenêtre, entre guillemets. Le port de `http://127.0.0.1:PORT` est remplacé par celui du serveur trouvé.

## Code de sortie

`0`
: Fenêtre fermée, ou déjà ouverte.

`1`
: Le serveur ou la fenêtre n'a pas démarré.

`2`
: Arguments incorrects.

## Exemple

```
kroll-launch.exe kroll "kroll-engine.exe serve" "eng-ui.exe --url http://127.0.0.1:8080"
```

## Voir aussi

`kroll-engine`(1), `eng-ui`(1)
