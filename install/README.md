# Installation Windows

```powershell
.\install\kroll.ps1 -Action Check
.\install\kroll.ps1 -Action Build
.\install\kroll.ps1 -Action Test
.\install\kroll.ps1 -Action Install
.\install\kroll.ps1 -Action Launch
.\install\kroll.ps1 -Action Uninstall -WhatIf
.\install\tests\test_kroll.ps1
```

Le script importe l’environnement de compilation dans son propre processus et le restaure après la compilation. Les commandes conservent leurs journaux dans build\logs. Pour un bilan exploitable sans messages intermédiaires, utiliser -Json. Le mode -WhatIf des actions modifiant l’état produit un aperçu sans créer de fichier.

`-Engine nemochonk` (par défaut) ou `-Engine deepseek` choisit le moteur : ses sources sont dans `engines\<moteur>`, sa compilation dans `build\<moteur>`. La DLL obtenue est installée sous le nom `eng_core.dll`. L’installateur contrôle tous les binaires requis avant toute copie. La réinstallation conserve les fichiers de configuration existants. La désinstallation valide le manifeste avant de retirer uniquement les binaires intacts de sa liste. Les fichiers modifiés et ajoutés, le modèle et la configuration sont conservés.

Le jeu de tests prépare une distribution factice dans un dossier temporaire. L’exécution avec PowerShell 5.1 et 7 sur Windows, ainsi que l’import d’une installation Visual Studio réelle, restent à vérifier.
