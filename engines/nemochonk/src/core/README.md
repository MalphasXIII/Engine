# Boucle de génération et ABI C

```powershell
cmake -S src/core -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/core
ctest --test-dir build/core --output-on-failure
```

L’archive fournit eng_spec dans le dossier voisin. Pour produire eng_core.dll, ajouter une cible eng_backend qui définit make_backend avant d’ajouter src/core au CMake parent. Le modèle et le tokenizer du test sont factices et travaillent sur des suites de tokens déterministes.

Le préremplissage réutilise un début commun tronquable et traite toujours au moins un token de la question. Pendant le décodage, le dernier token émis reste en attente du prochain forward. La vérification réduit l’état aux seuls tokens traités et conservés, y compris si une fin de tour se trouve au milieu du lot. Le backend doit pouvoir retirer jusqu’à sept tokens spéculatifs. Les morceaux UTF-8 sont validés et assemblés avant l’émission.

Une graine fixe reproduit les tirages si le calendrier de fenêtres est identique. Les mesures réelles envoyées au contrôleur peuvent changer ce calendrier. Si un brouillon neuronal renvoie déjà une proposition stochastique mais que défiler les n-grammes ne permet pas d’atteindre quatre tokens, la passe peut vérifier ce lot court. Écarter les propositions selon leur valeur après le tirage compromettrait la loi de vérification. La passe courte est exclue des mesures du contrôleur.

L’ABI vérifie les tailles de structures, les champs et le texte UTF-8. Comme pour toute interface C, une adresse fournie non nulle doit désigner de la mémoire accessible et vivante. Un backend doit attendre l’arrêt de ses propres opérations avant de libérer l’instance.
