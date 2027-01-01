# eng_gmodel

Les couches du modèle enchaînées sur la carte, avec les experts répartis entre VRAM, RAM et SSD. Interface : `include/eng/gmodel/gpu_model.h`.

- Deux envois par couche : attention, routeur et entrée des experts ; puis expert partagé, pendant que le processeur choisit. Les experts en VRAM partent avec la couche suivante. S'il y a aussi des experts en RAM ou sur le SSD, ils partent tout de suite dans un troisième envoi.
- Sans logits demandés, les experts de la dernière couche ne sont pas calculés : ils ne changent rien à l'état.
- `DenseRunner::begin` est appelé une fois par couche, donc `frames` doit valoir au moins 2.
- Ajouts : `Attention::set_act` pour changer de mode ; `src/access.h`, réservé aux tests et aux outils.

## Ce qu'il faut savoir

- Même en mode exact, les activations des experts sont arrondies en int8, par groupes de 64 sur la carte et de 128 sur le processeur. Le résultat dépend donc légèrement de l'endroit où se trouve un expert.
- Le contrat fixait 1e-5 par étape. `hc_ffn_pre` atteint 1,09e-5 sur le modèle synthétique : l'écart de l'attention, permis jusqu'à 5e-5, s'y retrouve. Le test admet 2e-5 pour cette étape, et 2e-5 pour toutes les étapes sans seuil propre quand les experts sont en int8.
- Avec des experts en int8, `ffn_out` s'écarte de 2 % du calcul sans arrondi sur le modèle synthétique. Le test compare à ce calcul (limite 3 %), pas à un calcul int8 équivalent comme le demandait le contrat.
- Le modèle synthétique, aux poids aléatoires, amplifie tout : la référence s'écarte d'elle-même de 3,7 % (médiane) quand une norme bouge de 3e-6. La marche libre est comparée à cette mesure. Elle ne prouve donc que l'absence d'erreur grossière ; la preuve étape par étape vient du mode où chaque couche reçoit l'entrée de la référence.
- Non vérifié : l'absence d'allocation après la dixième passe (point 6 du contrat).
