# Spéculation

Depuis une invite développeur Visual Studio 2022, avec CMake 3.28+ et Ninja.

```powershell
cmake -S src/spec -B build/spec -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/spec
ctest --test-dir build/spec --output-on-failure
build/spec/spec_bench.exe
```

L’appelant maintient l’état des deux modèles. Il passe les logits de la cible après chacun des préfixes proposés et, pour une proposition aléatoire du brouillon, la distribution réellement utilisée pour tirer le token. Le vérificateur garde un préfixe et rend un token de remplacement ou le token supplémentaire de la dernière ligne. En glouton, les égalités sont départagées par le plus petit identifiant.

Le contrat fournit le schéma de rejet exact. Une proposition issue de `q` est acceptée avec `min(1,p(x)/q(x))`. La masse résiduelle en cas de rejet est `max(p-q,0)`, à renormaliser. Pour une proposition déterministe, `q` concentre toute sa masse sur le token prévu. La loi obtenue est celle de la cible à la précision des calculs flottants. [Leviathan, Kalman et Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html) · [Chen et al., 2023](https://arxiv.org/abs/2302.01318)

La distribution cible est calculée dans un tampon réutilisable. Le chemin standard évite le tri et les divisions par token. Au premier rejet, seules les lignes déjà nécessaires sont évaluées. Les distributions `q` fournies sont toutes validées, ce qui ajoute un parcours en vocabulaire par ligne de brouillon neuronal. Les paramètres et la température sont évalués en scalaire, sans instruction spécifique à un processeur.

L’index des n-grammes conserve les occurrences récentes dans une fenêtre bornée. À la recherche, il teste le suffixe le plus long d’abord, vérifie les tokens contre les collisions de hachage et prend la continuation de l’occurrence la plus récente. La confiance est la part des 32 occurrences récentes concordantes avec cette continuation. Après une troncature qui atteint les données oubliées, le nombre logique de tokens reste disponible et la fenêtre n’est pas reconstituée.

Le contrôleur maintient une moyenne exponentielle des temps et de l’acceptation par fenêtre. Pour une fenêtre voisine absente, il extrapole le brouillon linéairement et la cible comme moitié fixe, moitié proportionnelle à la fenêtre. Une marge de 1 % évite de changer de fenêtre pour un écart minime. Pour le brouillon en cours, `trim` estime les tokens acceptés par la somme des produits de confiances des préfixes. La comparaison de débit inclut le coût complet de la passe cible, avec les chargements d’experts. Cette approche suit la motivation de la mesure de rendement dans les MoE et reste à calibrer sur les traces du moteur. [Saxena et al., 2025](https://arxiv.org/abs/2506.20675)

En mode stochastique, l’intégration doit décider d’activer la spéculation avant de tirer un brouillon neuronal et garantir qu’un préfixe de quatre propositions peut être vérifié. Écarter une passe parce qu’un token déjà tiré a une faible confiance sélectionnerait les propositions selon leur valeur et changerait leur loi. Le contrôleur préserve donc le préfixe neuronal dans la fenêtre retenue.

Les tests comprennent le générateur pseudo-aléatoire, 10 000 comparaisons gloutonnes, quatre séries statistiques d’un million de paires, et le comptage des allocations dans l’échantillonnage et la vérification. La comparaison aléatoire avec un échantillonneur et un index n-grammes naïfs reste à étendre. L’objectif de latence dépend aussi du contenu des logits et de la présence des lignes `q`.
