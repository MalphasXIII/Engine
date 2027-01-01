# Cache d’experts

Depuis une invite développeur Visual Studio 2022 avec CMake 3.28+ et Ninja, à la racine de l’archive.

```powershell
cmake -S src/cache -B build/cache -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cache
ctest --test-dir build/cache --output-on-failure
build/cache/cache_bench.exe
build/cache/cache_sim.exe --synthetic 42 --policy all --csv
```

Le projet parent peut ajouter `src/cache` via `add_subdirectory` et lier `eng_cache`. L’appelant doit attendre chaque transfert avant de calculer, et réémettre une demande ou interrompre le calcul si le transfert échoue. Il appelle ensuite `end` même si le calcul échoue. Une copie RAM protégée peut survivre à la promotion jusqu’à la fermeture du dernier ticket qui la référence.

Pour la RAM, le découpage réserve d’abord le minimum par classe imposé par les tickets. Il répartit le budget restant au prorata du coût des experts restants, avec arrondi inférieur. La VRAM applique la même fraction à toutes les classes. Les emplacements libres ou évincables figurent dans un tas indexé par classe et niveau. Le retrait et la réinsertion lors du verrouillage d’un emplacement prennent un temps logarithmique. Les requêtes d’une couche n’analysent que ses sélections. Les identifiants de transferts sont recherchés par dichotomie dans une liste préallouée. La suppression dans cette liste est linéaire en nombre de transferts encore en vol.

Si une sélection a été observée à la passe τ, sa fréquence et son poids sont multipliés par `2^(-(t-τ)/half_life_passes)` avant d’ajouter les nouvelles observations. LRU ordonne par τ. LFU ordonne par fréquence avec oubli. Adaptive ordonne par `(fréquence + poids + 1) × oubli × (1 + taille en Mio)`. Le tas utilise le logarithme du score sans le facteur temporel commun à tous les candidats. Predictive ajoute au classement du préchargement la somme des `log(1 + occurrences)` des transitions depuis la couche précédente. Les collisions remplacent l’entrée précédente de la table des transitions, bornée à 16 Mio. Une promotion doit dépasser le score du résident VRAM de 25 % quand le niveau est plein. Pour les préchargements RAM, la marge est de 10 %. Les égalités du tas sont départagées par l’indice d’emplacement.

`save_usage` conserve les statistiques apprises et la table de transitions. L’historique de la couche précédente, les résidences physiques et les tickets restent propres à l’instance active. Le format versionné utilise une somme de contrôle non cryptographique pour détecter les corruptions accidentelles.

Dans le simulateur, Belady calcule une borne en nombre de défauts sur une mémoire unique à emplacements uniformes. Pour plusieurs tailles, la taille minimale est utilisée pour relaxer la capacité. Le temps SSD est une estimation à partir des octets demandés et du débit fourni. Le test automatisé inclut un million d’accès LRU face à un modèle naïf et le comptage d’allocations après réservation du plan. Ce test n’explore pas un million de combinaisons de promotions et de transferts simultanés.
