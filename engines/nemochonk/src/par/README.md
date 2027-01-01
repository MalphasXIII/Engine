# Pool de calcul

```powershell
cmake -S src/par -B build/par -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/par
ctest --test-dir build/par --output-on-failure
build/par/par_bench.exe
```

Le compteur de blocs et le compteur de tâches terminées sont atomiques. La publication du travail ouvre une porte avec un numéro de génération, en release. Les workers entrent en acquire uniquement pour la génération qu’ils ont observée. La fermeture attend la sortie des workers admis et empêche un worker réveillé tardivement de lire un travail déjà réutilisé. Les écritures des tâches sont visibles après la fermeture et la dernière sortie.

Le worker enregistre son intention de dormir, puis relit la génération. La publication de la génération et le contrôle du nombre de dormeurs sont séquentiellement cohérents. Soit le worker voit la génération avant de dormir, soit le publieur voit le worker engagé dans la veille et le réveille. WaitOnAddress compare aussi la génération avant le sommeil. Sur une plateforme de développement non Windows, le sommeil utilise atomic::wait et la topologie est logique.

La topologie Windows tient compte du masque du processus pour un groupe unique. L’affinité d’un worker est une préférence dont l’échec laisse le worker fonctionner. L’appelant ne reçoit aucune nouvelle affinité. Les exceptions peuvent allouer dans le runtime. Les délais de réveil sur le Xeon restent à mesurer.
