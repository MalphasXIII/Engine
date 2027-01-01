# Profilage et état matériel

```powershell
cmake -S src/prof -B build/prof -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/prof
ctest --test-dir build/prof --output-on-failure
build/prof/prof_bench.exe
build/prof/monitor_print.exe
```

Le tampon d’un thread est préalloué lors du premier événement de chaque enregistrement. Le thread écrit l’événement avant de publier le nombre d’entrées en release. L’export acquiert ce compteur et partage la durée de vie du tampon même si un autre thread démarre une session. Un export actif décrit un préfixe cohérent par thread.

Le moniteur publie un échantillon immuable après chaque relevé. Les compteurs PDH sont demandés en anglais et filtrés par LUID. Le premier relevé de débit et d’utilisation CPU reste vide. La disponibilité des instances GPU, la précision des compteurs et l’utilisation du processeur du moniteur dépendent du pilote et doivent être vérifiées sur Windows.
