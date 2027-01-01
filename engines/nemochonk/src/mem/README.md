# Magasin des experts

```powershell
cmake -S src/mem -B build/mem -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/mem
ctest --test-dir build/mem --output-on-failure
build/mem/store_sim.exe route.ert --ssd-mb-s 2400 --gpu-mb-s 6500
```

Le cache conserve les décisions de résidence. Le magasin traduit les lectures en destinations RAM alignées, garde la disposition des trois matrices par emplacement et compacte les promotions sur des offsets de 256 octets. Les tickets GPU sont libérés après le signal de leur dernière utilisation. Le destructeur annule les lectures et attend leurs complétions avant de rendre les buffers.

Le pas physique inclut le remplissage d’alignement et peut dépasser la capacité logique déclarée dans le cache si celle-ci n’est pas déjà alignée. Utiliser des capacités de cache préalignées lorsque le budget doit être strict. Le warm-up sérialise les remplissages et réutilise un buffer de transit. Une valeur nulle désactive le transit disque vers VRAM.

Le backend disque doit continuer à rendre les complétions après annulation. Après une perte de périphérique signalée lors de la soumission ou de l’attente, le backend GPU doit avoir cessé de lire les sources libérées. Le simulateur utilise 4 Kio de stockage hôte par emplacement et modélise 6 Mio par expert sur les bus. Son débit représente les passes distinctes de la trace.
