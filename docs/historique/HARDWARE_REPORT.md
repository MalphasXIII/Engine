# Rapport matériel de la machine de référence

Relevé le 2026-12-30. Sauf mention contraire, chaque valeur a été lue ou mesurée sur la machine.

| Élément | Valeur |
|---|---|
| Machine | HP, carte mère 81C5 |
| CPU | Intel Xeon W-2123, 3,60 GHz, 4 cœurs / 8 threads, L3 8,25 Mo |
| Jeux d'instructions | AVX2 et AVX-512F (signalés par Windows). VNNI : non attendu sur cette génération (Skylake-W), à confirmer par CPUID |
| RAM | 4 × 16 Go ECC DDR4-2933, configurés à 2666 MT/s |
| RAM libre | 52,8 Gio sur 63,7, NemoChonk fermé |
| Windows | 11 Professionnel, build 26300 |
| GPU | AMD Radeon RX 7600 XT, 16 Go |
| Pilote | Adrenalin 26.12.1 (32.0.32031.5009), propriétaire, compilateur LLPC |
| Vulkan | instance 1.4.363, périphérique 1.4.367 |
| Compilation | MSVC 14.44, SDK Windows 26100, CMake 3.31.6 (fourni avec Build Tools). Compilateur de shaders absent |

## Débits mesurés

Outil : `tools/hwbench`. Disques lus sans cache système, en E/S asynchrones (IOCP), sur un fichier temporaire de 8 Gio.

| Lecture | NVMe WDC SN530 (C:) | SATA Samsung 850 PRO (G:) |
|---|---|---|
| Aléatoire 2 Mio, file 4 | 2 484 Mo/s | 560 Mo/s |
| Aléatoire 64 Kio, file 32 | 2 287 Mo/s | 557 Mo/s |
| Aléatoire 4 Kio, file 1 | 0,102 ms (médiane) | 0,132 ms (médiane) |
| Aléatoire 4 Kio, file 32 | 67 757 IOPS | 87 524 IOPS |

Lecture RAM : 14,6 / 26,0 / 41,7 / 47,1 Go/s avec 1 / 2 / 4 / 8 threads.
Les disques ont été mesurés avant de confirmer la fermeture de NemoChonk ; la RAM a été remesurée après.

Espace libre : C: 87,9 Gio, G: 164,8 Gio, F: environ 1 800 Gio.
F: (disque dur WD20EZRX) : 147 Mo/s en lecture suivie, 98 Mo/s en aléatoire 2 Mio, 7,9 ms de latence en 4 Kio.

## Vulkan

| Capacité | Valeur |
|---|---|
| Tas local GPU | 15,73 Gio, budget disponible 14,96 Gio |
| Tas local visible par le CPU | **256 Mio** : Resizable BAR n'est pas actif |
| Tas partagé | 47,73 Gio |
| Allocation et tampon maximaux | 2 Gio |
| Sous-groupes | 32 à 64, 64 par défaut |
| FP16, INT8, stockage 8 et 16 bits | oui |
| Produit scalaire INT8 accéléré | oui |
| Cooperative matrix KHR | oui (BF16 : non) |
| Files | 8 graphiques/calcul, 8 calcul dédiées, 1 transfert dédiée |
| Import de mémoire hôte, budget mémoire, priorité mémoire | oui |

## Conséquences

- Les transferts vers la VRAM passent par des tampons de transit et la file de transfert dédiée.
- Aucun tampon ne dépasse 2 Gio : le cache d'experts VRAM sera découpé en plusieurs tampons.
- Windows annonce un lien PCIe 4.0 x8 pour le GPU ; les copies mesurées correspondent à un lien PCIe 3.0 x8.
- 4 cœurs seulement : le CPU ne pourra pas à la fois calculer beaucoup d'experts et gérer les E/S.

## Mesures des noyaux (30 décembre 2026)

Médianes, poids synthétiques, d'autres travaux tournaient sur la machine. Relevés par les bancs `vk_bench` et `quant_bench`, non refaits lors de la relecture.

| Mesure | Résultat |
|---|---|
| Lecture VRAM par un calcul | 281 Go/s (nominal 288) |
| Copies RAM vers VRAM, VRAM vers RAM, gros blocs | 6,4 à 6,7 Go/s, 6,7 à 7,1 Go/s |
| Petit calcul GPU, soumission et attente | 133 µs (médiane), 259 µs (99e centile) |
| GPU, 6 experts, 1 position | Q1_0 0,15 à 0,18 ms ; IQ1_S 0,28 à 0,34 ms |
| GPU, 24 experts distincts, 4 positions | Q1_0 0,72 ms ; IQ1_S 1,25 ms |
| GPU, 48 experts distincts, 8 positions | Q1_0 1,34 ms ; IQ1_S 2,39 ms |

| Xeon, 4 threads, un expert complet lu en RAM | Q1_0 | IQ1_S | IQ1_M |
|---|---|---|---|
| 1 position | 0,24 ms, 21 Go/s | 0,70 ms, 9,8 Go/s | 0,71 ms, 11 Go/s |
| 4 positions | 0,41 ms | 1,24 ms | 1,26 ms |
| 8 positions | 0,63 ms | 1,92 ms | 2,07 ms |

- 8 threads sont plus lents que 4. Pas de VNNI sur ce processeur.
- IQ1_S est limité par le calcul (table de 2 048 motifs), pas par la RAM.
- La carte reste souvent à sa fréquence basse sous de courts travaux espacés, ce qui ralentit les noyaux jusqu'à 1,8 fois.
