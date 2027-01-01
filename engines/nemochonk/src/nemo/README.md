# NemoChonk : mesures avant l'écriture du modèle

31 décembre 2026, `nemo_bench`, poids au hasard aux vraies dimensions. Un expert : 3,34 Mo (768 -> 4096 -> 768, MXFP4).

| Mesuré | Résultat |
|---|---|
| Expert sur le Xeon, 10 par couche, 1 position | 0,127 ms à 4 fils, 0,100 ms à 8 fils |
| Expert sur la carte, 1 / 3 / 10 par envoi | 0,113 / 0,047 / 0,017 ms |
| Copie RAM vers VRAM, blocs de 4 Mio | 6,5 Go/s, soit 0,51 ms par expert (déduit) : plus lent que le calcul sur le Xeon |
| Matrices partagées | 4,55 Gio de pages VRAM, ébauche MTP comprise |

Passes complètes, matrices seules, 2 730 experts en VRAM (8,5 Gio), 8 fils, moyenne approchée de 4 médianes :

| Positions | Ébauches MTP | Passe | Total |
|---|---|---|---|
| 1 | 0 | 35,3 ms | 35,3 ms |
| 2 | 4,6 ms | 46,4 ms | 51 ms |
| 3 | 9,1 ms | 58,1 ms | 67 ms |
| 4 | 13,7 ms | 68,7 ms | 82 ms |

Hypothèses : les experts sont tirés selon le relevé d'usage `.nc_eprof` posé à côté du modèle (environ 100 000 tokens), chaque
position séparément. Le placement vient du même relevé, donc le taux de présence en VRAM (65 %) est optimiste.
Absents de la mesure : récurrence SSM, lecture du KV, normes, hyper-connexions, tirage. Provision de 6 à 8 ms, non mesurée.

## Reading by groups (`src/bulk.inc`, `Fast::read`)

Up to 4,096 tokens go through a layer together, by slices of 256 on the card. The matrices of the layer are unpacked once to F16,
in panels of 16 rows, and multiplied with cooperative matrices (`product.comp`). The tokens are sorted by expert: experts
of the card, experts copied over PCIe for the occasion (the most used of the others), rare ones on the processor (`block.cpp`).
The room comes from the experts of the card, given back at the end.

Measured on 2026-12-31, engine alone: 256 tokens 182 tok/s, 512: 289, 1,024: 431, 4,096: 643, 16,384: 624; 8 by 8: about 100.
`nemo_read` compares it with the reading 8 by 8 (gap no larger than between two such readings), `nemo_check --groups` with the
reference (2,300 tokens read, the 24 that follow: same best token everywhere).

Tried and left out: experts on a second queue of the card (slower: both want the same caches).

## Balance of the copies of experts

`nemo_window TRACE USAGE` replays the choices of real conversations. One expert less on the processor saves 154 us of waiting.
Window of 200, 8 copies per token at most: 7.5 copies, 8.4 ms saved per token. The best window of each 150 tokens would only save
0.2 ms more. Windows of 128 and up to 16 copies: nothing gained when timed (`nemo_pace`).
