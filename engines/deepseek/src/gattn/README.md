# eng_gattn

Attention des 40 couches sur la carte, état de la conversation en VRAM. Interface : `include/eng/gattn/attention.h`.

- `AttentionCore` décode les lignes visibles (fenêtre, lignes en plus, groupes choisis) dans une zone de travail, en deux exemplaires : un par ligne, un transposé. Les scores et la somme lisent ainsi des adresses qui se suivent.
- Le choix des 512 groupes est exact : quatre histogrammes d'un octet sur une clé entière de même ordre que le score, puis compactage en ordre croissant. Les couches 24 à 36 ne notent que les groupes des blocs candidats.
- Les produits des clés et requêtes en 4 bits sont des entiers exacts.
- Pas plus de 64 lignes en plus dans `CoreCall` ; les identifiants de `Selection` sont espacés de 512 par position ; `rotate_fp8` ne traite que des lignes de 512.

Tests : `gattn_core` (arrondis, tables, choix, attention contre une version en double) et `gattn_attention` (toutes les couches d'un modèle synthétique contre `eng_model`, passes et retours arrière au hasard). Un arrondi fp8 sur 70 000 environ tombe de l'autre côté d'une égalité ; les sorties qui dépendent d'un tel état sont comparées à part.
