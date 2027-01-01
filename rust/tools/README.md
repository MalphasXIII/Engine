# Conversion des appels d’outils DSML

```powershell
cargo test --manifest-path rust/tools/Cargo.toml
cargo clippy --manifest-path rust/tools/Cargo.toml --all-targets -- -D warnings
```

Le rendu sépare les tokens de contrôle du texte ordinaire. Le parseur reconnaît uniquement un segment de contrôle DSML marqué comme tel. Il émet les chaînes échappées progressivement, et attend la fin d’une valeur JSON non chaîne pour la contrôler. Le consommateur ne doit considérer un appel comme valable qu’après CallEnd.

Les tags sont bornés à 4 Kio, la capture brute à 64 Kio et une valeur JSON non chaîne à 1 Mio. Le texte des chaînes est émis sans buffer intégral. Le nombre de paramètres par appel est limité à 1 024. La sérialisation des arguments textuels conserve les lexèmes des nombres. Les schémas déjà fournis par serde_json sous forme de Value n’exposent pas certaines graphies que serde_json normalise, par exemple E à la place de e ou un signe plus implicite dans un exposant.
