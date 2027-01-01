# Banc de mesure HTTP

```powershell
cargo test --manifest-path rust/bench/Cargo.toml
cargo run --manifest-path rust/bench/Cargo.toml --release -- run --suite rust/bench/suites/speed.json --out results/exact --mode exact
cargo run --manifest-path rust/bench/Cargo.toml --release -- report results/exact/report.json
```

Le débit client utilise les jetons annoncés dans usage et le temps séparant le premier et le dernier texte. Un événement peut représenter plusieurs tokens, notamment après acceptation simultanée d’un préfixe spéculatif. Les intervalles entre événements ne sont donc pas des intervalles entre tokens. Le dernier échantillon de métriques est conservé séparément. La chauffe apparaît dans les données brutes et reste exclue des médianes.

Une différence de médianes qui dépasse deux fois la somme des deux écarts absolus médians est signalée comme dépassant le bruit. Cette règle descriptive ne constitue pas un test statistique. La suite de qualité compare les modes sur 60 questions et ne constitue pas un classement général. Les champs machine que le programme n’a pas relevés restent nuls.
