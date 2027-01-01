# Contrat de module : `tools`

Tu écris un module complet d'un moteur d'inférence local pour un grand modèle MoE (40 couches, 384 experts par couche, 6 actifs par token) sous Windows 11. Ce document contient tout ce qu'il te faut : tu n'as pas accès au reste du projet.

## Règles générales

- Langage : Rust stable 1.101, édition 2024, cible `x86_64-pc-windows-msvc`. Doit passer `cargo build --release`, `cargo test` et `cargo clippy --all-targets -- -D warnings`. Dépendances autorisées, et aucune autre : `serde_json` avec les options `preserve_order` et `arbitrary_precision`. `unsafe` seulement là où il est indispensable, avec un commentaire `// SAFETY:`.
- Code entièrement original. Ne copie et n'adapte aucun code venant d'un autre moteur d'inférence (llama.cpp, ggml, vLLM, Strata, etc.).
- Machine cible : Xeon W-2123 (4 cœurs, 8 threads, AVX2 et AVX-512F/BW/DQ/VL, pas de VNNI), 64 Go de RAM, Radeon RX 7600 XT 16 Go. Pas de CUDA, HIP ni Python.
- L'interface publique ci-dessous est figée : mêmes noms, mêmes types, mêmes signatures. Tu peux ajouter du privé, rien changer au public. Si un point te semble impossible ou ambigu, garde l'interface et signale-le dans le README.
- **Tu ne peux rien exécuter sur la machine cible. La compilation, les tests et les mesures seront faits ici, par nous.** Livre donc le code source de tous les tests avec le module, prêts à lancer. N'écris jamais qu'un test passe ou qu'une vitesse est atteinte.
- Livre tous les fichiers en entier, chacun précédé de son chemin, ou une archive zip. Aucun « reste inchangé », aucun TODO, aucune fonction vide, aucun résultat simulé présenté comme réel.
- Commentaires et identifiants en anglais, README en français. Le README contient : les choix de conception, les commandes de compilation et de test, la liste de tes hypothèses sur la machine ou l'interface, et les points dont tu doutes.

## 1. But

Permettre au modèle d'appeler des outils : convertir les outils et les résultats du format OpenAI vers le format de texte propre à DeepSeek-V4.1 (DSML), et retrouver les appels dans le texte produit, au fil de l'eau. Le module n'exécute aucun outil. Il est de la logique pure ; nous le brancherons plus tard au serveur et au moteur.

## 2. Fichiers

```
rust/tools/Cargo.toml                (paquet : eng-tools, bibliothèque eng_tools)
rust/tools/README.md
rust/tools/src/lib.rs, *.rs
rust/tools/tests/*.rs
```

## 3. Interface figée

```rust
use serde_json::Value;

/// A run of prompt text. Control segments become special tokens; the others never do, whatever
/// they contain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment { pub text: String, pub control: bool }

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub namespace: Option<String>,
    pub name: String,
    /// The function object as shown to the model: qualified name, merged description.
    pub schema: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub namespace: Option<String>,
    pub name: String,
    /// JSON text, as in the OpenAI format.
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum UserBlock { Text(String), ToolResult { call_id: String, content: String } }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolError { pub message: String, /** path such as "tools[2].function.name" */ pub param: String }

/// Reads the OpenAI `tools` array.
pub fn parse_tools(tools: &Value) -> Result<Vec<Tool>, ToolError>;
/// Reads the OpenAI `tool_calls` array of an assistant message.
pub fn parse_calls(calls: &Value) -> Result<Vec<ToolCall>, ToolError>;

/// Text appended to the system message, leading blank line included. Empty without tools.
pub fn render_tools(tools: &[Tool]) -> Vec<Segment>;
/// Text appended to the assistant's content, leading blank line included. Empty without calls.
pub fn render_calls(calls: &[ToolCall]) -> Vec<Segment>;
/// Content of a user turn. Tool results are put in the order of `calls`, the last assistant calls.
pub fn render_user(blocks: &[UserBlock], calls: &[ToolCall]) -> Vec<Segment>;

#[derive(Clone, Debug, PartialEq)]
pub enum ParseEvent {
    Content(String),
    CallStart { index: usize, id: String, namespace: Option<String>, name: String },
    /// Next part of the JSON text of the arguments; all parts together are valid JSON.
    Arguments { index: usize, json: String },
    CallEnd { index: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseEnd {
    Complete,
    /// The block was cut or malformed. Calls already ended stay valid.
    Broken { reason: String, raw: String },
}

/// Reads the answer after the end of the reasoning.
pub struct StreamParser { /* private */ }
impl StreamParser {
    /// Ids are `<id_prefix>0`, `<id_prefix>1`...
    pub fn new(tools: &[Tool], id_prefix: &str) -> Self;
    /// `control`: this piece is one special token. Plain text that looks like markup is content.
    pub fn push(&mut self, piece: &str, control: bool) -> Vec<ParseEvent>;
    pub fn finish(&mut self) -> (Vec<ParseEvent>, ParseEnd);
}
```

## 4. Format

Le caractère `｜` est U+FF5C. Le token spécial est `｜DSML｜`, sans les chevrons. Dans tous les textes ci-dessous, seuls `｜DSML｜`, `<think>` et `</think>` forment des segments de contrôle ; les chevrons, noms et espaces autour sont du texte ordinaire. Les segments voisins de même nature sont fusionnés, sauf deux contrôles, qui restent séparés.

### `render_tools`

`\n\n`, puis exactement ce texte, saut de ligne final compris. `{outils}` est remplacé par un objet JSON par outil, un par ligne :

```text
## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{outils}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
```

### `render_calls`

```text


<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="location" string="true">Beijing</｜DSML｜ parameter>
<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>
```

Le texte commence par deux sauts de ligne et finit juste après le dernier `>`, sans saut de ligne. Une valeur de type chaîne est écrite telle quelle avec `string="true"` ; toute autre valeur en JSON avec `string="false"`. Si `arguments` est une chaîne JSON qui contient elle-même du JSON, un second décodage est tenté. Si ce n'est toujours pas un objet, l'appel a un seul paramètre nommé `arguments`, avec le texte d'origine. Un objet vide laisse une ligne vide entre l'ouverture et la fermeture de `invoke`.

### `render_user`

Les blocs sont séparés par `\n\n`. Un résultat s'écrit `<tool_result>contenu</tool_result>`, en texte ordinaire. Les résultats échangent leurs places entre eux pour suivre l'ordre des appels ; les textes ne bougent pas. Le tri est stable, et un `call_id` inconnu compte comme le premier appel. Sans appels connus, l'ordre d'arrivée est gardé.

### JSON

Même écriture que `json.dumps(valeur, ensure_ascii=False)` de Python : `", "` et `": "` comme séparateurs, ordre des clés conservé, caractères non ASCII tels quels, caractères de contrôle échappés comme Python (`\u001f`, `\b`, `\f`, `\n`, `\r`, `\t`). U+007F n'est pas échappé. Les nombres gardent leur écriture d'origine.

### Espaces de noms

`namespace` peut être une chaîne, ou un objet avec `name` et `description`, à côté de `function` ou dedans ; celui à côté l'emporte. Le nom peut aussi être déjà écrit `espace::nom`, et doit alors concorder. Au plus un `::`. Le nom montré au modèle est `espace::nom`. La description de l'espace est placée devant celle de l'outil, séparée par `\n`. Dans `schema`, `namespace` est retiré et les autres clés gardent leur place.

## 5. Lecture de la réponse

- Un bloc commence par `\n\n<`, `｜DSML｜`, ` calls>`. Les sauts de ligne qui le précèdent ne font pas partie du contenu. Le texte qui peut être le début d'un bloc est retenu, puis rendu si ce n'en est pas un.
- Les morceaux arrivent coupés n'importe où, sauf `｜DSML｜`, toujours reçu seul avec `control` vrai. Les mêmes caractères reçus avec `control` faux sont du contenu ou une valeur ordinaire.
- Les arguments sont transmis au fil de l'eau : une longue valeur de type chaîne ne doit pas attendre sa fin. Une valeur `string="false"` est retenue jusqu'à sa fin et contrôlée. Si elle n'est pas du JSON valide : bloc cassé.
- Erreurs qui cassent le bloc : balise inattendue, paramètre en double, nom vide, outil absent de la liste, texte après la fin du bloc autre que des espaces. Les appels déjà terminés restent valables ; aucun `CallEnd` n'est émis pour l'appel cassé.
- `raw` contient le texte du bloc cassé, limité à 64 Kio. Mémoire bornée dans tous les cas, et temps linéaire.

## 6. Tests à livrer

1. Les exemples ci-dessus, comparés octet par octet et segment par segment.
2. Aller-retour : appels aléatoires, écrits puis relus, avec accents, émojis, guillemets, sauts de ligne, `<`, `</` et le texte `｜DSML｜` ordinaire dans les valeurs.
3. Chaque réponse coupée à chaque position : événements équivalents après fusion.
4. Chaque erreur de la section 5, et chaque erreur de `parse_tools` et `parse_calls`, avec le bon `param`.
5. JSON : imbriqué, nombres `1e-05`, `1.0`, entiers de plus de 64 bits, clés dans un ordre inhabituel, caractères de contrôle.
6. Espaces de noms : toutes les écritures, et les désaccords.
7. 100 000 entrées aléatoires : aucune panique, mémoire bornée.
