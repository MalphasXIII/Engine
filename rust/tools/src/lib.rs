pub mod nemochonk;

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub control: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub namespace: Option<String>,
    pub name: String,
    pub schema: Value,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub namespace: Option<String>,
    pub name: String,
    pub arguments: String,
}
#[derive(Clone, Debug, PartialEq)]
pub enum UserBlock {
    Text(String),
    ToolResult { call_id: String, content: String },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolError {
    pub message: String,
    pub param: String,
}

fn error(param: impl Into<String>, message: &str) -> ToolError {
    ToolError {
        param: param.into(),
        message: message.into(),
    }
}
fn qualified(namespace: Option<&str>, name: &str) -> String {
    namespace.map_or_else(|| name.to_owned(), |ns| format!("{ns}::{name}"))
}
fn identify(
    item: &Value,
    function: &Value,
    path: &str,
) -> Result<(Option<String>, String, Option<String>), ToolError> {
    let name_path = format!("{path}.function.name");
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| error(&name_path, "function name required"))?;
    let (ns, ns_description) = if let Some((value, param)) = item
        .get("namespace")
        .map(|v| (v, format!("{path}.namespace")))
        .or_else(|| {
            function
                .get("namespace")
                .map(|v| (v, format!("{path}.function.namespace")))
        }) {
        let (ns, description) = match value {
            Value::String(name) => (Some(name.as_str()), None),
            Value::Object(object) => {
                let description = object
                    .get("description")
                    .map(|v| {
                        v.as_str().ok_or_else(|| {
                            error(
                                format!("{param}.description"),
                                "namespace description must be a string",
                            )
                        })
                    })
                    .transpose()?;
                (object.get("name").and_then(Value::as_str), description)
            }
            _ => return Err(error(param, "invalid namespace")),
        };
        let ns = ns
            .filter(|s| !s.trim().is_empty() && !s.contains("::"))
            .ok_or_else(|| {
                error(
                    if value.is_object() {
                        format!("{param}.name")
                    } else {
                        param
                    },
                    "invalid namespace name",
                )
            })?;
        (Some(ns), description)
    } else {
        (None, None)
    };
    let (explicit, name) = if let Some((a, b)) = name.split_once("::") {
        if a.trim().is_empty()
            || b.trim().is_empty()
            || b.contains("::")
            || ns.is_some_and(|s| s != a)
        {
            return Err(error(&name_path, "qualified name disagrees with namespace"));
        }
        (Some(a), b)
    } else {
        (ns, name)
    };
    Ok((
        explicit.map(str::to_owned),
        name.to_owned(),
        ns_description.map(str::to_owned),
    ))
}
pub fn parse_tools(tools: &Value) -> Result<Vec<Tool>, ToolError> {
    let entries = tools
        .as_array()
        .ok_or_else(|| error("tools", "expected an array"))?;
    let mut result = Vec::with_capacity(entries.len());
    let mut names = BTreeSet::new();
    for (i, item) in entries.iter().enumerate() {
        let path = format!("tools[{i}]");
        if item.get("type").and_then(Value::as_str) != Some("function") {
            return Err(error(format!("{path}.type"), "expected function"));
        }
        let function = item
            .get("function")
            .filter(|v| v.is_object())
            .ok_or_else(|| error(format!("{path}.function"), "expected an object"))?;
        let (namespace, name, ns_description) = identify(item, function, &path)?;
        let full = qualified(namespace.as_deref(), &name);
        if !names.insert(full.clone()) {
            return Err(error(
                format!("{path}.function.name"),
                "duplicate tool name",
            ));
        }
        let description = function
            .get("description")
            .map(|v| {
                v.as_str().ok_or_else(|| {
                    error(format!("{path}.function.description"), "expected a string")
                })
            })
            .transpose()?;
        if function.get("parameters").is_some_and(|p| !p.is_object()) {
            return Err(error(
                format!("{path}.function.parameters"),
                "expected an object",
            ));
        }
        let mut schema = function.as_object().unwrap().clone();
        schema.shift_remove("namespace");
        schema.insert("name".into(), Value::String(full));
        if let Some(ns) = ns_description {
            schema.insert(
                "description".into(),
                Value::String(match description {
                    Some(description) if !description.is_empty() => format!("{ns}\n{description}"),
                    _ => ns,
                }),
            );
        }
        result.push(Tool {
            namespace,
            name,
            schema: Value::Object(schema),
        });
    }
    Ok(result)
}
pub fn parse_calls(calls: &Value) -> Result<Vec<ToolCall>, ToolError> {
    let entries = calls
        .as_array()
        .ok_or_else(|| error("tool_calls", "expected an array"))?;
    let mut result = Vec::with_capacity(entries.len());
    let mut ids = BTreeSet::new();
    for (i, item) in entries.iter().enumerate() {
        let path = format!("tool_calls[{i}]");
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| error(format!("{path}.id"), "call id required"))?;
        if !ids.insert(id) {
            return Err(error(format!("{path}.id"), "duplicate call id"));
        }
        if item.get("type").and_then(Value::as_str) != Some("function") {
            return Err(error(format!("{path}.type"), "expected function"));
        }
        let function = item
            .get("function")
            .filter(|v| v.is_object())
            .ok_or_else(|| error(format!("{path}.function"), "expected an object"))?;
        let (namespace, name, _) = identify(item, function, &path)?;
        let arguments = function
            .get("arguments")
            .and_then(Value::as_str)
            .ok_or_else(|| error(format!("{path}.function.arguments"), "expected JSON text"))?;
        result.push(ToolCall {
            id: id.into(),
            namespace,
            name,
            arguments: arguments.into(),
        });
    }
    Ok(result)
}
const DSML: &str = "｜DSML｜";
const INTRO: &str = "\n\n<";
const HEADER: &str = " calls>";
const CAPTURE: usize = 64 * 1024;
const MAX_TAG: usize = 4096;
const MAX_JSON: usize = 1024 * 1024;

fn segment(out: &mut Vec<Segment>, text: &str, control: bool) {
    if text.is_empty() {
        return;
    }
    if !control && let Some(last) = out.last_mut().filter(|s| !s.control) {
        last.text.push_str(text);
    } else {
        out.push(Segment {
            text: text.into(),
            control,
        });
    }
}
fn tag(out: &mut Vec<Segment>, closing: bool, suffix: &str) {
    segment(out, if closing { "</" } else { "<" }, false);
    segment(out, DSML, true);
    segment(out, suffix, false);
}
fn template(out: &mut Vec<Segment>, mut text: &str) {
    while let Some((offset, control)) = [DSML, "<think>", "</think>"]
        .into_iter()
        .filter_map(|s| text.find(s).map(|pos| (pos, s)))
        .min_by_key(|(pos, _)| *pos)
    {
        segment(out, &text[..offset], false);
        segment(out, control, true);
        text = &text[offset + control.len()..];
    }
    segment(out, text, false);
}
fn spaced_json(raw: &str) -> String {
    let mut result = String::new();
    let mut quoted = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if quoted {
            result.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
        } else {
            match ch {
                '"' => {
                    quoted = true;
                    result.push(ch);
                }
                ':' => result.push_str(": "),
                ',' => result.push_str(", "),
                ' ' | '\n' | '\r' | '\t' => {}
                _ => result.push(ch),
            }
        }
    }
    result
}
fn dump(value: &Value) -> String {
    spaced_json(&serde_json::to_string(value).expect("a JSON value is serializable"))
}
pub fn render_tools(tools: &[Tool]) -> Vec<Segment> {
    if tools.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    template(&mut out, include_str!("instructions.txt"));
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            segment(&mut out, "\n", false);
        }
        segment(&mut out, &dump(&tool.schema), false);
    }
    template(
        &mut out,
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
    out
}
fn xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
fn unxml(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}
fn object_fields(raw: &str) -> Vec<(&str, &str)> {
    let mut fields = Vec::new();
    let mut quoted = false;
    let mut escaped = false;
    let mut depth = 0;
    let mut field = 1;
    let mut colon = 0;
    for (i, ch) in raw.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' | '[' => depth += 1,
            '}' if depth == 1 => {
                if colon > 0 {
                    fields.push((raw[field..colon].trim(), raw[colon + 1..i].trim()));
                }
                break;
            }
            '}' | ']' => depth -= 1,
            ':' if depth == 1 && colon == 0 => colon = i,
            ',' if depth == 1 => {
                fields.push((raw[field..colon].trim(), raw[colon + 1..i].trim()));
                field = i + 1;
                colon = 0;
            }
            _ => {}
        }
    }
    fields
}
pub fn render_calls(calls: &[ToolCall]) -> Vec<Segment> {
    if calls.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    segment(&mut out, "\n\n", false);
    tag(&mut out, false, " calls>\n");
    for call in calls {
        let name = qualified(call.namespace.as_deref(), &call.name);
        tag(
            &mut out,
            false,
            &format!(" invoke name=\"{}\">\n", xml(&name)),
        );
        let direct = serde_json::from_str::<Value>(&call.arguments).ok();
        let raw = match direct.as_ref() {
            Some(Value::Object(_)) => Some(call.arguments.as_str()),
            Some(Value::String(inner))
                if serde_json::from_str::<Value>(inner).is_ok_and(|v| v.is_object()) =>
            {
                Some(inner.as_str())
            }
            _ => None,
        };
        let mut parameters = Vec::new();
        if let Some(raw) = raw {
            for (key, value) in object_fields(raw.trim()) {
                let key: String = serde_json::from_str(key).expect("validated object key");
                if value.starts_with('"') {
                    let text: String = serde_json::from_str(value).expect("validated string value");
                    parameters.push((key, true, text));
                } else {
                    parameters.push((key, false, spaced_json(value)));
                }
            }
        } else {
            parameters.push(("arguments".into(), true, call.arguments.clone()));
        }
        if parameters.is_empty() {
            segment(&mut out, "\n", false);
        }
        for (name, string, text) in parameters {
            tag(
                &mut out,
                false,
                &format!(" parameter name=\"{}\" string=\"{string}\">", xml(&name)),
            );
            segment(&mut out, &text, false);
            tag(&mut out, true, " parameter>\n");
        }
        tag(&mut out, true, " invoke>\n");
    }
    tag(&mut out, true, " calls>");
    out
}
pub fn render_user(blocks: &[UserBlock], calls: &[ToolCall]) -> Vec<Segment> {
    let order: BTreeMap<_, _> = calls
        .iter()
        .enumerate()
        .map(|(i, call)| (call.id.as_str(), i))
        .collect();
    let mut results: Vec<_> = blocks
        .iter()
        .filter_map(|block| match block {
            UserBlock::ToolResult { call_id, content } => {
                Some((*order.get(call_id.as_str()).unwrap_or(&0), content))
            }
            UserBlock::Text(_) => None,
        })
        .collect();
    results.sort_by_key(|(index, _)| *index);
    let mut next = results.into_iter();
    let mut text = String::new();
    for (i, block) in blocks.iter().enumerate() {
        if i > 0 {
            text.push_str("\n\n");
        }
        match block {
            UserBlock::Text(content) => text.push_str(content),
            UserBlock::ToolResult { .. } => {
                text.push_str("<tool_result>");
                text.push_str(next.next().expect("one result per result block").1);
                text.push_str("</tool_result>");
            }
        }
    }
    if text.is_empty() {
        Vec::new()
    } else {
        vec![Segment {
            text,
            control: false,
        }]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParseEvent {
    Content(String),
    CallStart {
        index: usize,
        id: String,
        namespace: Option<String>,
        name: String,
    },
    Arguments {
        index: usize,
        json: String,
    },
    CallEnd {
        index: usize,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseEnd {
    Complete,
    Broken { reason: String, raw: String },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Plain,
    Intro,
    Gap,
    Value,
    Tag,
    Closed,
    Broken,
}

pub struct StreamParser {
    tools: BTreeMap<String, (Option<String>, String)>,
    prefix: String,
    phase: Phase,
    from_value: bool,
    closing: bool,
    string: bool,
    active: bool,
    index: usize,
    parameters: BTreeSet<String>,
    pending: String,
    header: String,
    value: String,
    raw: String,
    reason: String,
}

impl StreamParser {
    pub fn new(tools: &[Tool], id_prefix: &str) -> Self {
        Self {
            tools: tools
                .iter()
                .map(|t| {
                    (
                        qualified(t.namespace.as_deref(), &t.name),
                        (t.namespace.clone(), t.name.clone()),
                    )
                })
                .collect(),
            prefix: id_prefix.to_owned(),
            phase: Phase::Plain,
            from_value: false,
            closing: false,
            string: false,
            active: false,
            index: 0,
            parameters: BTreeSet::new(),
            pending: String::new(),
            header: String::new(),
            value: String::new(),
            raw: String::new(),
            reason: String::new(),
        }
    }
    fn capture(&mut self, text: &str) {
        let mut limit = text.len().min(CAPTURE.saturating_sub(self.raw.len()));
        while !text.is_char_boundary(limit) {
            limit -= 1;
        }
        self.raw.push_str(&text[..limit]);
    }
    fn fail(&mut self, reason: &str) {
        self.phase = Phase::Broken;
        self.reason = reason.into();
    }
    fn args(&self, out: &mut Vec<ParseEvent>, json: &str) {
        if json.is_empty() {
            return;
        }
        if let Some(ParseEvent::Arguments { index, json: last }) = out.last_mut()
            && *index == self.index
        {
            last.push_str(json);
        } else {
            out.push(ParseEvent::Arguments {
                index: self.index,
                json: json.into(),
            });
        }
    }
    fn output_value(&mut self, out: &mut Vec<ParseEvent>, text: &str) {
        if self.string {
            let encoded = serde_json::to_string(text).expect("a string is serializable");
            self.args(out, &encoded[1..encoded.len() - 1]);
        } else if self.value.len() + text.len() <= MAX_JSON {
            self.value.push_str(text);
        } else {
            self.fail("JSON parameter exceeds the storage limit");
        }
    }
    fn ordinary(&mut self, text: &str, out: &mut Vec<ParseEvent>, plain: &mut String) {
        let mut input = text;
        let mut value_run = String::new();
        while let Some(ch) = input.chars().next() {
            let bytes = ch.len_utf8();
            let piece = &input[..bytes];
            input = &input[bytes..];
            if self.phase != Phase::Plain {
                self.capture(piece);
            }
            match self.phase {
                Phase::Plain => {
                    self.pending.push(ch);
                    while !INTRO.starts_with(&self.pending) {
                        let head = self.pending.chars().next().unwrap();
                        plain.push(head);
                        self.pending.drain(..head.len_utf8());
                    }
                }
                Phase::Intro => {
                    self.header.push(ch);
                    if self.header == HEADER {
                        self.header.clear();
                        self.phase = Phase::Gap;
                    } else if !HEADER.starts_with(&self.header) {
                        plain.push_str(&self.raw);
                        self.raw.clear();
                        self.header.clear();
                        self.phase = Phase::Plain;
                    }
                }
                Phase::Gap => match (self.pending.as_str(), ch) {
                    ("", '<') | ("<", '/') => self.pending.push(ch),
                    ("", c) if c.is_whitespace() => {}
                    _ => self.fail("unexpected text between DSML tags"),
                },
                Phase::Value => {
                    if self.pending == "<" && ch == '/' {
                        self.pending.push(ch);
                    } else {
                        value_run.push_str(&std::mem::take(&mut self.pending));
                        if ch == '<' {
                            self.pending.push(ch);
                        } else {
                            value_run.push(ch);
                        }
                    }
                }
                Phase::Tag => {
                    self.header.push(ch);
                    if self.header.len() > MAX_TAG {
                        self.fail("DSML tag exceeds the size limit");
                    } else if ch == '>' {
                        self.tag_complete(out);
                    }
                }
                Phase::Closed if !ch.is_whitespace() => self.fail("text after end of DSML block"),
                Phase::Closed | Phase::Broken => {}
            }
        }
        if !value_run.is_empty() {
            self.output_value(out, &value_run);
        }
    }
    fn tag_complete(&mut self, out: &mut Vec<ParseEvent>) {
        let header = std::mem::take(&mut self.header);
        if self.from_value {
            if !self.closing || header != " parameter>" {
                self.fail("unexpected tag in parameter value");
                return;
            }
            if self.string {
                self.args(out, "\"");
            } else {
                if serde_json::from_str::<Value>(&self.value).is_err() {
                    self.fail("invalid JSON parameter value");
                    return;
                }
                self.args(out, &spaced_json(&self.value));
            }
            self.value.clear();
            self.phase = Phase::Gap;
            return;
        }
        if !self.active {
            if self.closing && header == " calls>" {
                self.phase = Phase::Closed;
                return;
            }
            let name = (!self.closing)
                .then(|| header.strip_prefix(" invoke name=\""))
                .flatten()
                .and_then(|s| s.strip_suffix("\">"))
                .map(unxml);
            let Some(name) = name.filter(|s| !s.is_empty()) else {
                self.fail("invalid invoke tag");
                return;
            };
            let Some((namespace, name)) = self.tools.get(&name) else {
                self.fail("unknown tool name");
                return;
            };
            self.active = true;
            self.parameters.clear();
            out.push(ParseEvent::CallStart {
                index: self.index,
                id: format!("{}{}", self.prefix, self.index),
                namespace: namespace.clone(),
                name: name.clone(),
            });
            self.args(out, "{");
            self.phase = Phase::Gap;
        } else if self.closing && header == " invoke>" {
            self.args(out, "}");
            out.push(ParseEvent::CallEnd { index: self.index });
            self.index += 1;
            self.active = false;
            self.phase = Phase::Gap;
        } else {
            let parameter = (!self.closing)
                .then(|| header.strip_prefix(" parameter name=\""))
                .flatten()
                .and_then(|s| s.split_once("\" string=\""))
                .and_then(|(name, tail)| {
                    tail.strip_suffix("\">").map(|value| (unxml(name), value))
                });
            let Some((name, flag)) = parameter else {
                self.fail("invalid parameter tag");
                return;
            };
            if name.trim().is_empty()
                || !matches!(flag, "true" | "false")
                || self.parameters.len() >= 1024
            {
                self.fail("invalid parameter name, kind or count");
                return;
            }
            if !self.parameters.insert(name.clone()) {
                self.fail("duplicate parameter");
                return;
            }
            if self.parameters.len() > 1 {
                self.args(out, ", ");
            }
            let quoted = serde_json::to_string(&name).expect("a string is serializable");
            self.string = flag == "true";
            self.args(out, &quoted);
            self.args(out, if self.string { ": \"" } else { ": " });
            self.phase = Phase::Value;
        }
    }

    pub fn push(&mut self, piece: &str, control: bool) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        let mut plain = String::new();
        if control && piece == DSML {
            match self.phase {
                Phase::Plain if self.pending == INTRO => {
                    self.raw = std::mem::take(&mut self.pending);
                    self.capture(piece);
                    self.phase = Phase::Intro;
                }
                Phase::Plain => {
                    plain.push_str(&std::mem::take(&mut self.pending));
                    plain.push_str(piece);
                }
                Phase::Gap | Phase::Value if matches!(self.pending.as_str(), "<" | "</") => {
                    self.capture(piece);
                    self.closing = self.pending == "</";
                    self.pending.clear();
                    self.header.clear();
                    self.from_value = self.phase == Phase::Value;
                    self.phase = Phase::Tag;
                }
                _ => {
                    self.capture(piece);
                    self.fail("unexpected DSML control token");
                }
            }
        } else {
            self.ordinary(piece, &mut out, &mut plain);
        }
        if !plain.is_empty() {
            out.insert(0, ParseEvent::Content(plain));
        }
        out
    }

    pub fn finish(&mut self) -> (Vec<ParseEvent>, ParseEnd) {
        match self.phase {
            Phase::Plain => {
                let tail = std::mem::take(&mut self.pending);
                let out = if tail.is_empty() {
                    Vec::new()
                } else {
                    vec![ParseEvent::Content(tail)]
                };
                (out, ParseEnd::Complete)
            }
            Phase::Intro => {
                let raw = std::mem::take(&mut self.raw);
                self.phase = Phase::Plain;
                (vec![ParseEvent::Content(raw)], ParseEnd::Complete)
            }
            Phase::Closed => (Vec::new(), ParseEnd::Complete),
            _ => (
                Vec::new(),
                ParseEnd::Broken {
                    reason: if self.reason.is_empty() {
                        "incomplete DSML block".into()
                    } else {
                        self.reason.clone()
                    },
                    raw: std::mem::take(&mut self.raw),
                },
            ),
        }
    }
}
