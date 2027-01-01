//! Conversation format of NemoChonk, written from the chat template stored in its GGUF file.
//!
//! The whole prompt is rendered here, control tokens apart from ordinary text: the same letters typed by a
//! user, returned by a tool or put in a tool description never become a control token.
use crate::{Segment, dump, segment};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speaker {
    System,
    User,
    Assistant,
    Tool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    High,
    Max,
}
impl Effort {
    fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// JSON text, passed on as it is.
    pub arguments: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub speaker: Speaker,
    pub content: String,
    /// Assistant only.
    pub reasoning: String,
    /// Assistant only.
    pub calls: Vec<Call>,
    /// Tool only: id of the call this answers.
    pub answers: Option<String>,
}

/// `tools`: OpenAI entries, `{"type":"function","function":{"name",…}}`.
pub fn render(turns: &[Turn], tools: &[Value], effort: Effort) -> Vec<Segment> {
    let mut out = Vec::new();
    segment(&mut out, "<s>", true);
    let mut first_user = true;
    // Text already written in this block: the next message is separated from it.
    let mut joined = false;
    let mut calls: Vec<&Call> = Vec::new();
    let mut results: Vec<&Turn> = Vec::new();
    for (i, turn) in turns.iter().enumerate() {
        let first = i == 0 || turns[i - 1].speaker != turn.speaker;
        let last = turns.get(i + 1).is_none_or(|t| t.speaker != turn.speaker);
        if first || turn.speaker == Speaker::System {
            joined = false;
        }
        match turn.speaker {
            Speaker::System => {
                segment(&mut out, "[SYSTEM_PROMPT]", true);
                body(&mut out, &turn.content, &mut joined);
                segment(&mut out, "[/SYSTEM_PROMPT]", true);
            }
            Speaker::User => {
                if std::mem::take(&mut first_user) {
                    settings(&mut out, tools, effort);
                }
                if first {
                    segment(&mut out, "[INST]", true);
                }
                body(&mut out, &turn.content, &mut joined);
                if last {
                    segment(&mut out, "[/INST]", true);
                }
            }
            Speaker::Assistant => {
                if !turn.reasoning.is_empty() {
                    segment(&mut out, "[THINK]", true);
                    segment(&mut out, &turn.reasoning, false);
                    segment(&mut out, "[/THINK]", true);
                    joined = false;
                }
                body(&mut out, &turn.content, &mut joined);
                if first {
                    calls.clear();
                }
                calls.extend(&turn.calls);
                if last {
                    for call in &calls {
                        segment(&mut out, "[TOOL_CALLS]", true);
                        segment(&mut out, &call.name, false);
                        segment(&mut out, "[ARGS]", true);
                        let empty = call.arguments.is_empty();
                        segment(&mut out, if empty { "{}" } else { &call.arguments }, false);
                    }
                    segment(&mut out, "</s>", true);
                }
            }
            Speaker::Tool => {
                results.push(turn);
                if last {
                    // In the order of the calls, then the ones that answer no known call.
                    let place = |t: &&Turn| {
                        let id = t.answers.as_deref();
                        calls
                            .iter()
                            .position(|c| Some(c.id.as_str()) == id)
                            .unwrap_or(calls.len())
                    };
                    results.sort_by_key(place);
                    for result in results.drain(..) {
                        segment(&mut out, "[TOOL_RESULTS]", true);
                        segment(&mut out, &result.content, false);
                        segment(&mut out, "[/TOOL_RESULTS]", true);
                    }
                    calls.clear();
                }
            }
        }
    }
    out
}
fn body(out: &mut Vec<Segment>, content: &str, joined: &mut bool) {
    if content.is_empty() {
        return;
    }
    if *joined {
        segment(out, "\n\n", false);
    }
    segment(out, content, false);
    *joined = true;
}
fn settings(out: &mut Vec<Segment>, tools: &[Value], effort: Effort) {
    if !tools.is_empty() {
        let list: Vec<_> = tools
            .iter()
            .map(|tool| {
                let function = &tool["function"];
                let or = |key: &str, other: Value| match &function[key] {
                    Value::Null => other,
                    value => value.clone(),
                };
                dump(&json!({"type":"function","function":{
                    "name":function["name"],"description":or("description", json!("")),
                    "parameters":or("parameters", json!({}))}}))
            })
            .collect();
        segment(out, "[AVAILABLE_TOOLS]", true);
        segment(out, &format!("[{}]", list.join(", ")), false);
        segment(out, "[/AVAILABLE_TOOLS]", true);
    }
    segment(out, "[MODEL_SETTINGS]", true);
    let text = format!("{{\"reasoning_effort\": \"{}\"}}", effort.name());
    segment(out, &text, false);
    segment(out, "[/MODEL_SETTINGS]", true);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Text(String),
    /// A call starts; its arguments follow, until the next call or the end.
    Call(String),
    Arguments(String),
}
enum Place {
    Text,
    Name(String),
    Arguments { any: bool },
}
/// Reads what the model writes after its reasoning: `[TOOL_CALLS]name[ARGS]{…}`, as many times as needed.
pub struct CallReader(Place);
impl Default for CallReader {
    fn default() -> Self {
        Self(Place::Text)
    }
}
impl CallReader {
    /// `control`: the text is one control token, as opposed to the same letters written as text.
    pub fn push(&mut self, text: &str, control: bool) -> Option<Piece> {
        match (control, text) {
            (true, "[TOOL_CALLS]") => {
                let piece = self.end();
                self.0 = Place::Name(String::new());
                piece
            }
            (true, "[ARGS]") => {
                let Place::Name(name) = &self.0 else {
                    return None;
                };
                if name.trim().is_empty() {
                    return self.end();
                }
                let piece = Piece::Call(name.trim().into());
                self.0 = Place::Arguments { any: false };
                Some(piece)
            }
            (true, _) => None,
            (false, _) => match &mut self.0 {
                Place::Text => Some(Piece::Text(text.into())),
                Place::Name(name) => {
                    name.push_str(text);
                    None
                }
                Place::Arguments { any } => {
                    *any |= !text.trim().is_empty();
                    Some(Piece::Arguments(text.into()))
                }
            },
        }
    }
    /// To call once the model has stopped. A call cut before its arguments comes back as text.
    pub fn end(&mut self) -> Option<Piece> {
        match std::mem::replace(&mut self.0, Place::Text) {
            Place::Name(name) => Some(Piece::Text(format!("[TOOL_CALLS]{name}"))),
            Place::Arguments { any: false } => Some(Piece::Arguments("{}".into())),
            _ => None,
        }
    }
}
