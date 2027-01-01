use crate::{GenerateRequest, Message, Role, ToolCall};
use serde_json::{Map, Value, json};

pub(crate) struct Error {
    pub status: u16,
    pub code: &'static str,
    pub message: &'static str,
    pub param: Option<&'static str>,
}
impl Error {
    pub fn new(status: u16, code: &'static str, message: &'static str) -> Self {
        Self {
            status,
            code,
            message,
            param: None,
        }
    }
    pub fn field(code: &'static str, param: &'static str) -> Self {
        Self {
            status: 400,
            code,
            message: "Invalid or unsupported request field",
            param: Some(param),
        }
    }
    pub fn body(&self) -> Value {
        let kind = match self.status {
            429 => "rate_limit_error",
            500.. => "server_error",
            _ => "invalid_request_error",
        };
        json!({"error":{"message":self.message,"type":kind,"param":self.param,"code":self.code}})
    }
}
pub(crate) struct Chat {
    pub request: GenerateRequest,
    pub stream: bool,
    pub usage: bool,
    pub stops: Vec<String>,
}
/// `model`: the name to insist on, if any. `with_tools`: whether the engine can use tools.
pub(crate) fn parse(data: &[u8], model: Option<&str>, with_tools: bool) -> Result<Chat, Error> {
    let mut v: Value = serde_json::from_slice(data)
        .map_err(|_| Error::new(400, "invalid_json", "Invalid JSON"))?;
    let field = |name| Error::field("invalid_parameter", name);
    // Several clients send null for a field they leave out.
    if let Some(fields) = v.as_object_mut() {
        fields.retain(|_, value| !value.is_null());
    }
    let obj = v
        .as_object()
        .ok_or_else(|| Error::new(400, "invalid_json", "Expected an object"))?;
    let m = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| field("model"))?;
    if model.is_some_and(|model| m != model) {
        return Err(Error::new(404, "model_not_found", "Model not found"));
    }
    let refused = if with_tools { "function_call" } else { "tools" };
    for key in [refused, "functions", "n"] {
        if obj
            .get(key)
            .is_some_and(|v| key != "n" || v.as_u64() != Some(1))
        {
            return Err(Error::field("unsupported_parameter", key));
        }
    }
    let tools = if with_tools {
        parse_tools(obj)?
    } else {
        Vec::new()
    };
    let source = v["messages"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| field("messages"))?;
    let mut messages = Vec::with_capacity(source.len());
    for message in source {
        let role = match message["role"].as_str() {
            Some("system") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            _ => return Err(field("messages")),
        };
        let tool_calls = match &message["tool_calls"] {
            Value::Null => Vec::new(),
            Value::Array(calls) if role == Role::Assistant => calls
                .iter()
                .map(parse_call)
                .collect::<Option<_>>()
                .ok_or_else(|| field("messages.tool_calls"))?,
            _ => return Err(field("messages.tool_calls")),
        };
        let tool_call_id = match message["tool_call_id"].as_str() {
            Some(id) if role == Role::Tool => Some(id.to_owned()),
            None if role == Role::Tool => return Err(field("messages.tool_call_id")),
            _ => None,
        };
        if !with_tools && (role == Role::Tool || !tool_calls.is_empty()) {
            return Err(Error::field("unsupported_parameter", "messages"));
        }
        let content = match &message["content"] {
            Value::Null if !tool_calls.is_empty() => String::new(),
            Value::String(s) => s.clone(),
            Value::Array(parts) => {
                let mut text = String::new();
                for part in parts {
                    if part["type"].as_str() != Some("text") {
                        return Err(Error::field("unsupported_parameter", "content"));
                    }
                    text.push_str(part["text"].as_str().ok_or_else(|| field("content"))?);
                }
                text
            }
            _ => return Err(field("content")),
        };
        let reasoning =
            if let Some(value) = message.get("reasoning_content").filter(|v| !v.is_null()) {
                if role != Role::Assistant {
                    return Err(field("reasoning_content"));
                }
                Some(
                    value
                        .as_str()
                        .ok_or_else(|| field("reasoning_content"))?
                        .to_owned(),
                )
            } else {
                None
            };
        messages.push(Message {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        });
    }
    let bool_field = |key, value: Option<&Value>| {
        value.map_or(Ok(false), |x| x.as_bool().ok_or_else(|| field(key)))
    };
    let stream = bool_field("stream", obj.get("stream"))?;
    let usage = if let Some(options) = obj.get("stream_options") {
        let options = options.as_object().ok_or_else(|| field("stream_options"))?;
        bool_field("stream_options.include_usage", options.get("include_usage"))?
    } else {
        false
    };
    let number = |name| {
        obj.get(name)
            .map_or(Ok(1.0), |x| x.as_f64().ok_or_else(|| field(name)))
    };
    let temperature = number("temperature")?;
    let top_p = number("top_p")?;
    if !(0.0..=2.0).contains(&temperature) {
        return Err(field("temperature"));
    }
    if !(top_p > 0.0 && top_p <= 1.0 && top_p as f32 > 0.0) {
        return Err(field("top_p"));
    }
    let mut max_tokens = None;
    for key in ["max_tokens", "max_completion_tokens"] {
        if let Some(x) = obj.get(key) {
            let n = x
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| field(key))?;
            if max_tokens.is_some_and(|m| m != n) {
                return Err(field(key));
            }
            max_tokens = Some(n);
        }
    }
    let seed = obj
        .get("seed")
        .map(|x| x.as_u64().ok_or_else(|| field("seed")))
        .transpose()?;
    let reasoning_effort = match obj.get("reasoning_effort") {
        None => Some(75),
        Some(x) => match x.as_str() {
            Some("none") => None,
            Some("minimal" | "low") => Some(50),
            Some("medium" | "high") => Some(75),
            Some("xhigh" | "max") => Some(100),
            _ => Some(
                x.as_u64()
                    .filter(|n| (1..=100).contains(n))
                    .ok_or_else(|| field("reasoning_effort"))? as u8,
            ),
        },
    };
    let mode = obj
        .get("x_mode")
        .map(|x| serde_json::from_value(x.clone()).map_err(|_| field("x_mode")))
        .transpose()?;
    let stops = match obj.get("stop") {
        None => Vec::new(),
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) if (1..=4).contains(&a.len()) => a
            .iter()
            .map(|x| {
                x.as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .ok_or_else(|| field("stop"))
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(field("stop")),
    };
    Ok(Chat {
        request: GenerateRequest {
            messages,
            mode,
            temperature: temperature as f32,
            top_p: top_p as f32,
            max_tokens,
            seed,
            reasoning_effort,
            tools,
        },
        stream,
        usage,
        stops,
    })
}

/// Nothing can force the model to call a tool, so a request that demands it is refused.
fn parse_tools(obj: &Map<String, Value>) -> Result<Vec<Value>, Error> {
    let choice = obj.get("tool_choice").map_or(Some("auto"), Value::as_str);
    if !matches!(choice, Some("auto" | "none")) {
        return Err(Error::field("unsupported_parameter", "tool_choice"));
    }
    let Some(tools) = obj.get("tools") else {
        return Ok(Vec::new());
    };
    let valid = |tool: &Value| {
        let function = &tool["function"];
        tool["type"] == "function"
            && function["name"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty())
            && (function["description"].is_null() || function["description"].is_string())
            && (function["parameters"].is_null() || function["parameters"].is_object())
    };
    let tools = tools
        .as_array()
        .filter(|tools| tools.iter().all(valid))
        .ok_or_else(|| Error::field("invalid_parameter", "tools"))?;
    if !tools.is_empty() && obj.get("parallel_tool_calls") == Some(&Value::Bool(false)) {
        return Err(Error::field("unsupported_parameter", "parallel_tool_calls"));
    }
    Ok(if choice == Some("none") {
        Vec::new()
    } else {
        tools.clone()
    })
}
fn parse_call(call: &Value) -> Option<ToolCall> {
    let function = &call["function"];
    Some(ToolCall {
        id: call["id"].as_str()?.into(),
        name: function["name"].as_str().filter(|s| !s.is_empty())?.into(),
        arguments: function["arguments"].as_str()?.into(),
    })
}

#[derive(Default)]
pub(crate) struct StopFilter {
    pub tail: String,
    pub stopped: bool,
}
impl StopFilter {
    pub fn push(&mut self, text: String, stops: &[String]) -> String {
        if stops.is_empty() {
            return text;
        }
        if self.tail.is_empty() {
            self.tail = text;
        } else {
            self.tail.push_str(&text);
        }
        if let Some(index) = stops.iter().filter_map(|s| self.tail.find(s)).min() {
            self.tail.truncate(index);
            self.stopped = true;
            return std::mem::take(&mut self.tail);
        }
        let mut hold = 0;
        for stop in stops {
            for (n, _) in stop.char_indices().skip(1) {
                if n > hold && self.tail.ends_with(&stop[..n]) {
                    hold = n;
                }
            }
        }
        if hold == 0 {
            return std::mem::take(&mut self.tail);
        }
        let pending = self.tail.split_off(self.tail.len() - hold);
        std::mem::replace(&mut self.tail, pending)
    }
}
