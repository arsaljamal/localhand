//! Talking to a model. `Model` is a trait so tests can script the replies;
//! `Ollama` talks to a local Ollama server.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String, // system, user, assistant, tool
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Message {
            role: role.into(),
            content: content.into(),
            tool_calls: vec![],
            tool_name: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// A tool described to the model.
#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

pub trait Model {
    fn chat(&mut self, messages: &[Message], tools: &[ToolSpec]) -> Result<Message>;
}

/// A model served by Ollama (http://localhost:11434 by default).
pub struct Ollama {
    pub base_url: String,
    pub model: String,
}

impl Model for Ollama {
    fn chat(&mut self, messages: &[Message], tools: &[ToolSpec]) -> Result<Message> {
        let tools: Vec<Value> = tools
            .iter()
            .map(|t| json!({"type": "function", "function": t}))
            .collect();
        let body =
            json!({"model": self.model, "messages": messages, "tools": tools, "stream": false});
        let url = format!("{}/api/chat", self.base_url.trim_end_matches('/'));
        let mut resp = ureq::post(&url)
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(600)))
            .http_status_as_error(false)
            .build()
            .send_json(&body)
            .with_context(|| {
                format!(
                    "could not reach Ollama at {} (is `ollama serve` running?)",
                    self.base_url
                )
            })?;
        let status = resp.status();
        let v: Value = resp
            .body_mut()
            .read_json()
            .context("reading Ollama's reply")?;
        if !status.is_success() {
            bail!(
                "Ollama said {}: {}",
                status,
                v.get("error")
                    .and_then(|e| e.as_str())
                    .unwrap_or("unknown error")
            );
        }
        let msg = v
            .get("message")
            .cloned()
            .context("Ollama's reply has no message")?;
        Ok(serde_json::from_value(msg)?)
    }
}
