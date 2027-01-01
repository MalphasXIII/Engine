pub mod client;
pub mod data;
pub mod markup;

use data::{Conversation, Message};

#[derive(Default)]
pub struct Session {
    pub active: Option<String>,
    generation: u64,
    running: bool,
}
impl Session {
    pub fn select(&mut self, id: String) {
        self.stop();
        self.active = Some(id);
    }
    pub fn start(
        &mut self,
        conversation: &mut Conversation,
        prompt: Option<String>,
        mode: &str,
    ) -> Option<u64> {
        if self.running || self.active.as_deref() != Some(&conversation.id) {
            return None;
        }
        if let Some(content) = prompt {
            if content.trim().is_empty() {
                return None;
            }
            conversation
                .messages
                .push(Message::new("user", content, mode));
        } else if conversation
            .messages
            .last()
            .is_some_and(|m| m.role == "assistant")
        {
            conversation.messages.pop();
        }
        if conversation
            .messages
            .last()
            .is_none_or(|m| m.role != "user")
        {
            return None;
        }
        conversation
            .messages
            .push(Message::new("assistant", String::new(), mode));
        self.generation = self.generation.wrapping_add(1);
        self.running = true;
        Some(self.generation)
    }
    pub fn apply(
        &self,
        id: u64,
        conversation: &mut Conversation,
        text: &str,
        reasoning: bool,
    ) -> bool {
        if !self.running
            || id != self.generation
            || self.active.as_deref() != Some(&conversation.id)
        {
            return false;
        }
        let Some(message) = conversation
            .messages
            .last_mut()
            .filter(|m| m.role == "assistant")
        else {
            return false;
        };
        if reasoning {
            message
                .reasoning
                .get_or_insert_with(String::new)
                .push_str(text);
        } else {
            message.content.push_str(text);
        }
        true
    }
    pub fn stop(&mut self) {
        self.running = false;
    }
}
