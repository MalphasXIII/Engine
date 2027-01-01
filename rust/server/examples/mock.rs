use eng_server::*;
use std::io;
use std::sync::Arc;
use std::time::Duration;

struct Mock;
impl Engine for Mock {
    fn model_id(&self) -> String {
        "mock-local".into()
    }
    fn metrics(&self) -> Metrics {
        serde_json::from_value(serde_json::json!({"state":"idle","mode":"exact","context_tokens":0,"context_max":8192}))
            .expect("valid mock metrics")
    }
    fn generate(
        &self,
        req: &GenerateRequest,
        sink: &mut dyn FnMut(Event) -> Flow,
    ) -> Result<Finish, EngineError> {
        let prompt = req
            .messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or_default();
        let reply = format!("Moteur factice. Message reçu : {prompt}");
        let mut reason = FinishReason::Stop;
        if req.reasoning_effort.is_some()
            && sink(Event::Reasoning("Réflexion de démonstration.".into())) == Flow::Stop
        {
            reason = FinishReason::Cancelled;
        } else {
            for word in reply.split_inclusive(' ') {
                if sink(Event::Content(word.into())) == Flow::Stop {
                    reason = FinishReason::Cancelled;
                    break;
                }
                std::thread::sleep(Duration::from_millis(40));
            }
        }
        Ok(Finish {
            reason,
            prompt_tokens: 0,
            completion_tokens: 0,
        })
    }
}
fn main() -> io::Result<()> {
    // Optional: PORT DEVICE..., to open the Tailscale listener too.
    let mut args = std::env::args().skip(1);
    let tailnet = args.next().map(|port| Tailnet {
        port: port.parse().expect("port"),
        devices: args.map(|ip| ip.parse().expect("address")).collect(),
    });
    let config = ServerConfig {
        addr: ([127, 0, 0, 1], if tailnet.is_some() { 0 } else { 8080 }).into(),
        tailnet,
        ..Default::default()
    };
    let server = Server::start(config, Arc::new(Mock))?;
    println!(
        "Moteur factice sur http://{}. Entrée pour arrêter.",
        server.local_addr()
    );
    io::stdin().read_line(&mut String::new())?;
    server.shutdown();
    Ok(())
}
