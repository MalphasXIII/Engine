//! Second listener, reachable through Tailscale only.
//!
//! It is bound to the Tailscale address of this computer, never to a wildcard, and it answers only the
//! listed devices. Tailscale ties each address to a device key, so the source address identifies the device.
use crate::{Door, Shared, accept_until};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

const RECHECK: Duration = Duration::from_secs(3);
/// Leaves most of the connections to the window on this computer.
const MAX_CONNECTIONS: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tailnet {
    pub port: u16,
    /// Tailscale addresses of the devices allowed to connect. At least one.
    pub devices: Vec<IpAddr>,
}
impl Tailnet {
    pub fn valid(&self) -> bool {
        self.port != 0 && !self.devices.is_empty() && self.devices.iter().all(|ip| in_tailnet(*ip))
    }
}

/// The ranges Tailscale gives addresses from: 100.64.0.0/10 and fd7a:115c:a1e0::/48.
pub(crate) fn in_tailnet(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => ip.octets()[0] == 100 && ip.octets()[1] & 0xc0 == 64,
        IpAddr::V6(ip) => ip.segments()[..3] == [0xfd7a, 0x115c, 0xa1e0],
    }
}

/// Address this computer uses to reach a listed device. None while Tailscale is down.
/// Connecting a UDP socket only picks a route, no packet leaves.
pub(crate) fn own_address(devices: &[IpAddr]) -> Option<IpAddr> {
    devices.iter().find_map(|device| {
        let any: IpAddr = if device.is_ipv4() {
            Ipv4Addr::UNSPECIFIED.into()
        } else {
            Ipv6Addr::UNSPECIFIED.into()
        };
        let socket = UdpSocket::bind((any, 0)).ok()?;
        socket.connect((*device, 9)).ok()?;
        let ip = socket.local_addr().ok()?.ip();
        in_tailnet(ip).then_some(ip)
    })
}

/// Follows Tailscale as it comes and goes, until the server stops.
pub(crate) fn run(state: &Arc<Shared>, tailnet: &Tailnet, find: fn(&[IpAddr]) -> Option<IpAddr>) {
    while !state.stopped.load(Ordering::Acquire) {
        if let Some(ip) = find(&tailnet.devices)
            && let Ok(listener) = TcpListener::bind((ip, tailnet.port))
            && listener.set_nonblocking(true).is_ok()
            && let Ok(addr) = listener.local_addr()
        {
            publish(state, Some(addr));
            let door = Door { addr, remote: true };
            let mut checked = Instant::now();
            accept_until(state, &listener, door, MAX_CONNECTIONS, &mut || {
                if checked.elapsed() < RECHECK {
                    return true;
                }
                checked = Instant::now();
                find(&tailnet.devices) == Some(ip)
            });
            publish(state, None);
        }
        if !state.stopped.load(Ordering::Acquire) {
            thread::park_timeout(RECHECK);
        }
    }
}
fn publish(state: &Shared, addr: Option<SocketAddr>) {
    *state.tailnet_addr.lock().unwrap() = addr;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, EngineError, Event, Finish, FinishReason, Flow, GenerateRequest, Metrics, Server,
        ServerConfig,
    };
    use std::io::{Read, Write};
    use std::net::TcpStream;

    struct Mock;
    impl Engine for Mock {
        fn model_id(&self) -> String {
            "test".into()
        }
        fn metrics(&self) -> Metrics {
            serde_json::from_value(serde_json::json!(
                {"state":"idle","mode":"exact","context_tokens":0,"context_max":256}
            ))
            .unwrap()
        }
        fn generate(
            &self,
            _: &GenerateRequest,
            sink: &mut dyn FnMut(Event) -> Flow,
        ) -> Result<Finish, EngineError> {
            sink(Event::Content("bonjour".into()));
            Ok(Finish {
                reason: FinishReason::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
            })
        }
    }
    fn free_port() -> u16 {
        let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        probe.local_addr().unwrap().port()
    }
    /// The loopback stands in for the Tailscale address: same code, other address finder.
    fn start(device: &str, key: Option<&str>) -> (Server, SocketAddr) {
        let config = ServerConfig {
            addr: ([127, 0, 0, 1], 0).into(),
            api_key: key.map(Into::into),
            allowed_origins: vec!["http://localhost:9000".into()],
            tailnet: Some(Tailnet {
                port: free_port(),
                devices: vec![device.parse().unwrap()],
            }),
            ..Default::default()
        };
        let server =
            Server::launch(config, Arc::new(Mock), |_| Some([127, 0, 0, 1].into())).unwrap();
        let limit = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(addr) = server.tailnet_addr() {
                return (server, addr);
            }
            assert!(Instant::now() < limit, "the second listener never opened");
            thread::sleep(Duration::from_millis(5));
        }
    }
    fn ask(addr: SocketAddr, line: &str, host: &str, extra: &str, body: &str) -> String {
        let mut tcp = TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        // A refused device is cut off, possibly while it is still writing.
        let _ = write!(
            tcp,
            "{line} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n{body}",
            body.len()
        );
        let mut answer = Vec::new();
        let _ = tcp.read_to_end(&mut answer);
        String::from_utf8(answer).unwrap()
    }

    #[test]
    fn ranges() {
        for ip in [
            "100.64.0.0",
            "100.100.0.5",
            "100.127.255.255",
            "fd7a:115c:a1e0::1",
        ] {
            assert!(in_tailnet(ip.parse().unwrap()), "{ip}");
        }
        for ip in [
            "100.63.255.255",
            "100.128.0.0",
            "192.168.0.2",
            "127.0.0.1",
            "0.0.0.0",
            "::",
            "fd7a:115c:a1e1::1",
        ] {
            assert!(!in_tailnet(ip.parse().unwrap()), "{ip}");
        }
        assert_eq!(own_address(&["127.0.0.1".parse().unwrap()]), None);
    }
    #[test]
    fn refuses_a_useless_or_open_configuration() {
        for (port, devices) in [
            (0, vec!["100.100.0.5"]),
            (18080, vec![]),
            (18080, vec!["192.168.0.3"]),
        ] {
            let config = ServerConfig {
                addr: ([127, 0, 0, 1], 0).into(),
                tailnet: Some(Tailnet {
                    port,
                    devices: devices.iter().map(|ip| ip.parse().unwrap()).collect(),
                }),
                ..Default::default()
            };
            assert!(Server::start(config, Arc::new(Mock)).is_err());
        }
    }
    #[test]
    fn listed_device_gets_the_model_and_nothing_else() {
        let (server, addr) = start("127.0.0.1", None);
        let host = addr.to_string();
        let body = r#"{"model":"test","messages":[{"role":"user","content":"x"}]}"#;
        let reply = ask(addr, "POST /v1/chat/completions", &host, "", body);
        assert!(
            reply.starts_with("HTTP/1.1 200") && reply.contains("bonjour"),
            "{reply}"
        );
        for path in ["/v1/models", "/health"] {
            let reply = ask(addr, &format!("GET {path}"), &host, "", "");
            assert!(reply.starts_with("HTTP/1.1 200"), "{path}: {reply}");
        }
        for path in ["/metrics", "/x/models/load"] {
            let reply = ask(addr, &format!("GET {path}"), &host, "", "");
            assert!(reply.starts_with("HTTP/1.1 404"), "{path}: {reply}");
        }
        // No browser page, even one the local listener accepts, and no other name for this computer.
        let origin = "Origin: http://localhost:9000\r\n";
        assert!(ask(addr, "GET /v1/models", &host, origin, "").starts_with("HTTP/1.1 403"));
        for wrong in [
            "example.com".to_owned(),
            format!("localhost:{}", addr.port()),
        ] {
            assert!(ask(addr, "GET /v1/models", &wrong, "", "").starts_with("HTTP/1.1 403"));
        }
        // The local listener is unchanged.
        let local = server.local_addr();
        let reply = ask(local, "GET /metrics", &local.to_string(), origin, "");
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        server.shutdown();
        assert!(TcpStream::connect(addr).is_err());
    }
    #[test]
    fn a_client_set_up_for_another_server_works() {
        let (server, addr) = start("127.0.0.1", None);
        let body = r#"{"model":"another","messages":[{"role":"user","content":"x"}]}"#;
        let own = std::env::var("COMPUTERNAME")
            .unwrap_or_default()
            .to_lowercase();
        let port = addr.port();
        for host in [
            addr.to_string(),
            format!("{own}:{port}"),
            format!("{own}.tail1.ts.net:{port}"),
        ] {
            let reply = ask(addr, "POST /v1/chat/completions", &host, "", body);
            assert!(reply.starts_with("HTTP/1.1 200"), "{host}: {reply}");
        }
        for host in [
            format!("{own}.example.com:{port}"),
            format!("{own}x:{port}"),
            own,
        ] {
            let reply = ask(addr, "POST /v1/chat/completions", &host, "", body);
            assert!(reply.starts_with("HTTP/1.1 403"), "{host}: {reply}");
        }
        let local = server.local_addr();
        let reply = ask(
            local,
            "POST /v1/chat/completions",
            &local.to_string(),
            "",
            body,
        );
        assert!(reply.starts_with("HTTP/1.1 404"), "{reply}");
    }
    #[test]
    fn unlisted_device_gets_no_byte() {
        let (_server, addr) = start("100.100.0.5", None);
        assert_eq!(ask(addr, "GET /health", &addr.to_string(), "", ""), "");
    }
    #[test]
    fn key_applies_when_set() {
        let (_server, addr) = start("127.0.0.1", Some("secret"));
        let host = addr.to_string();
        assert!(ask(addr, "GET /v1/models", &host, "", "").starts_with("HTTP/1.1 401"));
        let good = ask(
            addr,
            "GET /v1/models",
            &host,
            "Authorization: Bearer secret\r\n",
            "",
        );
        assert!(good.starts_with("HTTP/1.1 200"), "{good}");
    }
}
