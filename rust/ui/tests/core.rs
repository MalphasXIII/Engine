use eng_ui::Session;
use eng_ui::client::{Client, Endpoint, Sse, StreamEvent};
use eng_ui::data::{self, Conversation};
use eng_ui::markup::{self, Block, Inline};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;

#[test]
fn every_sse_split_and_truncated_stream() {
    let bytes = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"été\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"🌞 été\"}}]}\n\ndata: [DONE]\n\n".as_bytes();
    let expected = [
        StreamEvent::Reasoning("été".into()),
        StreamEvent::Content("🌞 été".into()),
        StreamEvent::Done,
    ];
    for cut in 0..=bytes.len() {
        let mut parser = Sse::default();
        let mut result = Vec::new();
        parser
            .feed(&bytes[..cut], |event| result.push(event))
            .unwrap();
        parser
            .feed(&bytes[cut..], |event| result.push(event))
            .unwrap();
        parser.finish().unwrap();
        assert_eq!(result, expected);
    }
    let mut parser = Sse::default();
    parser.feed(&bytes[..bytes.len() - 3], |_| {}).unwrap();
    assert!(parser.finish().is_err());
    assert!(
        Sse::default()
            .feed(b"data: {\"error\":{\"code\":\"fault\"}}\n\n", |_| {})
            .is_err()
    );
}
#[test]
fn http_chunks_and_local_endpoint() {
    assert!(Endpoint::parse("http://192.0.2.1:8080").is_err());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = Endpoint::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
    let connection = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(socket.try_clone().unwrap());
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            assert!(!line.is_empty());
        }
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            .unwrap();
        for piece in "data: {\"choices\":[{\"delta\":{\"content\":\"🌞\"}}]}\n\ndata: [DONE]\n\n"
            .as_bytes()
            .chunks(2)
        {
            let mut chunk = format!("{:x}\r\n", piece.len()).into_bytes();
            chunk.extend_from_slice(piece);
            chunk.extend_from_slice(b"\r\n");
            if socket.write_all(&chunk).is_err() {
                return;
            }
        }
        // The client may close as soon as it has read [DONE].
        let _ = socket.write_all(b"0\r\n\r\n");
    });
    let client = Client::new(endpoint, None).unwrap();
    let mut events = Vec::new();
    client
        .request("/health", None, |_| Ok(()))
        .unwrap()
        .events(|e| events.push(e))
        .unwrap();
    assert_eq!(
        events,
        vec![StreamEvent::Content("🌞".into()), StreamEvent::Done]
    );
    connection.join().unwrap();
}
#[test]
fn conversation_and_session() {
    let root = std::env::temp_dir().join(format!("eng-ui-{}", data::new_id()));
    let mut c = Conversation {
        version: 1,
        id: data::new_id(),
        title: "été".into(),
        created: 0,
        updated: 1,
        messages: vec![],
    };
    let mut session = Session::default();
    session.select(c.id.clone());
    let id = session
        .start(&mut c, Some("bonjour".into()), "exact")
        .unwrap();
    assert!(session.apply(id, &mut c, "é", false));
    session.stop();
    assert!(!session.apply(id, &mut c, "x", false));
    let id = session.start(&mut c, None, "approx").unwrap();
    assert!(session.apply(id, &mut c, "réponse", false));
    session.select(data::new_id());
    assert!(!session.apply(id, &mut c, "y", false));
    data::save_conversation(&root, &c).unwrap();
    let path = root.join("conversations").join(format!("{}.json", c.id));
    assert_eq!(
        data::load_conversation(&path).unwrap().messages[1].content,
        "réponse"
    );
    let original = std::fs::read(&path).unwrap();
    std::fs::write(path.with_extension("tmp"), b"{interrupted").unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), original);
    let future = br#"{"version":2}"#;
    std::fs::write(&path, future).unwrap();
    assert!(data::load_conversation(&path).is_err());
    assert!(data::save_conversation(&root, &c).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), future);
    c.id = "..\\bad".into();
    assert!(data::save_conversation(&root, &c).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn markup_incremental_and_random() {
    let markdown = "# Titre\n- **gras** *italique* `a`\n```rs\ncode\n```";
    let blocks = markup::parse(markdown);
    assert!(matches!(blocks[0], Block::Heading(1, _)));
    assert!(matches!(blocks[1], Block::ListItem(ref runs) if runs.contains(&Inline::Bold("gras"))));
    assert!(matches!(blocks[2], Block::Code { closed: true, .. }));
    let mut incremental = String::new();
    for c in markdown.chars() {
        incremental.push(c);
        let _ = markup::parse(&incremental);
    }
    assert_eq!(markup::parse(&incremental), blocks);
    assert!(matches!(
        markup::parse("```\nabc")[0],
        Block::Code { closed: false, .. }
    ));
    let alphabet = ['#', '*', '-', '`', ' ', 'é', '🌞', '\n'];
    let mut seed = 25_u64;
    for n in 0..10000 {
        let input: String = (0..n % 100)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                alphabet[(seed >> 61) as usize]
            })
            .collect();
        let _ = markup::parse(&input);
    }
}
#[test]
fn model_in_memory() {
    use eng_ui::client::loaded_model;
    use serde_json::json;
    let one = json!({"data":[{"id":"a"}]});
    assert_eq!(loaded_model(&one), Some("a"));
    let two = json!({"data":[{"id":"a","x_loaded":false},{"id":"b","x_loaded":true}]});
    assert_eq!(loaded_model(&two), Some("b"));
    assert_eq!(loaded_model(&json!({"data":[]})), None);
    assert_eq!(loaded_model(&json!({})), None);
}
