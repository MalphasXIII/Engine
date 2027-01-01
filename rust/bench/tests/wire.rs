use eng_bench::{RunOptions, run};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

fn respond(mut stream: TcpStream) {
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let path = line.split_whitespace().nth(1).unwrap().to_owned();
    let mut length: usize = 0;
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" {
            break;
        }
        assert!(!line.is_empty());
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap();
        }
    }
    let mut bytes = vec![0; length];
    reader.read_exact(&mut bytes).unwrap();
    if path == "/v1/chat/completions" {
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let data = "data: {\"choices\":[{\"delta\":{\"content\":\"été 42\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":31,\"completion_tokens\":3},\"choices\":[]}\n\ndata: [DONE]\n\n";
        for piece in data.as_bytes().chunks(4) {
            write!(stream, "{:x}\r\n", piece.len()).unwrap();
            stream.write_all(piece).unwrap();
            stream.write_all(b"\r\n").unwrap();
        }
        let _ = stream.write_all(b"0\r\n\r\n");
    } else {
        let data = if path == "/v1/models" {
            json!({"data":[{"id":"mock-bench"}]})
        } else {
            json!({"decode_tps":null,"state":"idle"})
        }
        .to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
            data.len()
        )
        .unwrap();
    }
}

#[test]
fn mock_server_report_and_usage() {
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        for _ in 0..3 {
            let client = socket.accept().unwrap().0;
            respond(client);
        }
    });
    let directory = std::env::temp_dir().join(format!("eng-bench-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let suite = directory.join("suite.json");
    std::fs::write(&suite,json!({"version":1,"name":"mock","warmup":0,"repeat":1,"cases":[{"id":"answer","kind":"quality",
        "prompt":"fixture","max_tokens":20,"temperature":0,"check":{"type":"number","expected":42}}]}).to_string()).unwrap();
    assert!(
        run(RunOptions {
            suite: &suite,
            out: &directory,
            url: &url,
            mode: "exact",
            repeat: None,
            label: "factice"
        })
        .unwrap()
    );
    let report: Value =
        serde_json::from_slice(&std::fs::read(directory.join("report.json")).unwrap()).unwrap();
    let measured = &report["cases"][0]["runs"][0];
    assert_eq!(measured["prompt_tokens"], 31);
    assert_eq!(measured["completion_tokens"], 3);
    assert_eq!(measured["passed"], true);
    assert!(measured["client_decode_tps"].is_null());
    server.join().unwrap();
    std::fs::remove_dir_all(directory).unwrap();
}
