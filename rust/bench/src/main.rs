use eng_bench::{RunOptions, compare, markdown, run};
use serde_json::Value;
use std::path::Path;
fn report(path: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let data: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    if data["version"] != 1 || !data["cases"].is_array() {
        return Err("Rapport invalide".into());
    }
    Ok(data)
}
fn command(args: &[String]) -> Result<i32, Box<dyn std::error::Error>> {
    let args = args.iter().map(String::as_str).collect::<Vec<_>>();
    match args.as_slice() {
        ["run", rest @ ..] => {
            let (mut suite, mut out, mut url, mut mode, mut label, mut repeat) =
                (None, None, "http://127.0.0.1:8080", "exact", "", None);
            let (options, remainder) = rest.as_chunks::<2>();
            for pair in options {
                match pair {
                    ["--suite", value] => suite = Some(*value),
                    ["--out", value] => out = Some(*value),
                    ["--url", value] => url = value,
                    ["--mode", value] => mode = value,
                    ["--label", value] => label = value,
                    ["--repeat", value] => match value.parse::<usize>() {
                        Ok(n) => repeat = Some(n),
                        Err(_) => return Ok(2),
                    },
                    _ => return Ok(2),
                }
            }
            if !remainder.is_empty()
                || suite.is_none()
                || out.is_none()
                || !matches!(mode, "exact" | "performance" | "approx")
                || repeat == Some(0)
                || eng_bench::client::Endpoint::parse(url).is_err()
            {
                return Ok(2);
            }
            Ok(
                if run(RunOptions {
                    suite: Path::new(suite.unwrap()),
                    out: Path::new(out.unwrap()),
                    url,
                    mode,
                    repeat,
                    label,
                })? {
                    0
                } else {
                    1
                },
            )
        }
        ["compare", left, right, tail @ ..] => {
            let threshold = match tail {
                [] => None,
                ["--fail-if-slower", n] => match n.parse::<f64>() {
                    Ok(n) => Some(n),
                    Err(_) => return Ok(2),
                },
                _ => return Ok(2),
            };
            if threshold.is_some_and(|n| !n.is_finite() || n < 0.) {
                return Ok(2);
            }
            let (text, success) = compare(&report(left)?, &report(right)?, threshold)?;
            print!("{text}");
            Ok(if success { 0 } else { 1 })
        }
        ["report", paths @ ..] if !paths.is_empty() => {
            let reports = paths
                .iter()
                .map(|p| report(p))
                .collect::<Result<Vec<_>, _>>()?;
            print!("{}", markdown(&reports));
            Ok(0)
        }
        _ => Ok(2),
    }
}
fn main() {
    match command(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
