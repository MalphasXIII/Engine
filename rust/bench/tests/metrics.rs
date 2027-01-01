use eng_bench::{Check, Suite, Timing, compare, markdown};
use serde_json::json;

#[test]
fn injected_event_timing() {
    let mut time = Timing::default();
    assert_eq!(time.rate(None), None);
    time.arrival(20.);
    time.arrival(100.);
    assert_eq!(time.rate(Some(1)), None);
    assert_eq!(time.rate(Some(5)), Some(50.));
}

#[test]
fn quality_checks() {
    assert!(Check::Number(42.).passes("Calcul de 8 + 34 : 42."));
    assert!(!Check::Number(42.).passes("42 ou 41 ?"));
    assert!(Check::Exact("Lac bleu".into()).passes("LAC\n Bleu "));
    assert!(!Check::Exact("lac bleu".into()).passes("le lac bleu"));
    assert!(Check::ContainsAll(vec!["bleu".into(), "vert".into()]).passes("Bleu + Vert"));
    assert!(!Check::ContainsAll(vec!["bleu".into(), "vert".into()]).passes("Bleu"));
    assert!(Check::Choice("B".into()).passes("B."));
    assert!(!Check::Choice("B".into()).passes("A ou B"));
}
#[test]
fn quality_suite_unique_and_complete() {
    let raw = include_str!("../suites/quality.json");
    let suite: Suite = serde_json::from_str(raw).unwrap();
    let rows: serde_json::Value = serde_json::from_str(raw).unwrap();
    let ids: std::collections::BTreeSet<_> = suite.cases.iter().map(|case| &case.id).collect();
    assert!(ids.len() >= 60);
    assert_eq!(ids.len(), suite.cases.len());
    for row in rows["cases"].as_array().unwrap() {
        assert!(row["note"].as_str().is_some_and(|s| !s.is_empty()));
    }
}
#[test]
fn comparison_rejects_mismatched_suites_and_detects_regression() {
    let a = json!({"suite_sha256":"same","cases":[{"id":"mycase","summary":
        {"decode_tps":{"median":51.,"mad":1.},"ttft_ms":{"median":null}}}]});
    let mut b = a.clone();
    b["cases"][0]["summary"]["decode_tps"]["median"] = json!(50.);
    assert!(compare(&a, &b, Some(0.)).unwrap().1);
    b["cases"][0]["summary"]["decode_tps"]["median"] = json!(31.);
    assert!(!compare(&a, &b, Some(10.)).unwrap().1);
    assert!(markdown(std::slice::from_ref(&a)).contains("non mesuré"));
    b["suite_sha256"] = json!("different");
    assert!(compare(&a, &b, None).is_err());
}
