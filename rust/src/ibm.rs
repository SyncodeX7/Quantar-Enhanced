use serde_json::{json, Value as JsonValue};
use std::time::Duration;

const IAM_TOKEN_URL: &str = "https://iam.cloud.ibm.com/identity/token";
const DEFAULT_BASE_URL: &str = "https://quantum.cloud.ibm.com/api/v1";
const API_VERSION: &str = "2026-04-15";

pub struct IbmConfig {
    pub api_key: String,
    pub base_url: String,
    pub service_crn: Option<String>,
    pub token_url: String,
    pub timeout_seconds: u64,
}

fn agent(timeout: u64) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout)))
        .http_status_as_error(false)
        .build();
    ureq::Agent::new_with_config(config)
}

fn read_body(mut response: ureq::http::Response<ureq::Body>) -> Result<String, String> {
    let status = response.status().as_u16();
    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("failed reading response body: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {status}: {text}"));
    }
    Ok(text)
}

fn parse_json(text: &str) -> Result<JsonValue, String> {
    serde_json::from_str(text).map_err(|e| format!("invalid JSON response: {e}; body={text}"))
}

pub fn exchange_token(config: &IbmConfig) -> Result<String, String> {
    let body = format!(
        "grant_type={}&apikey={}",
        urlencoding::encode("urn:ibm:params:oauth:grant-type:apikey"),
        urlencoding::encode(&config.api_key)
    );
    let request = agent(config.timeout_seconds)
        .post(&config.token_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json");
    let response = request
        .send(body)
        .map_err(|e| format!("token exchange failed: {e}"))?;
    let text = read_body(response)?;
    let parsed = parse_json(&text)?;
    parsed["access_token"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| format!("no access_token in token response: {text}"))
}

fn authorized(
    config: &IbmConfig,
    method_token: &str,
    url: &str,
    payload: Option<JsonValue>,
) -> Result<JsonValue, String> {
    let client = agent(config.timeout_seconds);
    let mut headers = vec![
        ("Authorization".to_string(), format!("Bearer {method_token}")),
        ("Content-Type".to_string(), "application/json".to_string()),
        ("Accept".to_string(), "application/json".to_string()),
        ("IBM-API-Version".to_string(), API_VERSION.to_string()),
    ];
    if let Some(crn) = &config.service_crn {
        headers.push(("Service-CRN".to_string(), crn.clone()));
    }
    let response = match payload {
        Some(body) => {
            let mut request = client.post(url);
            for (key, value) in &headers {
                request = request.header(key, value.clone());
            }
            request
                .send_json(body)
                .map_err(|e| format!("request failed: {e}"))?
        }
        None => {
            let mut request = client.get(url);
            for (key, value) in &headers {
                request = request.header(key, value.clone());
            }
            request.call().map_err(|e| format!("request failed: {e}"))?
        }
    };
    let text = read_body(response)?;
    if text.is_empty() {
        return Ok(JsonValue::Null);
    }
    parse_json(&text)
}

pub fn submit_sampler(
    config: &IbmConfig,
    backend: &str,
    qasm: &str,
    shots: u32,
) -> Result<String, String> {
    let token = exchange_token(config)?;
    let url = format!("{}/jobs", config.base_url.trim_end_matches('/'));
    let payload = json!({
        "program_id": "sampler",
        "backend": backend,
        "params": {
            "pubs": [[qasm, JsonValue::Null, shots]],
            "version": 2
        }
    });
    let response = authorized(config, &token, &url, Some(payload))?;
    response["id"]
        .as_str()
        .or_else(|| response["job_id"].as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("no job id in submit response: {response}"))
}

pub fn job_status(config: &IbmConfig, job_id: &str) -> Result<JsonValue, String> {
    let token = exchange_token(config)?;
    let url = format!(
        "{}/jobs/{}",
        config.base_url.trim_end_matches('/'),
        urlencoding::encode(job_id)
    );
    authorized(config, &token, &url, None)
}

pub fn job_results(config: &IbmConfig, job_id: &str) -> Result<JsonValue, String> {
    let token = exchange_token(config)?;
    let url = format!(
        "{}/jobs/{}/results",
        config.base_url.trim_end_matches('/'),
        urlencoding::encode(job_id)
    );
    authorized(config, &token, &url, None)
}

pub fn list_backends(config: &IbmConfig) -> Result<JsonValue, String> {
    let token = exchange_token(config)?;
    let url = format!("{}/backends", config.base_url.trim_end_matches('/'));
    authorized(config, &token, &url, None)
}

pub fn parse_counts(results: &JsonValue, shots: u32) -> Vec<(String, u32)> {
    let mut counts: Vec<(String, u32)> = Vec::new();
    let pubs = match results["results"].as_array() {
        Some(items) => items,
        None => match results.as_array() {
            Some(items) => items,
            None => return counts,
        },
    };
    for entry in pubs {
        let samples = &entry["data"]["c"]["samples"];
        if let Some(sample_list) = samples.as_array() {
            for sample in sample_list {
                let key = match sample.as_str() {
                    Some(text) => normalize_sample(text),
                    None => {
                        if let Some(number) = sample.as_u64() {
                            format!("{number:b}")
                        } else {
                            continue;
                        }
                    }
                };
                match counts.iter_mut().find(|(existing, _)| *existing == key) {
                    Some((_, count)) => *count += 1,
                    None => counts.push((key, 1)),
                }
            }
        }
    }
    let _ = shots;
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    counts
}

fn normalize_sample(text: &str) -> String {
    let trimmed = text.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        if let Ok(value) = u128::from_str_radix(hex, 16) {
            return format!("{value:b}");
        }
    }
    if trimmed.chars().all(|c| c == '0' || c == '1') {
        return trimmed.to_string();
    }
    trimmed.to_string()
}

pub fn config_from_env() -> Result<IbmConfig, String> {
    let api_key = std::env::var("IBM_QUANTUM_API_KEY")
        .or_else(|_| std::env::var("IBMQ_API_TOKEN"))
        .or_else(|_| std::env::var("QISKIT_IBM_TOKEN"))
        .or_else(|_| std::env::var("IBM_CLOUD_API_KEY"))
        .map_err(|_| {
            "no IBM Quantum API key found; set IBM_QUANTUM_API_KEY".to_string()
        })?;
    let base_url = std::env::var("IBM_QUANTUM_BASE_URL")
        .unwrap_or_else(|_| DEFAULT_BASE_URL.to_string());
    let service_crn = std::env::var("IBM_QUANTUM_SERVICE_CRN").ok();
    let token_url = std::env::var("IBM_QUANTUM_TOKEN_URL")
        .unwrap_or_else(|_| IAM_TOKEN_URL.to_string());
    Ok(IbmConfig {
        api_key,
        base_url,
        service_crn,
        token_url,
        timeout_seconds: 120,
    })
}
