use serde_json::Value as JsonValue;

const EPSILON: f64 = 1e-9;

const CONTROLLED_ARITY: &[(&str, usize)] = &[
    ("cx", 1),
    ("cy", 1),
    ("cz", 1),
    ("cp", 1),
    ("ccx", 2),
    ("cswap", 1),
];

fn name_is_controlled(name: Option<&str>, num_controls: usize) -> bool {
    match name {
        Some(name) => CONTROLLED_ARITY
            .iter()
            .any(|(key, arity)| *key == name && *arity == num_controls),
        None => false,
    }
}

struct QasmGate {
    name: Option<String>,
    controls: Vec<usize>,
    targets: Vec<usize>,
    params: Vec<String>,
    inverted: bool,
    matrix: Option<[f64; 8]>,
}

fn parse_gate(value: &JsonValue) -> Result<QasmGate, String> {
    let name = value["name"].as_str().map(str::to_string);
    let controls = read_indices(&value["controls"]);
    let targets = read_indices(&value["targets"]);
    let params = match value["params"].as_array() {
        Some(items) => items.iter().map(format_param).collect(),
        None => Vec::new(),
    };
    let inverted = value["inverted"].as_bool().unwrap_or(false);
    let matrix = read_matrix(&value["matrix"]);
    Ok(QasmGate {
        name,
        controls,
        targets,
        params,
        inverted,
        matrix,
    })
}

fn read_indices(value: &JsonValue) -> Vec<usize> {
    match value.as_array() {
        Some(items) => items
            .iter()
            .filter_map(|item| item.as_u64().map(|n| n as usize))
            .collect(),
        None => Vec::new(),
    }
}

fn read_matrix(value: &JsonValue) -> Option<[f64; 8]> {
    let items = value.as_array()?;
    if items.len() != 8 {
        return None;
    }
    let mut out = [0.0; 8];
    for (index, item) in items.iter().enumerate() {
        out[index] = item.as_f64()?;
    }
    Some(out)
}

fn format_param(value: &JsonValue) -> String {
    match value {
        JsonValue::Number(number) => {
            if let Some(int) = number.as_i64() {
                format!("{int}")
            } else {
                format!("{}", number.as_f64().unwrap_or(0.0))
            }
        }
        JsonValue::String(text) => text.clone(),
        _ => value.to_string(),
    }
}

fn euler_angles(matrix: &[f64; 8]) -> (f64, f64, f64) {
    let top_left_phase = matrix[1].atan2(matrix[0]);
    let bottom_left_phase = matrix[5].atan2(matrix[4]);
    let top_right_phase = matrix[3].atan2(matrix[2]);
    let bottom_right_phase = matrix[7].atan2(matrix[6]);
    let top_left_mag = matrix[0].hypot(matrix[1]);
    let two_pi = 2.0 * std::f64::consts::PI;

    let theta = 2.0 * top_left_mag.clamp(0.0, 1.0).acos();
    let mut phi = bottom_left_phase - top_left_phase;
    let mut lam = top_right_phase - top_left_phase;
    if top_left_mag < EPSILON {
        phi = 0.0;
        lam = (bottom_right_phase - bottom_left_phase).rem_euclid(two_pi);
    }
    (
        theta,
        phi.rem_euclid(two_pi),
        lam.rem_euclid(two_pi),
    )
}

fn gate_call(gate: &QasmGate) -> Result<String, String> {
    let num_controls = gate.controls.len();
    let num_targets = gate.targets.len();
    let mut name = gate.name.clone();
    let mut params = gate.params.clone();

    if name.is_none() && num_controls == 0 && num_targets == 1 {
        match gate.matrix {
            Some(matrix) => {
                name = Some("U".to_string());
                let (theta, phi, lam) = euler_angles(&matrix);
                params = vec![format!("{theta}"), format!("{phi}"), format!("{lam}")];
            }
            None => {}
        }
    }

    let name = match name {
        Some(name) => name,
        None => {
            return Err(format!(
                "No OpenQASM 3 name for a {num_controls}-control {num_targets}-target gate. Apply it with qasm_name= (and qasm_params=) so it can be written out."
            ))
        }
    };

    let call = if params.is_empty() {
        format!("{name} ")
    } else {
        format!("{name}({}) ", params.join(", "))
    };

    let mut operands = Vec::new();
    for index in gate.controls.iter().chain(gate.targets.iter()) {
        operands.push(format!("q[{index}]"));
    }

    let controls = if name_is_controlled(Some(name.as_str()), num_controls) {
        ""
    } else if num_controls == 1 {
        "ctrl @ "
    } else if num_controls > 1 {
        &format!("ctrl({num_controls}) @ ")
    } else {
        ""
    };
    let inverted = if gate.inverted { "inv @ " } else { "" };
    Ok(format!("{controls}{inverted}{call}{};", operands.join(", ")))
}

pub fn to_openqasm3(
    num_qubits: usize,
    circuit_name: &str,
    gates_json: &str,
) -> Result<String, String> {
    let raw: JsonValue = serde_json::from_str(gates_json).map_err(|e| e.to_string())?;
    let raw_gates = raw.as_array().ok_or("gates must be a JSON array")?;
    let mut gates = Vec::with_capacity(raw_gates.len());
    for item in raw_gates {
        gates.push(parse_gate(item)?);
    }
    let mut lines = vec![
        "OPENQASM 3.0;".to_string(),
        "include \"stdgates.inc\";".to_string(),
        String::new(),
        format!("// {circuit_name}: {num_qubits} qubit(s)"),
        format!("qubit[{num_qubits}] q;"),
        String::new(),
    ];
    for gate in &gates {
        lines.push(gate_call(gate)?);
    }
    let mut out = lines.join("\n");
    out.push('\n');
    Ok(out)
}
