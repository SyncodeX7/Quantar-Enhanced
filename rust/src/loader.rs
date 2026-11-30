use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use num_bigint::BigInt;
use num_complex::Complex64;
use serde_json::Value as JsonValue;

use crate::ops::{BinOpKind, CompareOpKind, Instruction, Name, Op, Operand, UnaryOpKind};
use crate::value::{DictKey, Value};

pub const MAGIC: &str = "QUANTAR-BYTECODE";
pub const VERSION: u64 = 2;

#[derive(Debug)]
pub struct LoadedModule {
    pub source: String,
    pub name: String,
    pub constants: Vec<Value>,
    pub instructions: Vec<Instruction>,
    pub local_names: Vec<Name>,
    pub globals: Vec<Name>,
}

pub fn decode_container(data: &[u8]) -> Result<String, String> {
    if data.len() >= 16 && &data[..16] == b"QUANTAR\x00BYTECODE" {
        let payload = &data[16..];
        if payload.len() < 8 {
            return Err("truncated bytecode container".to_string());
        }
        let length = u64::from_le_bytes(payload[..8].try_into().unwrap()) as usize;
        let body = &payload[8..];
        if body.len() != length {
            return Err("bytecode container length mismatch".to_string());
        }
        String::from_utf8(body.to_vec()).map_err(|e| e.to_string())
    } else {
        String::from_utf8(data.to_vec()).map_err(|e| e.to_string())
    }
}

pub fn encode_container(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() + 24);
    out.extend_from_slice(b"QUANTAR\x00BYTECODE");
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    out
}

pub fn load_module_from_json(text: &str) -> Result<LoadedModule, String> {
    let root: JsonValue = serde_json::from_str(text).map_err(|e| format!("Invalid JSON: {e}"))?;

    let magic = root["magic"].as_str().ok_or("Missing 'magic' string")?;
    if magic != MAGIC {
        return Err(format!("Invalid magic: expected {MAGIC:?}, got {magic:?}"));
    }

    let version = root["version"]
        .as_u64()
        .ok_or("Missing 'version' integer")?;
    if version != VERSION {
        return Err(format!("Unsupported bytecode version: {version}"));
    }

    let source = root["source"]
        .as_str()
        .unwrap_or("<quantar>")
        .to_string();
    let name = root["name"].as_str().unwrap_or("<module>").to_string();
    let local_names = read_strings(&root["local_names"])?;
    let globals = read_strings(&root["globals"])?;

    let mut constants = Vec::new();
    if let Some(items) = root["constants"].as_array() {
        for item in items {
            constants.push(decode_constant(item)?);
        }
    }

    let instructions = parse_instruction_list(
        root["instructions"]
            .as_array()
            .ok_or("Missing 'instructions' array")?,
        &mut constants,
    )?;

    Ok(LoadedModule {
        source,
        name,
        constants,
        instructions,
        local_names,
        globals,
    })
}

fn read_strings(value: &JsonValue) -> Result<Vec<Name>, String> {
    match value.as_array() {
        Some(items) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(Name::from)
                    .ok_or_else(|| "expected string".to_string())
            })
            .collect(),
        None => Ok(Vec::new()),
    }
}

fn parse_instruction_list(
    raw_list: &[JsonValue],
    constants: &mut Vec<Value>,
) -> Result<Vec<Instruction>, String> {
    let mut out = Vec::with_capacity(raw_list.len());
    let total = raw_list.len();

    for (idx, item) in raw_list.iter().enumerate() {
        let op_name = item["op"]
            .as_str()
            .ok_or_else(|| format!("Instruction {idx}: missing 'op'"))?;
        let arg = &item["arg"];
        let line = item["line"].as_u64().map(|n| n as usize);
        let op = parse_op(op_name, arg, item, total, constants)
            .map_err(|e| format!("Instruction {idx} ({op_name}): {e}"))?;
        out.push(Instruction { op, line });
    }

    Ok(crate::optimize::optimize(out))
}

fn parse_op(
    op_name: &str,
    arg: &JsonValue,
    item: &JsonValue,
    instr_count: usize,
    constants: &mut Vec<Value>,
) -> Result<Op, String> {
    let req_str = || {
        arg.as_str()
            .map(Name::from)
            .ok_or_else(|| "expected string operand".to_string())
    };
    let req_usize = || {
        arg.as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| "expected integer operand".to_string())
    };
    let req_jump = || -> Result<usize, String> {
        let target = req_usize()?;
        if target > instr_count {
            return Err(format!(
                "jump target {target} out of bounds (max {instr_count})"
            ));
        }
        Ok(target)
    };

    match op_name {
        "LOAD_CONST" => Ok(Op::LoadConst(req_usize()?)),
        "LOAD_LOCAL" => Ok(Op::LoadLocal(req_usize()?)),
        "STORE_LOCAL" => Ok(Op::StoreLocal(req_usize()?)),
        "LOAD_NAME" => Ok(Op::LoadName(req_str()?)),
        "STORE_NAME" => Ok(Op::StoreName(req_str()?)),
        "DELETE_NAME" => Ok(Op::DeleteName(req_str()?)),
        "LOAD_GLOBAL" => Ok(Op::LoadGlobal(req_str()?)),
        "STORE_GLOBAL" => Ok(Op::StoreGlobal(req_str()?)),
        "LOAD_ATTR" => Ok(Op::LoadAttr(req_str()?)),
        "STORE_ATTR" => Ok(Op::StoreAttr(req_str()?)),
        "DELETE_ATTR" => Ok(Op::DeleteAttr(req_str()?)),
        "BINARY_SUBSCR" => Ok(Op::BinarySubscr),
        "STORE_SUBSCR" => Ok(Op::StoreSubscr),
        "DELETE_SUBSCR" => Ok(Op::DeleteSubscr),
        "BINARY_OP" => Ok(Op::BinaryOp(parse_binop(&req_str()?)?)),
        "UNARY_OP" => Ok(Op::UnaryOp(parse_unaryop(&req_str()?)?)),
        "COMPARE_OP" => Ok(Op::CompareOp(parse_compareop(&req_str()?)?)),
        "COMPARE_CHAIN" => {
            let raw = arg.as_array().ok_or("expected comparison list")?;
            let mut kinds = Vec::with_capacity(raw.len());
            for item in raw {
                let text = item.as_str().ok_or("expected comparison name")?;
                kinds.push(parse_compareop(text)?);
            }
            Ok(Op::CompareChain(kinds))
        }
        "REG_BIN" => Ok(Op::RegBin {
            dst: item["dst"].as_u64().ok_or("REG_BIN missing 'dst'")? as usize,
            lhs: parse_operand(&item["lhs"])?,
            rhs: parse_operand(&item["rhs"])?,
            kind: parse_binop(
                item["kind"]
                    .as_str()
                    .ok_or("REG_BIN missing 'kind'")?,
            )?,
        }),
        "REG_MOVE" => Ok(Op::RegMove {
            dst: item["dst"].as_u64().ok_or("REG_MOVE missing 'dst'")? as usize,
            src: parse_operand(&item["src"])?,
        }),
        "REG_UNARY" => Ok(Op::RegUnary {
            dst: item["dst"].as_u64().ok_or("REG_UNARY missing 'dst'")? as usize,
            src: parse_operand(&item["src"])?,
            kind: parse_unaryop(
                item["kind"]
                    .as_str()
                    .ok_or("REG_UNARY missing 'kind'")?,
            )?,
        }),
        "REG_COMPARE" => Ok(Op::RegCompare {
            dst: item["dst"].as_u64().ok_or("REG_COMPARE missing 'dst'")? as usize,
            lhs: parse_operand(&item["lhs"])?,
            rhs: parse_operand(&item["rhs"])?,
            kind: parse_compareop(
                item["kind"]
                    .as_str()
                    .ok_or("REG_COMPARE missing 'kind'")?,
            )?,
        }),
        "BUILD_LIST" => Ok(Op::BuildList(req_usize()?)),
        "BUILD_TUPLE" => Ok(Op::BuildTuple(req_usize()?)),
        "BUILD_DICT" => Ok(Op::BuildDict(req_usize()?)),
        "BUILD_SET" => Ok(Op::BuildSet(req_usize()?)),
        "BUILD_SLICE" => Ok(Op::BuildSlice(req_usize()?)),
        "BUILD_STRING" => Ok(Op::BuildString(req_usize()?)),
        "UNPACK_SEQUENCE" => Ok(Op::UnpackSequence(req_usize()?)),
        "POP_TOP" => Ok(Op::PopTop),
        "DUP_TOP" => Ok(Op::DupTop),
        "DUP_TOP_TWO" => Ok(Op::DupTopTwo),
        "ROT_TWO" => Ok(Op::RotTwo),
        "ROT_THREE" => Ok(Op::RotThree),
        "JUMP" | "JUMP_FORWARD" | "JUMP_ABSOLUTE" => Ok(Op::Jump(req_jump()?)),
        "POP_JUMP_IF_FALSE" => Ok(Op::PopJumpIfFalse(req_jump()?)),
        "POP_JUMP_IF_TRUE" => Ok(Op::PopJumpIfTrue(req_jump()?)),
        "JUMP_IF_FALSE_OR_POP" => Ok(Op::JumpIfFalseOrPop(req_jump()?)),
        "JUMP_IF_TRUE_OR_POP" => Ok(Op::JumpIfTrueOrPop(req_jump()?)),
        "GET_ITER" | "GET_ITERATOR" => Ok(Op::GetIter),
        "FOR_ITER" | "ITER_NEXT" => Ok(Op::ForIter(req_jump()?)),
        "RETURN_VALUE" | "RETURN" => Ok(Op::ReturnValue),
        "RAISE_VARARGS" => Ok(Op::RaiseVarargs(req_usize()?)),
        "RAISE" => Ok(Op::Raise),
        "ASSERT" => Ok(Op::Assert),
        "CALL" => {
            let positional = item["positional"]
                .as_u64()
                .ok_or("CALL missing 'positional'")? as usize;
            let keywords = read_strings(&item["keywords"])?;
            Ok(Op::Call {
                positional,
                keywords,
            })
        }
        "CALL_EX" => {
            let positional = item["positional"]
                .as_u64()
                .ok_or("CALL_EX missing 'positional'")? as usize;
            let keywords = read_strings(&item["keywords"])?;
            let varargs = item["varargs"].as_bool().unwrap_or(false);
            let varkw = item["varkw"].as_bool().unwrap_or(false);
            Ok(Op::CallEx {
                positional,
                keywords,
                varargs,
                varkw,
            })
        }
        "MAKE_FUNCTION" => {
            let name = Name::from(
                item["name"]
                    .as_str()
                    .ok_or("MAKE_FUNCTION missing 'name'")?,
            );
            let params = read_strings(&item["params"])?;
            let local_names = read_strings(&item["local_names"])?;
            let globals = read_strings(&item["globals"])?;
            let defaults = item["defaults"].as_u64().unwrap_or(0) as usize;
            let raw_code = item["code"]
                .as_array()
                .ok_or("MAKE_FUNCTION missing 'code'")?;
            let code = parse_instruction_list(raw_code, constants)?;
            Ok(Op::MakeFunction {
                name,
                params,
                defaults,
                code,
                local_names,
                globals,
                line: item["line"].as_u64().map(|n| n as usize),
            })
        }
        "IMPORT_NAME" => {
            let module = Name::from(
                item["module"]
                    .as_str()
                    .ok_or("IMPORT_NAME missing 'module'")?,
            );
            let level = item["level"].as_i64().unwrap_or(0) as i32;
            let fromlist = read_strings(&item["fromlist"])?;
            Ok(Op::ImportName {
                module,
                level,
                fromlist,
            })
        }
        "IMPORT_FROM" => Ok(Op::ImportFrom(req_str()?)),
        "IMPORT_STAR" => Ok(Op::ImportStar),
        "ENTER_WITH" => Ok(Op::EnterWith),
        "EXIT_WITH" => Ok(Op::ExitWith),
        "FORMAT_VALUE" => Ok(Op::FormatValue {
            conversion: item["conversion"].as_i64().unwrap_or(-1) as i32,
            spec: item["spec"].as_str().map(Name::from),
        }),
        "TRY_BEGIN" => Ok(Op::TryBegin(req_jump()?)),
        "TRY_END" => Ok(Op::TryEnd),
        "CHAINED_COMPARE" => Ok(Op::ChainedCompare(req_usize()?)),
        "LOAD_BUILTIN" => Ok(Op::LoadBuiltin(req_str()?)),
        "CLASS_BUILD" => Err("CLASS_BUILD is not supported in this build".to_string()),
        other => Err(format!("unknown opcode {other:?}")),
    }
}

fn parse_operand(value: &JsonValue) -> Result<Operand, String> {
    let items = value.as_array().ok_or("operand must be a pair")?;
    if items.len() != 2 {
        return Err("operand must have two elements".to_string());
    }
    let kind = items[0].as_str().ok_or("operand kind must be a string")?;
    let index = items[1].as_u64().ok_or("operand index must be an integer")? as usize;
    match kind {
        "local" => Ok(Operand::Local(index)),
        "const" => Ok(Operand::Const(index)),
        other => Err(format!("unknown operand kind {other:?}")),
    }
}

fn decode_constant(encoded: &JsonValue) -> Result<Value, String> {
    let kind = encoded["kind"]
        .as_str()
        .ok_or_else(|| format!("constant missing 'kind': {encoded}"))?;

    match kind {
        "none" => Ok(Value::None),
        "bool" => Ok(Value::Bool(
            encoded["value"].as_bool().ok_or("invalid bool constant")?,
        )),
        "int" => {
            if let Some(value) = encoded["value"].as_i64() {
                return Ok(Value::Int(value));
            }
            let s = encoded["value"].as_str().ok_or("invalid int constant")?;
            let n = s
                .parse::<BigInt>()
                .map_err(|e| format!("invalid BigInt: {e}"))?;
            Ok(Value::BigInt(n))
        }
        "float" => {
            let s = encoded["value"].as_str().ok_or("invalid float constant")?;
            let f = s
                .parse::<f64>()
                .map_err(|e| format!("invalid float: {e}"))?;
            Ok(Value::Float(f))
        }
        "complex" => {
            let re = encoded["real"]
                .as_str()
                .ok_or("invalid complex real")?
                .parse::<f64>()
                .map_err(|e| format!("invalid complex real: {e}"))?;
            let im = encoded["imag"]
                .as_str()
                .ok_or("invalid complex imag")?
                .parse::<f64>()
                .map_err(|e| format!("invalid complex imag: {e}"))?;
            Ok(Value::Complex(Complex64::new(re, im)))
        }
        "str" => Ok(Value::Str(
            encoded["value"]
                .as_str()
                .ok_or("invalid str constant")?
                .to_string(),
        )),
        "bytes" => {
            let b64 = encoded["value"].as_str().ok_or("invalid bytes constant")?;
            let bytes = BASE64
                .decode(b64)
                .map_err(|e| format!("invalid base64 bytes: {e}"))?;
            Ok(Value::Bytes(bytes))
        }
        "tuple" => {
            let arr = encoded["values"]
                .as_array()
                .ok_or("invalid tuple constant")?;
            let items = arr
                .iter()
                .map(decode_constant)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Value::Tuple(items))
        }
        "dict" => {
            let items = encoded["items"].as_array().ok_or("invalid dict constant")?;
            let mut map = HashMap::new();
            for pair in items {
                let pair_arr = pair.as_array().ok_or("dict item must be [k, v]")?;
                if pair_arr.len() != 2 {
                    return Err("dict item must have 2 elements".into());
                }
                let k_val = decode_constant(&pair_arr[0])?;
                let v_val = decode_constant(&pair_arr[1])?;
                let key = DictKey::try_from(&k_val)?;
                map.insert(key, v_val);
            }
            Ok(Value::Dict(Rc::new(RefCell::new(map))))
        }
        other => Err(format!("unsupported constant kind {other:?}")),
    }
}

fn parse_binop(s: &str) -> Result<BinOpKind, String> {
    match s {
        "+" => Ok(BinOpKind::Add),
        "-" => Ok(BinOpKind::Sub),
        "*" => Ok(BinOpKind::Mul),
        "/" => Ok(BinOpKind::Div),
        "//" => Ok(BinOpKind::FloorDiv),
        "%" => Ok(BinOpKind::Mod),
        "**" => Ok(BinOpKind::Pow),
        "<<" => Ok(BinOpKind::LShift),
        ">>" => Ok(BinOpKind::RShift),
        "&" => Ok(BinOpKind::BitAnd),
        "|" => Ok(BinOpKind::BitOr),
        "^" => Ok(BinOpKind::BitXor),
        "@" => Ok(BinOpKind::MatMul),
        _ => Err(format!("unknown binary operator {s:?}")),
    }
}

fn parse_unaryop(s: &str) -> Result<UnaryOpKind, String> {
    match s {
        "+" => Ok(UnaryOpKind::Pos),
        "-" => Ok(UnaryOpKind::Neg),
        "~" => Ok(UnaryOpKind::Invert),
        "not" => Ok(UnaryOpKind::Not),
        _ => Err(format!("unknown unary operator {s:?}")),
    }
}

fn parse_compareop(s: &str) -> Result<CompareOpKind, String> {
    match s {
        "<" => Ok(CompareOpKind::Lt),
        "<=" => Ok(CompareOpKind::Le),
        "==" => Ok(CompareOpKind::Eq),
        "!=" => Ok(CompareOpKind::Neq),
        ">" => Ok(CompareOpKind::Gt),
        ">=" => Ok(CompareOpKind::Ge),
        "in" => Ok(CompareOpKind::In),
        "not in" => Ok(CompareOpKind::NotIn),
        "is" => Ok(CompareOpKind::Is),
        "is not" => Ok(CompareOpKind::IsNot),
        _ => Err(format!("unknown comparison operator {s:?}")),
    }
}
