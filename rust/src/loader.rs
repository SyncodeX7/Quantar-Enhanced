#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use num_bigint::BigInt;
use num_complex::Complex64;
use serde_json::Value as JsonValue;

use crate::ops::{BinOpKind, CompareOpKind, Instruction, Op, UnaryOpKind};
use crate::value::{DictKey, Value};

const MAGIC: &str = "QUANTAR-BYTECODE";
const VERSION: u64 = 1;

#[derive(Debug)]
pub struct LoadedModule {
    pub source: String,
    pub constants: Vec<Value>,
    pub instructions: Vec<Instruction>,
}

pub fn load_module_from_json(text: &str) -> Result<LoadedModule, String> {
    let root: JsonValue = serde_json::from_str(text).map_err(|e| format!("Invalid JSON: {e}"))?;

    // 1. Validate magic and version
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

    let source = root["source"].as_str().unwrap_or("<quantar>").to_string();

    // 2. Parse instructions and collect constants into a flat table
    let mut constants: Vec<Value> = Vec::new();
    let raw_instrs = root["instructions"]
        .as_array()
        .ok_or("Missing 'instructions' array")?;

    let instructions = parse_instruction_list(raw_instrs, &mut constants)?;

    Ok(LoadedModule {
        source,
        constants,
        instructions,
    })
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

        let op = parse_op(op_name, arg, total, constants)
            .map_err(|e| format!("Instruction {idx} ({op_name}): {e}"))?;

        out.push(Instruction { op, line });
    }

    Ok(out)
}

fn parse_op(
    op_name: &str,
    arg: &JsonValue,
    instr_count: usize,
    constants: &mut Vec<Value>,
) -> Result<Op, String> {
    let req_str = || {
        arg.as_str()
            .map(str::to_string)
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
        // Constants & names
        "LOAD_CONST" => {
            let val = decode_constant(arg)?;
            let const_idx = constants.len();
            constants.push(val);
            Ok(Op::LoadConst(const_idx))
        }
        "LOAD_NAME" => Ok(Op::LoadName(req_str()?)),
        "STORE_NAME" => Ok(Op::StoreName(req_str()?)),
        "DELETE_NAME" => Ok(Op::DeleteName(req_str()?)),
        "LOAD_GLOBAL" => Ok(Op::LoadGlobal(req_str()?)),
        "STORE_GLOBAL" => Ok(Op::StoreGlobal(req_str()?)),
        "DELETE_GLOBAL" => Ok(Op::DeleteGlobal(req_str()?)),

        // Attributes & indexing
        "LOAD_ATTR" => Ok(Op::LoadAttr(req_str()?)),
        "STORE_ATTR" => Ok(Op::StoreAttr(req_str()?)),
        "DELETE_ATTR" => Ok(Op::DeleteAttr(req_str()?)),
        "BINARY_SUBSCR" => Ok(Op::BinarySubscr),
        "STORE_SUBSCR" => Ok(Op::StoreSubscr),
        "DELETE_SUBSCR" => Ok(Op::DeleteSubscr),

        // Operators
        "BINARY_OP" => Ok(Op::BinaryOp(parse_binop(&req_str()?)?)),
        "UNARY_OP" => Ok(Op::UnaryOp(parse_unaryop(&req_str()?)?)),
        "COMPARE_OP" => Ok(Op::CompareOp(parse_compareop(&req_str()?)?)),

        // Collections
        "BUILD_LIST" => Ok(Op::BuildList(req_usize()?)),
        "BUILD_TUPLE" => Ok(Op::BuildTuple(req_usize()?)),
        "BUILD_SET" => Ok(Op::BuildSet(req_usize()?)),
        "BUILD_MAP" => Ok(Op::BuildMap(req_usize()?)),
        "BUILD_SLICE" => Ok(Op::BuildSlice(req_usize()?)),
        "UNPACK_SEQUENCE" => Ok(Op::UnpackSequence(req_usize()?)),

        // Stack manipulation
        "POP_TOP" => Ok(Op::PopTop),
        "DUP_TOP" => Ok(Op::DupTop),
        "DUP_TOP_TWO" => Ok(Op::DupTopTwo),
        "ROT_TWO" => Ok(Op::RotTwo),
        "ROT_THREE" => Ok(Op::RotThree),

        // Control flow
        "JUMP_FORWARD" => Ok(Op::JumpForward(req_jump()?)),
        "JUMP_ABSOLUTE" => Ok(Op::JumpAbsolute(req_jump()?)),
        "POP_JUMP_IF_FALSE" => Ok(Op::PopJumpIfFalse(req_jump()?)),
        "POP_JUMP_IF_TRUE" => Ok(Op::PopJumpIfTrue(req_jump()?)),
        "JUMP_IF_FALSE_OR_POP" => Ok(Op::JumpIfFalseOrPop(req_jump()?)),
        "JUMP_IF_TRUE_OR_POP" => Ok(Op::JumpIfTrueOrPop(req_jump()?)),
        "GET_ITER" => Ok(Op::GetIter),
        "FOR_ITER" => Ok(Op::ForIter(req_jump()?)),
        "RETURN_VALUE" => Ok(Op::ReturnValue),
        "RAISE_VARARGS" => Ok(Op::RaiseVarargs(req_usize()?)),

        // Calls, functions, imports
        "CALL" => {
            let positional = arg["positional"]
                .as_u64()
                .ok_or("CALL missing 'positional'")? as usize;
            let keywords = arg["keywords"]
                .as_array()
                .ok_or("CALL missing 'keywords'")?
                .iter()
                .map(|k| k.as_str().map(str::to_string).ok_or("keyword must be str"))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Op::Call {
                positional,
                keywords,
            })
        }
        "MAKE_FUNCTION" => {
            let name = arg["name"]
                .as_str()
                .ok_or("MAKE_FUNCTION missing 'name'")?
                .to_string();
            let params = arg["params"]
                .as_array()
                .ok_or("MAKE_FUNCTION missing 'params'")?
                .iter()
                .map(|p| p.as_str().map(str::to_string).ok_or("param must be str"))
                .collect::<Result<Vec<_>, _>>()?;
            let defaults = arg["defaults"].as_u64().unwrap_or(0) as usize;
            let raw_code = arg["code"]
                .as_array()
                .ok_or("MAKE_FUNCTION missing 'code'")?;
            let code = parse_instruction_list(raw_code, constants)?;
            Ok(Op::MakeFunction {
                name,
                params,
                defaults,
                code,
            })
        }
        "IMPORT_NAME" => {
            let module = arg["module"]
                .as_str()
                .ok_or("IMPORT_NAME missing 'module'")?
                .to_string();
            let level = arg["level"].as_i64().unwrap_or(0) as i32;
            let fromlist = arg["fromlist"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            Ok(Op::ImportName {
                module,
                level,
                fromlist,
            })
        }
        "IMPORT_FROM" => Ok(Op::ImportFrom(req_str()?)),

        other => Err(format!("unknown opcode {other:?}")),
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
            let s = encoded["value"].as_str().ok_or("invalid int constant")?;
            let n = s
                .parse::<BigInt>()
                .map_err(|e| format!("invalid BigInt: {e}"))?;
            Ok(Value::Int(n))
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
