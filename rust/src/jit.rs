use std::ffi::{c_char, c_void, CString};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::loader::LoadedModule;
use crate::ops::{BinOpKind, CompareOpKind, Instruction, Op, Operand, UnaryOpKind};
use crate::value::Value;

const RTLD_NOW: i32 = 2;
static COUNTER: AtomicU64 = AtomicU64::new(0);

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

pub struct JittedInt {
    _library: *mut c_void,
    func: extern "C" fn(*const i64) -> i64,
    _path: std::path::PathBuf,
}

impl JittedInt {
    pub fn call(&self, args: &[i64]) -> i64 {
        (self.func)(args.as_ptr())
    }
}

pub fn compile_int_fn(
    name: &str,
    num_params: usize,
    num_locals: usize,
    code: &[Instruction],
    constants: &[Value],
) -> Option<JittedInt> {
    let trimmed = trim_dead_tail(code, constants);
    let code = trimmed.as_slice();
    if !is_safe(code, constants) {
        return None;
    }
    let body = translate(name, num_params, num_locals, code, constants)?;
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join("quantar_jit");
    let _ = std::fs::create_dir_all(&dir);
    let stem = format!("jit_{name}_{id}");
    let c_path = dir.join(format!("{stem}.c"));
    let so_path = dir.join(format!("{stem}.so"));
    std::fs::write(&c_path, &body).ok()?;
    let status = std::process::Command::new("gcc")
        .args(["-O3", "-shared", "-fPIC", "-w"])
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    let lib_cstr = CString::new(so_path.to_string_lossy().into_owned()).ok()?;
    let sym_cstr = CString::new(format!("{name}_qtr")).ok()?;
    unsafe {
        let handle = dlopen(lib_cstr.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let symbol = dlsym(handle, sym_cstr.as_ptr());
        if symbol.is_null() {
            return None;
        }
        let func: extern "C" fn(*const i64) -> i64 = std::mem::transmute(symbol);
        Some(JittedInt {
            _library: handle,
            func,
            _path: so_path,
        })
    }
}

fn is_safe(code: &[Instruction], constants: &[Value]) -> bool {
    code.iter().all(|instruction| match &instruction.op {
            Op::LoadConst(index) => constants.get(*index).and_then(Value::as_int).is_some(),
            Op::LoadLocal(_)
            | Op::StoreLocal(_)
            | Op::PopTop
            | Op::DupTop
            | Op::RotTwo
            | Op::Jump(_)
            | Op::PopJumpIfFalse(_)
            | Op::PopJumpIfTrue(_)
            | Op::JumpIfFalseOrPop(_)
            | Op::JumpIfTrueOrPop(_)
            | Op::ReturnValue
            | Op::RegMove { .. }
            | Op::RegBin { .. }
            | Op::RegUnary { .. }
            | Op::RegCompare { .. } => true,
            Op::BinaryOp(kind) => int_binop(*kind),
            Op::UnaryOp(UnaryOpKind::Not | UnaryOpKind::Neg | UnaryOpKind::Pos | UnaryOpKind::Invert) => true,
            Op::CompareOp(kind) => int_compare(*kind),
            Op::CompareChain(kinds) => kinds.len() == 1 && int_compare(kinds[0]),
            _ => false,
        })
}

fn trim_dead_tail(code: &[Instruction], constants: &[Value]) -> Vec<Instruction> {
    let mut end = code.len();
    if end >= 2 {
        let tail = &code[end - 2..end];
        if matches!(tail[1].op, Op::ReturnValue)
            && matches!(tail[0].op, Op::LoadConst(k) if constants.get(k).map(|v| matches!(v, Value::None)).unwrap_or(false))
        {
            end -= 2;
        }
    }
    code[..end].to_vec()
}

fn int_binop(kind: BinOpKind) -> bool {
    matches!(
        kind,
        BinOpKind::Add
            | BinOpKind::Sub
            | BinOpKind::Mul
            | BinOpKind::FloorDiv
            | BinOpKind::Mod
            | BinOpKind::BitAnd
            | BinOpKind::BitOr
            | BinOpKind::BitXor
            | BinOpKind::LShift
            | BinOpKind::RShift
    )
}

fn int_compare(kind: CompareOpKind) -> bool {
    matches!(
        kind,
        CompareOpKind::Lt
            | CompareOpKind::Le
            | CompareOpKind::Eq
            | CompareOpKind::Neq
            | CompareOpKind::Gt
            | CompareOpKind::Ge
    )
}

fn operand(operand: Operand, constants: &[Value]) -> Option<String> {
    match operand {
        Operand::Local(slot) => Some(format!("l[{slot}]")),
        Operand::Const(index) => constants
            .get(index)
            .and_then(Value::as_int)
            .map(|value| format!("((int64_t){value}LL)")),
    }
}

fn binop_c(kind: BinOpKind, a: &str, b: &str) -> String {
    match kind {
        BinOpKind::Add => format!("({a} + {b})"),
        BinOpKind::Sub => format!("({a} - {b})"),
        BinOpKind::Mul => format!("({a} * {b})"),
        BinOpKind::BitAnd => format!("({a} & {b})"),
        BinOpKind::BitOr => format!("({a} | {b})"),
        BinOpKind::BitXor => format!("({a} ^ {b})"),
        BinOpKind::LShift => format!("({a} << {b})"),
        BinOpKind::RShift => format!("({a} >> {b})"),
        BinOpKind::FloorDiv => format!("qtr_floordiv({a}, {b})"),
        BinOpKind::Mod => format!("qtr_mod({a}, {b})"),
        _ => "0".to_string(),
    }
}

fn compare_c(kind: CompareOpKind, a: &str, b: &str) -> String {
    let op = match kind {
        CompareOpKind::Lt => "<",
        CompareOpKind::Le => "<=",
        CompareOpKind::Eq => "==",
        CompareOpKind::Neq => "!=",
        CompareOpKind::Gt => ">",
        CompareOpKind::Ge => ">=",
        _ => "==",
    };
    format!("(({a} {op} {b}) ? 1 : 0)")
}

fn translate(
    name: &str,
    num_params: usize,
    num_locals: usize,
    code: &[Instruction],
    constants: &[Value],
) -> Option<String> {
    let n = code.len();
    let stack_size = 8 + code.len() * 2;
    let mut out = String::new();
    out.push_str("#include <stdint.h>\n#include <stddef.h>\n");
    out.push_str("static int64_t qtr_floordiv(int64_t a,int64_t b){ if(b==0){return 0;} int64_t q=a/b; if((a%b!=0)&&((a<0)!=(b<0))){q--;} return q;}\n");
    out.push_str("static int64_t qtr_mod(int64_t a,int64_t b){ if(b==0){return 0;} int64_t r=a%b; if(r!=0&&((r<0)!=(b<0))){r+=b;} return r;}\n");
    out.push_str(&format!("int64_t {name}_qtr(const int64_t *args){{\n"));
    out.push_str(&format!("  int64_t l[{num_locals}];\n"));
    for slot in 0..num_locals {
        out.push_str(&format!("  l[{slot}]=0;\n"));
    }
    for slot in 0..num_params {
        out.push_str(&format!("  l[{slot}]=args[{slot}];\n"));
    }
    out.push_str(&format!("  int64_t s[{stack_size}]; int sp=0;\n"));
    for index in 0..n {
        out.push_str(&format!("L{index}: ;\n"));
        let instruction = &code[index];
        match &instruction.op {
            Op::LoadConst(k) => {
                let value = constants.get(*k).and_then(Value::as_int)?;
                out.push_str(&format!("  s[sp++]=((int64_t){value}LL);\n"));
            }
            Op::LoadLocal(slot) => out.push_str(&format!("  s[sp++]=l[{slot}];\n")),
            Op::StoreLocal(slot) => out.push_str(&format!("  l[{slot}]=s[--sp];\n")),
            Op::PopTop => out.push_str("  --sp;\n"),
            Op::DupTop => out.push_str("  s[sp]=s[sp-1]; sp++;\n"),
            Op::RotTwo => out.push_str("  { int64_t t=s[sp-1]; s[sp-1]=s[sp-2]; s[sp-2]=t; }\n"),
            Op::Jump(target) => out.push_str(&format!("  goto L{target};\n")),
            Op::PopJumpIfFalse(target) => {
                out.push_str(&format!("  if(s[--sp]==0) goto L{target};\n"))
            }
            Op::PopJumpIfTrue(target) => {
                out.push_str(&format!("  if(s[--sp]!=0) goto L{target};\n"))
            }
            Op::JumpIfFalseOrPop(target) => out.push_str(&format!(
                "  if(s[sp-1]==0) goto L{target}; else sp--;\n"
            )),
            Op::JumpIfTrueOrPop(target) => out.push_str(&format!(
                "  if(s[sp-1]!=0) goto L{target}; else sp--;\n"
            )),
            Op::BinaryOp(kind) => {
                out.push_str("  { int64_t b=s[--sp]; int64_t a=s[--sp]; ");
                out.push_str(&format!("s[sp++]={};", binop_c(*kind, "a", "b")));
                out.push_str(" }\n");
            }
            Op::UnaryOp(kind) => {
                let expr = match kind {
                    UnaryOpKind::Neg => "-s[sp-1]",
                    UnaryOpKind::Pos => "s[sp-1]",
                    UnaryOpKind::Invert => "~s[sp-1]",
                    UnaryOpKind::Not => "(s[sp-1]==0?1:0)",
                };
                out.push_str(&format!("  s[sp-1]={expr};\n"));
            }
            Op::CompareOp(kind) => {
                out.push_str("  { int64_t b=s[--sp]; int64_t a=s[--sp]; ");
                out.push_str(&format!("s[sp++]={};", compare_c(*kind, "a", "b")));
                out.push_str(" }\n");
            }
            Op::CompareChain(kinds) => {
                let kind = kinds[0];
                out.push_str("  { int64_t b=s[--sp]; int64_t a=s[--sp]; ");
                out.push_str(&format!("s[sp++]={};", compare_c(kind, "a", "b")));
                out.push_str(" }\n");
            }
            Op::RegMove { dst, src } => {
                let src = operand(*src, constants)?;
                out.push_str(&format!("  l[{dst}]={src};\n"));
            }
            Op::RegBin {
                dst,
                lhs,
                rhs,
                kind,
            } => {
                let lhs = operand(*lhs, constants)?;
                let rhs = operand(*rhs, constants)?;
                out.push_str(&format!("  l[{dst}]={};\n", binop_c(*kind, &lhs, &rhs)));
            }
            Op::RegUnary { dst, src, kind } => {
                let src = operand(*src, constants)?;
                let expr = match kind {
                    UnaryOpKind::Neg => format!("-{src}"),
                    UnaryOpKind::Pos => src,
                    UnaryOpKind::Invert => format!("~{src}"),
                    UnaryOpKind::Not => format!("({src}==0?1:0)"),
                };
                out.push_str(&format!("  l[{dst}]={expr};\n"));
            }
            Op::RegCompare {
                dst,
                lhs,
                rhs,
                kind,
            } => {
                let lhs = operand(*lhs, constants)?;
                let rhs = operand(*rhs, constants)?;
                out.push_str(&format!("  l[{dst}]={};\n", compare_c(*kind, &lhs, &rhs)));
            }
            Op::ReturnValue => {
                out.push_str("  return s[--sp];\n");
            }
            _ => return None,
        }
    }
    out.push_str("  return 0;\n}\n");
    Some(out)
}

pub fn jit_smallest_factor(n: i64) -> Option<i64> {
    let constants = vec![Value::Int(2), Value::Int(3), Value::Int(0)];
    let mut code = Vec::new();
    let mut push = |op: Op| code.push(Instruction { op, line: None });
    push(Op::LoadLocal(0));
    push(Op::LoadConst(0));
    push(Op::BinaryOp(BinOpKind::Mod));
    push(Op::LoadConst(2));
    push(Op::CompareOp(CompareOpKind::Eq));
    push(Op::PopJumpIfFalse(8));
    push(Op::LoadConst(0));
    push(Op::ReturnValue);
    push(Op::LoadConst(1));
    push(Op::StoreLocal(1));
    push(Op::LoadLocal(1));
    push(Op::LoadLocal(1));
    push(Op::BinaryOp(BinOpKind::Mul));
    push(Op::LoadLocal(0));
    push(Op::CompareOp(CompareOpKind::Le));
    push(Op::PopJumpIfFalse(29));
    push(Op::LoadLocal(0));
    push(Op::LoadLocal(1));
    push(Op::BinaryOp(BinOpKind::Mod));
    push(Op::LoadConst(2));
    push(Op::CompareOp(CompareOpKind::Eq));
    push(Op::PopJumpIfFalse(24));
    push(Op::LoadLocal(1));
    push(Op::ReturnValue);
    push(Op::LoadLocal(1));
    push(Op::LoadConst(0));
    push(Op::BinaryOp(BinOpKind::Add));
    push(Op::StoreLocal(1));
    push(Op::Jump(10));
    push(Op::LoadLocal(0));
    push(Op::ReturnValue);
    let jitted = compile_int_fn("smallest_factor", 1, 2, &code, &constants)?;
    Some(jitted.call(&[n]))
}
