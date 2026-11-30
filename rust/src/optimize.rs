use crate::ops::{BinOpKind, Instruction, Op};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pattern {
    Plain,
    LocalLocal(u32, u32, u32, BinOpKind),
    LocalConst(u32, u32, u32, BinOpKind),
}

pub fn optimize(instructions: Vec<Instruction>) -> Vec<Instruction> {
    if instructions.len() < 4 {
        return instructions;
    }
    let mut output = Vec::with_capacity(instructions.len());
    let mut old_to_new = vec![0usize; instructions.len() + 1];
    let mut index = 0;
    while index < instructions.len() {
        if index + 4 <= instructions.len() {
            let pattern = classify(&instructions[index..index + 4]);
            match pattern {
                Pattern::LocalLocal(a, b, dst, op) => {
                    old_to_new[index] = output.len();
                    old_to_new[index + 1] = output.len();
                    old_to_new[index + 2] = output.len();
                    old_to_new[index + 3] = output.len();
                    output.push(Instruction {
                        op: Op::FastBinLocal {
                            lhs: a as usize,
                            rhs: b as usize,
                            dst: dst as usize,
                            kind: op,
                        },
                        line: instructions[index].line,
                    });
                    index += 4;
                    continue;
                }
                Pattern::LocalConst(a, k, dst, op) => {
                    old_to_new[index] = output.len();
                    old_to_new[index + 1] = output.len();
                    old_to_new[index + 2] = output.len();
                    old_to_new[index + 3] = output.len();
                    output.push(Instruction {
                        op: Op::FastBinLocalConst {
                            lhs: a as usize,
                            constant: k as usize,
                            dst: dst as usize,
                            kind: op,
                        },
                        line: instructions[index].line,
                    });
                    index += 4;
                    continue;
                }
                Pattern::Plain => {}
            }
        }
        old_to_new[index] = output.len();
        output.push(instructions[index].clone());
        index += 1;
    }
    old_to_new[instructions.len()] = output.len();
    for instruction in output.iter_mut() {
        remap(&mut instruction.op, &old_to_new);
    }
    output
}

fn classify(window: &[Instruction]) -> Pattern {
    let (a, b, op, dst) = match (&window[0].op, &window[1].op, &window[2].op, &window[3].op) {
        (Op::LoadLocal(a), Op::LoadLocal(b), Op::BinaryOp(op), Op::StoreLocal(dst)) => {
            (Some(*a), Some(*b), *op, *dst)
        }
        _ => (None, None, BinOpKind::Add, 0),
    };
    if let (Some(a), Some(b)) = (a, b) {
        return Pattern::LocalLocal(a as u32, b as u32, dst as u32, op);
    }
    if let (Op::LoadLocal(a), Op::LoadConst(k), Op::BinaryOp(op), Op::StoreLocal(dst)) =
        (&window[0].op, &window[1].op, &window[2].op, &window[3].op)
    {
        return Pattern::LocalConst(*a as u32, *k as u32, *dst as u32, *op);
    }
    Pattern::Plain
}

fn remap(op: &mut Op, map: &[usize]) {
    match op {
        Op::Jump(target)
        | Op::PopJumpIfFalse(target)
        | Op::PopJumpIfTrue(target)
        | Op::JumpIfFalseOrPop(target)
        | Op::JumpIfTrueOrPop(target)
        | Op::ForIter(target)
        | Op::IterNext(target)
        | Op::TryBegin(target) => {
            if let Some(value) = map.get(*target) {
                *target = *value;
            }
        }
        Op::MakeFunction { code, .. } | Op::ClassBuild { body: code, .. } => {
            let optimized = optimize(std::mem::take(code));
            *code = optimized;
        }
        _ => {}
    }
}
