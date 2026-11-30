use std::rc::Rc;

use crate::value::Value;

pub type Name = Rc<str>;

#[derive(Debug, Clone)]
pub struct Instruction {
    pub op: Op,
    pub line: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOpKind {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    LShift,
    RShift,
    BitAnd,
    BitOr,
    BitXor,
    MatMul,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOpKind {
    Pos,
    Neg,
    Invert,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    Local(usize),
    Const(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOpKind {
    Lt,
    Le,
    Eq,
    Neq,
    Gt,
    Ge,
    In,
    NotIn,
    Is,
    IsNot,
}

#[derive(Debug, Clone)]
pub enum Op {
    LoadConst(usize),
    LoadLocal(usize),
    StoreLocal(usize),
    LoadName(Name),
    StoreName(Name),
    DeleteName(Name),
    LoadGlobal(Name),
    StoreGlobal(Name),
    DeleteGlobal(Name),
    LoadAttr(Name),
    StoreAttr(Name),
    DeleteAttr(Name),
    BinarySubscr,
    StoreSubscr,
    DeleteSubscr,
    BinaryOp(BinOpKind),
    RegBin {
        dst: usize,
        lhs: Operand,
        rhs: Operand,
        kind: BinOpKind,
    },
    RegMove {
        dst: usize,
        src: Operand,
    },
    RegUnary {
        dst: usize,
        src: Operand,
        kind: UnaryOpKind,
    },
    RegCompare {
        dst: usize,
        lhs: Operand,
        rhs: Operand,
        kind: CompareOpKind,
    },
    FastBinLocal {
        lhs: usize,
        rhs: usize,
        dst: usize,
        kind: BinOpKind,
    },
    FastBinLocalConst {
        lhs: usize,
        constant: usize,
        dst: usize,
        kind: BinOpKind,
    },
    UnaryOp(UnaryOpKind),
    CompareOp(CompareOpKind),
    CompareChain(Vec<CompareOpKind>),
    BuildList(usize),
    BuildTuple(usize),
    BuildDict(usize),
    BuildSlice(usize),
    BuildSet(usize),
    UnpackSequence(usize),
    PopTop,
    DupTop,
    DupTopTwo,
    RotTwo,
    RotThree,
    Jump(usize),
    PopJumpIfFalse(usize),
    PopJumpIfTrue(usize),
    JumpIfFalseOrPop(usize),
    JumpIfTrueOrPop(usize),
    GetIter,
    ForIter(usize),
    ReturnValue,
    RaiseVarargs(usize),
    Call {
        positional: usize,
        keywords: Vec<Name>,
    },
    CallEx {
        positional: usize,
        keywords: Vec<Name>,
        varargs: bool,
        varkw: bool,
    },
    MakeFunction {
        name: Name,
        params: Vec<Name>,
        defaults: usize,
        code: Vec<Instruction>,
        local_names: Vec<Name>,
        globals: Vec<Name>,
        line: Option<usize>,
    },
    ImportName {
        module: Name,
        level: i32,
        fromlist: Vec<Name>,
    },
    ImportFrom(Name),
    ImportStar,
    EnterWith,
    ExitWith,
    FormatValue {
        conversion: i32,
        spec: Option<Name>,
    },
    BuildString(usize),
    TryBegin(usize),
    TryEnd,
    Raise,
    Assert,
    ChainedCompare(usize),
    LoadBuiltin(Name),
    ListAppend,
    SetAdd,
    MapAdd,
    GetIterator,
    IterNext(usize),
    ClassBuild {
        name: Name,
        bases: usize,
        keywords: usize,
        body: Vec<Instruction>,
    },
}

impl Op {
    pub fn const_value<'a>(constants: &'a [Value], index: usize) -> Option<&'a Value> {
        constants.get(index)
    }
}
