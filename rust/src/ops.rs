#![allow(dead_code)]

#[derive(Debug, Clone)]
pub struct Instruction {
    pub op: Op,
    pub line: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOpKind {
    Add,      // +
    Sub,      // -
    Mul,      // *
    Div,      // /
    FloorDiv, // //
    Mod,      // %
    Pow,      // **
    LShift,   // <<
    RShift,   // >>
    BitAnd,   // &
    BitOr,    // |
    BitXor,   // ^
    MatMul,   // @
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOpKind {
    Pos,    // +
    Neg,    // -
    Invert, // ~
    Not,    // not
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOpKind {
    Lt,    // <
    Le,    // <=
    Eq,    // ==
    Neq,   // !=
    Gt,    // >
    Ge,    // >=
    In,    // in
    NotIn, // not in
    Is,    // is
    IsNot, // is not
}

#[derive(Debug, Clone)]
pub enum Op {
    // Names and constants
    LoadConst(usize), // Index into module's decoded constants table
    LoadName(String),
    StoreName(String),
    DeleteName(String),
    LoadGlobal(String),
    StoreGlobal(String),
    DeleteGlobal(String),

    // Attributes and indexing
    LoadAttr(String),
    StoreAttr(String),
    DeleteAttr(String),
    BinarySubscr,
    StoreSubscr,
    DeleteSubscr,

    // Operators
    BinaryOp(BinOpKind),
    UnaryOp(UnaryOpKind),
    CompareOp(CompareOpKind),

    // Collections
    BuildList(usize),
    BuildTuple(usize),
    BuildSet(usize),
    BuildMap(usize),
    BuildSlice(usize),
    UnpackSequence(usize),

    // Stack manipulation
    PopTop,
    DupTop,
    DupTopTwo,
    RotTwo,
    RotThree,

    // Control flow
    JumpForward(usize),
    JumpAbsolute(usize),
    PopJumpIfFalse(usize),
    PopJumpIfTrue(usize),
    JumpIfFalseOrPop(usize),
    JumpIfTrueOrPop(usize),
    GetIter,
    ForIter(usize),
    ReturnValue,
    RaiseVarargs(usize),

    // Calls, functions, and imports
    Call {
        positional: usize,
        keywords: Vec<String>,
    },
    MakeFunction {
        name: String,
        params: Vec<String>,
        defaults: usize,
        code: Vec<Instruction>,
    },
    ImportName {
        module: String,
        level: i32,
        fromlist: Vec<String>,
    },
    ImportFrom(String),
}
