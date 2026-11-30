use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use num_bigint::BigInt;
use num_complex::Complex64;
use num_traits::{Signed, ToPrimitive};
use pyo3::basic::CompareOp as PyCompareOp;
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyNameError, PyRuntimeError, PyStopIteration, PyTypeError,
    PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyTuple};

use crate::loader::LoadedModule;
use crate::ops::{BinOpKind, CompareOpKind, Name, Op, Operand, UnaryOpKind};
use crate::jit;
use crate::value::{
    CodeObject, DictKey, FunctionValue, IterValue, MethodValue, RangeValue, SliceValue, Value,
};

type Globals = Rc<RefCell<HashMap<Name, Value>>>;
type JitCache = std::collections::HashMap<*const CodeObject, Option<Rc<jit::JittedInt>>>;

thread_local! {
    static JIT_CACHE: RefCell<JitCache> = RefCell::new(JitCache::new());
}

struct Frame {
    code: Rc<CodeObject>,
    ip: usize,
    stack: Vec<Value>,
    locals: Vec<Value>,
    captured: HashMap<Name, Value>,
    handlers: Vec<usize>,
}

pub struct Vm<'py> {
    py: Python<'py>,
    globals: Globals,
    constants: Vec<Value>,
    source: String,
    depth: usize,
}

fn type_error(message: impl Into<String>) -> PyErr {
    PyTypeError::new_err(message.into())
}

fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

fn name_error(name: &str) -> PyErr {
    PyNameError::new_err(format!("name '{name}' is not defined"))
}

fn stop_iteration(py: Python<'_>) -> PyErr {
    PyStopIteration::new_err(py.None())
}

impl<'py> Vm<'py> {
    pub fn new(py: Python<'py>, module: &LoadedModule) -> Self {
        Self {
            py,
            globals: Rc::new(RefCell::new(HashMap::new())),
            constants: module.constants.iter().map(|v| v.clone_value(py)).collect(),
            source: module.source.clone(),
            depth: 0,
        }
    }

    pub fn run(&mut self, module: LoadedModule) -> PyResult<Value> {
        {
            let mut globals = self.globals.borrow_mut();
            globals.insert(Name::from("__name__"), Value::Str("__main__".to_string()));
            globals.insert(
                Name::from("__file__"),
                Value::Str(module.source.clone()),
            );
        }
        let code = Rc::new(CodeObject {
            name: Name::from(module.name.as_str()),
            params: Vec::new(),
            local_names: module.local_names,
            globals: module.globals,
            instructions: module.instructions.into_iter().map(Rc::new).collect(),
            line: None,
            is_module: true,
        });
        let mut frame = Frame {
            code,
            ip: 0,
            stack: Vec::with_capacity(64),
            locals: Vec::new(),
            captured: HashMap::new(),
            handlers: Vec::new(),
        };
        self.execute_frame(&mut frame)
    }

    fn execute_frame(&mut self, frame: &mut Frame) -> PyResult<Value> {
        self.depth += 1;
        if self.depth > 900 {
            self.depth -= 1;
            return Err(PyRuntimeError::new_err("maximum recursion depth exceeded"));
        }
        let result = self.run_frame(frame);
        self.depth -= 1;
        result
    }

    fn run_frame(&mut self, frame: &mut Frame) -> PyResult<Value> {
        let py = self.py;
        loop {
            if frame.ip >= frame.code.instructions.len() {
                return Ok(Value::None);
            }
            let instruction = frame.code.instructions[frame.ip].as_ref().clone();
            frame.ip += 1;
            let line = instruction.line;
            match instruction.op {
                Op::LoadConst(index) => {
                    let value = self
                        .constants
                        .get(index)
                        .ok_or_else(|| value_error("invalid constant index"))?
                        .clone_value(py);
                    frame.stack.push(value);
                }
                Op::LoadLocal(slot) => {
                    let value = frame
                        .locals
                        .get(slot)
                        .ok_or_else(|| value_error("invalid local slot"))?
                        .clone_value(py);
                    frame.stack.push(value);
                }
                Op::StoreLocal(slot) => {
                    let value = self.pop(frame)?;
                    if slot >= frame.locals.len() {
                        frame.locals.resize(slot + 1, Value::None);
                    }
                    frame.locals[slot] = value;
                }
                Op::LoadName(name) | Op::LoadGlobal(name) => {
                    let value = self.lookup(&name, frame)?;
                    frame.stack.push(value);
                }
                Op::LoadBuiltin(name) => {
                    frame.stack.push(Value::Builtin(name.to_string()));
                }
                Op::StoreName(name) => {
                    let value = self.pop(frame)?;
                    self.globals.borrow_mut().insert(Name::from(name.as_ref()), value);
                }
                Op::StoreGlobal(name) => {
                    let value = self.pop(frame)?;
                    self.globals.borrow_mut().insert(Name::from(name.as_ref()), value);
                }
                Op::DeleteName(name) => {
                    self.globals.borrow_mut().remove(name.as_ref());
                }
                Op::DeleteGlobal(name) => {
                    self.globals.borrow_mut().remove(name.as_ref());
                }
                Op::LoadAttr(name) => {
                    let object = self.pop(frame)?;
                    let value = self.get_attribute(object, &name)?;
                    frame.stack.push(value);
                }
                Op::StoreAttr(name) => {
                    let object = self.pop(frame)?;
                    let value = self.pop(frame)?;
                    self.set_attribute(object, &name, value)?;
                }
                Op::DeleteAttr(name) => {
                    let object = self.pop(frame)?;
                    self.delete_attribute(object, &name)?;
                }
                Op::BinarySubscr => {
                    let index = self.pop(frame)?;
                    let object = self.pop(frame)?;
                    let value = self.subscript(object, index)?;
                    frame.stack.push(value);
                }
                Op::StoreSubscr => {
                    let index = self.pop(frame)?;
                    let object = self.pop(frame)?;
                    let value = self.pop(frame)?;
                    self.store_subscript(object, index, value)?;
                }
                Op::DeleteSubscr => {
                    let index = self.pop(frame)?;
                    let object = self.pop(frame)?;
                    self.delete_subscript(object, index)?;
                }
                Op::FastBinLocal {
                    lhs,
                    rhs,
                    dst,
                    kind,
                } => {
                    let left = frame
                        .locals
                        .get(lhs)
                        .ok_or_else(|| value_error("invalid local slot"))?
                        .clone_value(py);
                    let right = frame
                        .locals
                        .get(rhs)
                        .ok_or_else(|| value_error("invalid local slot"))?
                        .clone_value(py);
                    let value = self.binary(kind, left, right)?;
                    if dst >= frame.locals.len() {
                        frame.locals.resize(dst + 1, Value::None);
                    }
                    frame.locals[dst] = value;
                }
                Op::FastBinLocalConst {
                    lhs,
                    constant,
                    dst,
                    kind,
                } => {
                    let left = frame
                        .locals
                        .get(lhs)
                        .ok_or_else(|| value_error("invalid local slot"))?
                        .clone_value(py);
                    let right = self
                        .constants
                        .get(constant)
                        .ok_or_else(|| value_error("invalid constant index"))?
                        .clone_value(py);
                    let value = self.binary(kind, left, right)?;
                    if dst >= frame.locals.len() {
                        frame.locals.resize(dst + 1, Value::None);
                    }
                    frame.locals[dst] = value;
                }
                Op::RegBin {
                    dst,
                    lhs,
                    rhs,
                    kind,
                } => {
                    let left = self.operand_value(frame, lhs)?;
                    let right = self.operand_value(frame, rhs)?;
                    let value = self.binary(kind, left, right)?;
                    self.set_local(frame, dst, value);
                }
                Op::RegMove { dst, src } => {
                    let value = self.operand_value(frame, src)?;
                    self.set_local(frame, dst, value);
                }
                Op::RegUnary { dst, src, kind } => {
                    let value = self.operand_value(frame, src)?;
                    let value = self.unary(kind, value)?;
                    self.set_local(frame, dst, value);
                }
                Op::RegCompare {
                    dst,
                    lhs,
                    rhs,
                    kind,
                } => {
                    let left = self.operand_value(frame, lhs)?;
                    let right = self.operand_value(frame, rhs)?;
                    let value = self.compare(kind, &left, &right)?;
                    self.set_local(frame, dst, Value::Bool(value));
                }
                Op::BinaryOp(kind) => {
                    let right = self.pop(frame)?;
                    let left = self.pop(frame)?;
                    let value = self.binary(kind, left, right)?;
                    frame.stack.push(value);
                }
                Op::UnaryOp(kind) => {
                    let value = self.pop(frame)?;
                    let result = self.unary(kind, value)?;
                    frame.stack.push(result);
                }
                Op::CompareOp(kind) => {
                    let right = self.pop(frame)?;
                    let left = self.pop(frame)?;
                    let result = self.compare(kind, &left, &right)?;
                    frame.stack.push(Value::Bool(result));
                }
                Op::CompareChain(kinds) => {
                    let count = kinds.len() + 1;
                    let values = self.pop_items(frame, count)?;
                    let mut result = true;
                    for (index, kind) in kinds.iter().enumerate() {
                        if !self.compare(*kind, &values[index], &values[index + 1])? {
                            result = false;
                            break;
                        }
                    }
                    frame.stack.push(Value::Bool(result));
                }
                Op::BuildList(count) => {
                    let items = self.pop_items(frame, count)?;
                    frame.stack.push(Value::List(Rc::new(RefCell::new(items))));
                }
                Op::BuildTuple(count) => {
                    let items = self.pop_items(frame, count)?;
                    frame.stack.push(Value::Tuple(items));
                }
                Op::BuildSet(count) => {
                    let items = self.pop_items(frame, count)?;
                    let mut map = HashMap::new();
                    let mut list = Vec::new();
                    for item in items {
                        if let Ok(key) = DictKey::try_from(&item) {
                            if !map.contains_key(&key) {
                                map.insert(key, Value::None);
                                list.push(item);
                            }
                        } else {
                            return Err(type_error("unhashable type"));
                        }
                    }
                    frame.stack.push(Value::Set(Rc::new(RefCell::new(list))));
                }
                Op::BuildDict(count) => {
                    let mut map = HashMap::with_capacity(count);
                    for _ in 0..count {
                        let value = self.pop(frame)?;
                        let key = self.pop(frame)?;
                        let key = DictKey::try_from(&key)
                            .map_err(|_| type_error("unhashable type"))?;
                        map.insert(key, value);
                    }
                    frame
                        .stack
                        .push(Value::Dict(Rc::new(RefCell::new(map))));
                }
                Op::BuildSlice(count) => {
                    let step = if count >= 3 {
                        self.pop_optional_int(frame)?
                    } else {
                        None
                    };
                    let stop = if count >= 2 {
                        self.pop_optional_int(frame)?
                    } else {
                        None
                    };
                    let start = if count >= 1 {
                        self.pop_optional_int(frame)?
                    } else {
                        None
                    };
                    frame.stack.push(Value::Slice(SliceValue {
                        start,
                        stop,
                        step,
                    }));
                }
                Op::UnpackSequence(count) => {
                    let value = self.pop(frame)?;
                    let items = self.sequence_items(&value)?;
                    if items.len() != count {
                        return Err(value_error(format!(
                            "not enough values to unpack (expected {count}, got {})",
                            items.len()
                        )));
                    }
                    for item in items.into_iter().rev() {
                        frame.stack.push(item);
                    }
                }
                Op::PopTop => {
                    self.pop(frame)?;
                }
                Op::DupTop => {
                    let value = self
                        .peek(frame, 0)?
                        .clone_value(py);
                    frame.stack.push(value);
                }
                Op::DupTopTwo => {
                    let first = self.peek(frame, 1)?.clone_value(py);
                    let second = self.peek(frame, 0)?.clone_value(py);
                    frame.stack.push(first);
                    frame.stack.push(second);
                }
                Op::RotTwo => {
                    let length = frame.stack.len();
                    if length < 2 {
                        return Err(value_error("stack underflow"));
                    }
                    frame.stack.swap(length - 1, length - 2);
                }
                Op::RotThree => {
                    let length = frame.stack.len();
                    if length < 3 {
                        return Err(value_error("stack underflow"));
                    }
                    let top = frame.stack.remove(length - 1);
                    frame.stack.insert(length - 3, top);
                }
                Op::Jump(target) => {
                    frame.ip = target;
                }
                Op::PopJumpIfFalse(target) => {
                    let value = self.pop(frame)?;
                    if !value.truthy(py)? {
                        frame.ip = target;
                    }
                }
                Op::PopJumpIfTrue(target) => {
                    let value = self.pop(frame)?;
                    if value.truthy(py)? {
                        frame.ip = target;
                    }
                }
                Op::JumpIfFalseOrPop(target) => {
                    let value = self.peek(frame, 0)?.clone_value(py);
                    if !value.truthy(py)? {
                        frame.ip = target;
                    } else {
                        self.pop(frame)?;
                    }
                }
                Op::JumpIfTrueOrPop(target) => {
                    let value = self.peek(frame, 0)?.clone_value(py);
                    if value.truthy(py)? {
                        frame.ip = target;
                    } else {
                        self.pop(frame)?;
                    }
                }
                Op::GetIter => {
                    let value = self.pop(frame)?;
                    let iterator = self.make_iterator(value)?;
                    frame.stack.push(iterator);
                }
                Op::ForIter(target) => {
                    if self.try_native_loop(frame, target)? {
                        continue;
                    }
                    let iterator = self
                        .peek(frame, 0)?
                        .clone_value(py);
                    match self.iterator_next(&iterator)? {
                        Some(value) => frame.stack.push(value),
                        None => {
                            self.pop(frame)?;
                            frame.ip = target;
                        }
                    }
                }
                Op::ReturnValue => {
                    return self.pop(frame);
                }
                Op::Call {
                    positional,
                    keywords,
                } => {
                    let mut keyword_values = Vec::with_capacity(keywords.len());
                    for _ in 0..keywords.len() {
                        keyword_values.push(self.pop(frame)?);
                    }
                    let args = self.pop_items(frame, positional)?;
                    let callable = self.pop(frame)?;
                    let mut kwargs: Vec<(Name, Value)> = Vec::with_capacity(keywords.len());
                    for (name, value) in keywords.into_iter().zip(keyword_values.into_iter().rev()) {
                        kwargs.push((name, value));
                    }
                    let result = self.call(callable, args, kwargs)?;
                    frame.stack.push(result);
                }
                Op::CallEx {
                    positional,
                    keywords,
                    varargs,
                    varkw,
                } => {
                    let varkw_value = if varkw { Some(self.pop(frame)?) } else { None };
                    let mut keyword_values = Vec::with_capacity(keywords.len());
                    for _ in 0..keywords.len() {
                        keyword_values.push(self.pop(frame)?);
                    }
                    let extra_args = if varargs { Some(self.pop(frame)?) } else { None };
                    let mut args = self.pop_items(frame, positional)?;
                    if let Some(extra) = extra_args {
                        args.extend(self.sequence_items(&extra)?);
                    }
                    let callable = self.pop(frame)?;
                    let mut kwargs: Vec<(Name, Value)> = Vec::with_capacity(keywords.len());
                    for (name, value) in keywords.into_iter().zip(keyword_values.into_iter().rev()) {
                        kwargs.push((name, value));
                    }
                    if let Some(extra) = varkw_value {
                        let items = self.mapping_items(&extra)?;
                        for (key, value) in items {
                            let key = match key {
                                Value::Str(s) => s,
                                other => self.py_str(&other)?,
                            };
                            kwargs.push((Name::from(key.as_str()), value));
                        }
                    }
                    let result = self.call(callable, args, kwargs)?;
                    frame.stack.push(result);
                }
                Op::MakeFunction {
                    name,
                    params,
                    defaults,
                    code,
                    local_names,
                    globals,
                    line: function_line,
                } => {
                    let default_values = self.pop_items(frame, defaults)?;
                    let captured = self.capture(frame);
                    let code = Rc::new(CodeObject {
                        name,
                        params,
                        local_names,
                        globals,
                        instructions: code.into_iter().map(Rc::new).collect(),
                        line: function_line,
                        is_module: false,
                    });
                    frame.stack.push(Value::Function(Rc::new(FunctionValue {
                        code,
                        defaults: default_values,
                        captured,
                        module_globals: Rc::clone(&self.globals),
                    })));
                }
                Op::ImportName {
                    module,
                    level,
                    fromlist,
                } => {
                    let value = self.import_module(&module, level, &fromlist)?;
                    frame.stack.push(value);
                }
                Op::ImportFrom(name) => {
                    let module = self.pop(frame)?;
                    let value = self.attribute_from(module, &name)?;
                    frame.stack.push(value);
                }
                Op::ImportStar => {
                    let module = self.pop(frame)?;
                    self.import_star(module)?;
                }
                Op::EnterWith => {
                    let manager = self.pop(frame)?;
                    let exit = self.get_attribute(manager.clone(), "__exit__")?;
                    let entered = self.call(self.get_attribute(manager, "__enter__")?, Vec::new(), Vec::new())?;
                    frame.stack.push(exit);
                    frame.stack.push(entered);
                }
                Op::ExitWith => {
                    let exit = self.pop(frame)?;
                    self.call(
                        exit,
                        vec![Value::None, Value::None, Value::None],
                        Vec::new(),
                    )?;
                }
                Op::FormatValue { conversion, spec } => {
                    let value = self.pop(frame)?;
                    let mut text = match conversion {
                        115 => self.py_str(&value)?,
                        114 => self.py_repr(&value)?,
                        97 => self.py_ascii(&value)?,
                        _ => self.py_str(&value)?,
                    };
                    if let Some(spec) = spec {
                        text = self.format_with_spec(&value, &spec)?;
                    }
                    frame.stack.push(Value::Str(text));
                }
                Op::BuildString(count) => {
                    let items = self.pop_items(frame, count)?;
                    let mut text = String::new();
                    for item in items {
                        text.push_str(&self.py_str(&item)?);
                    }
                    frame.stack.push(Value::Str(text));
                }
                Op::TryBegin(_) | Op::TryEnd => {}
                Op::GetIterator => {
                    let value = self.pop(frame)?;
                    let iterator = self.make_iterator(value)?;
                    frame.stack.push(iterator);
                }
                Op::IterNext(target) => {
                    let iterator = self.peek(frame, 0)?.clone_value(py);
                    match self.iterator_next(&iterator)? {
                        Some(value) => frame.stack.push(value),
                        None => { self.pop(frame)?; frame.ip = target; }
                    }
                }
                Op::Raise | Op::RaiseVarargs(_) => {
                    let value = self.pop(frame)?;
                    return Err(self.as_exception(value));
                }
                Op::Assert => {
                    let condition = self.pop(frame)?;
                    if !condition.truthy(py)? {
                        return Err(PyRuntimeError::new_err("AssertionError"));
                    }
                }
                Op::ChainedCompare(count) => {
                    let mut values = self.pop_items(frame, count)?;
                    values.reverse();
                    for pair in values.windows(2) {
                        if !self.compare(CompareOpKind::Eq, &pair[0], &pair[1])? {
                            frame.stack.push(Value::Bool(false));
                            break;
                        }
                    }
                    if values.len() >= 2 {
                        let eq = values.windows(2).all(|pair| {
                            self.compare(CompareOpKind::Eq, &pair[0], &pair[1])
                                .unwrap_or(false)
                        });
                        if eq {
                            frame.stack.push(Value::Bool(true));
                        }
                    }
                }
                Op::ListAppend | Op::SetAdd | Op::MapAdd => {}
                Op::ClassBuild { .. } => {
                    return Err(PyRuntimeError::new_err(
                        "class definitions require the Python runtime",
                    ));
                }
            }
            if let Some(line) = line {
                if line == 0 {
                    return Err(value_error("invalid source line"));
                }
            }
        }
    }

    fn try_native_loop(&mut self, frame: &mut Frame, target: usize) -> PyResult<bool> {
        let loop_index = frame.ip - 1;
        if target <= frame.ip || target > frame.code.instructions.len() {
            return Ok(false);
        }
        let iterator_rc = match frame.stack.last() {
            Some(Value::Iterator(rc)) => Rc::clone(rc),
            _ => return Ok(false),
        };
        let (start_value, stop, step) = {
            let borrow = iterator_rc.borrow();
            match &*borrow {
                IterValue::Range {
                    current,
                    stop,
                    step,
                } => (*current, *stop, *step),
                _ => return Ok(false),
            }
        };
        if step == 0 {
            return Ok(false);
        }
        if (step > 0 && start_value >= stop) || (step < 0 && start_value <= stop) {
            return Ok(false);
        }
        let mut raw_steps = Vec::with_capacity(target - frame.ip);
        for instruction in frame.code.instructions[frame.ip..target].iter() {
            match &instruction.op {
                Op::StoreLocal(slot) => raw_steps.push(FastStep::Store(*slot)),
                Op::RegBin {
                    dst,
                    lhs,
                    rhs,
                    kind,
                } => raw_steps.push(FastStep::Bin {
                    dst: *dst,
                    lhs: *lhs,
                    rhs: *rhs,
                    kind: *kind,
                }),
                Op::RegMove { dst, src } => raw_steps.push(FastStep::Move {
                    dst: *dst,
                    src: *src,
                }),
                Op::RegUnary { dst, src, kind } => raw_steps.push(FastStep::Unary {
                    dst: *dst,
                    src: *src,
                    kind: *kind,
                }),
                Op::RegCompare {
                    dst,
                    lhs,
                    rhs,
                    kind,
                } => raw_steps.push(FastStep::Compare {
                    dst: *dst,
                    lhs: *lhs,
                    rhs: *rhs,
                    kind: *kind,
                }),
                Op::Jump(back) if *back == loop_index => {}
                _ => return Ok(false),
            }
        }
        if raw_steps.is_empty() {
            return Ok(false);
        }
        let mut slots: Vec<usize> = Vec::new();
        let mut writes: Vec<bool> = Vec::new();
        let mut register = |slots: &mut Vec<usize>, slot: usize| -> usize {
            match slots.iter().position(|item| *item == slot) {
                Some(index) => index,
                None => {
                    slots.push(slot);
                    slots.len() - 1
                }
            }
        };
        let mut steps: Vec<FastRegStep> = Vec::with_capacity(raw_steps.len());
        for step in raw_steps {
            match step {
                FastStep::Store(slot) => {
                    let index = register(&mut slots, slot);
                    steps.push(FastRegStep::Store(index));
                }
                FastStep::Move { dst, src } => {
                    let dst_index = register(&mut slots, dst);
                    steps.push(FastRegStep::Move {
                        dst: dst_index,
                        src: fast_register_operand(&mut slots, &self.constants, src).ok_or_else(|| value_error("invalid operand"))?,
                    });
                }
                FastStep::Bin {
                    dst,
                    lhs,
                    rhs,
                    kind,
                } => {
                    let dst_index = register(&mut slots, dst);
                    steps.push(FastRegStep::Bin {
                        dst: dst_index,
                        lhs: fast_register_operand(&mut slots, &self.constants, lhs).ok_or_else(|| value_error("invalid operand"))?,
                        rhs: fast_register_operand(&mut slots, &self.constants, rhs).ok_or_else(|| value_error("invalid operand"))?,
                        kind,
                    });
                }
                FastStep::Unary { dst, src, kind } => {
                    let dst_index = register(&mut slots, dst);
                    steps.push(FastRegStep::Unary {
                        dst: dst_index,
                        src: fast_register_operand(&mut slots, &self.constants, src).ok_or_else(|| value_error("invalid operand"))?,
                        kind,
                    });
                }
                FastStep::Compare {
                    dst,
                    lhs,
                    rhs,
                    kind,
                } => {
                    let dst_index = register(&mut slots, dst);
                    steps.push(FastRegStep::Compare {
                        dst: dst_index,
                        lhs: fast_register_operand(&mut slots, &self.constants, lhs).ok_or_else(|| value_error("invalid operand"))?,
                        rhs: fast_register_operand(&mut slots, &self.constants, rhs).ok_or_else(|| value_error("invalid operand"))?,
                        kind,
                    });
                }
            }
        }
        for step in &steps {
            match step {
                FastRegStep::Store(index) => {
                    writes.resize(slots.len().max(*index + 1), false);
                    writes[*index] = true;
                }
                FastRegStep::Move { dst, .. }
                | FastRegStep::Bin { dst, .. }
                | FastRegStep::Unary { dst, .. }
                | FastRegStep::Compare { dst, .. } => {
                    writes.resize(slots.len().max(*dst + 1), false);
                    writes[*dst] = true;
                }
            }
        }
        let mut registers: Vec<Option<i128>> = Vec::with_capacity(slots.len());
        for slot in &slots {
            let value = frame.locals.get(*slot).and_then(Value::as_int);
            registers.push(value.map(i128::from));
        }
        let mut current = start_value;
        while (step > 0 && current < stop) || (step < 0 && current > stop) {
            let mut failed = false;
            for step in &steps {
                let result = match step {
                    FastRegStep::Store(index) => {
                        registers[*index] = Some(i128::from(current));
                        true
                    }
                    FastRegStep::Move { dst, src } => {
                        match read_register(&registers, *src) {
                            Some(value) => {
                                registers[*dst] = Some(value);
                                true
                            }
                            None => false,
                        }
                    }
                    FastRegStep::Bin {
                        dst,
                        lhs,
                        rhs,
                        kind,
                    } => {
                        match (
                            read_register(&registers, *lhs),
                            read_register(&registers, *rhs),
                            fast_wide_bin(*kind, read_register(&registers, *lhs), read_register(&registers, *rhs)),
                        ) {
                            (Some(_), Some(_), Some(value)) => {
                                registers[*dst] = Some(value);
                                true
                            }
                            _ => false,
                        }
                    }
                    FastRegStep::Unary { dst, src, kind } => {
                        match read_register(&registers, *src)
                            .and_then(|value| fast_wide_unary(*kind, value))
                        {
                            Some(value) => {
                                registers[*dst] = Some(value);
                                true
                            }
                            None => false,
                        }
                    }
                    FastRegStep::Compare {
                        dst,
                        lhs,
                        rhs,
                        kind,
                    } => match (
                        read_register(&registers, *lhs),
                        read_register(&registers, *rhs),
                    ) {
                        (Some(a), Some(b)) => {
                            registers[*dst] = Some(i128::from(fast_wide_compare(*kind, a, b)));
                            true
                        }
                        _ => false,
                    },
                };
                if !result {
                    failed = true;
                    break;
                }
            }
            if failed {
                return Ok(false);
            }
            current += step;
        }
        for (index, slot) in slots.iter().enumerate() {
            if !writes.get(index).copied().unwrap_or(false) {
                continue;
            }
            if let Some(value) = registers[index] {
                if value < i64::MIN as i128 || value > i64::MAX as i128 {
                    return Ok(false);
                }
                self.set_local(frame, *slot, Value::Int(value as i64));
            }
        }
        {
            let mut borrow = iterator_rc.borrow_mut();
            if let IterValue::Range { current: state, .. } = &mut *borrow {
                *state = current;
            }
        }
        self.pop(frame)?;
        frame.ip = target;
        Ok(true)
    }

    fn operand_value(&self, frame: &Frame, operand: Operand) -> PyResult<Value> {
        match operand {
            Operand::Local(slot) => frame
                .locals
                .get(slot)
                .map(|value| value.clone_value(self.py))
                .ok_or_else(|| value_error("invalid local slot")),
            Operand::Const(index) => self
                .constants
                .get(index)
                .map(|value| value.clone_value(self.py))
                .ok_or_else(|| value_error("invalid constant index")),
        }
    }

    fn set_local(&self, frame: &mut Frame, slot: usize, value: Value) {
        if slot >= frame.locals.len() {
            frame.locals.resize(slot + 1, Value::None);
        }
        frame.locals[slot] = value;
    }

    fn pop(&self, frame: &mut Frame) -> PyResult<Value> {
        frame
            .stack
            .pop()
            .ok_or_else(|| value_error("stack underflow"))
    }

    fn peek<'a>(&self, frame: &'a Frame, depth: usize) -> PyResult<&'a Value> {
        frame
            .stack
            .len()
            .checked_sub(depth + 1)
            .and_then(|index| frame.stack.get(index))
            .ok_or_else(|| value_error("stack underflow"))
    }

    fn pop_items(&self, frame: &mut Frame, count: usize) -> PyResult<Vec<Value>> {
        if frame.stack.len() < count {
            return Err(value_error("stack underflow"));
        }
        let start = frame.stack.len() - count;
        Ok(frame.stack.split_off(start))
    }

    fn capture(&self, frame: &Frame) -> HashMap<Name, Value> {
        let mut captured = frame.captured.clone();
        for (index, name) in frame.code.local_names.iter().enumerate() {
            if let Some(value) = frame.locals.get(index) {
                captured.insert(Name::clone(name), value.clone_value(self.py));
            }
        }
        captured
    }

    fn lookup(&self, name: &str, frame: &Frame) -> PyResult<Value> {
        if let Some(index) = frame.code.local_names.iter().position(|item| item.as_ref() == name) {
            if let Some(value) = frame.locals.get(index) {
                return Ok(value.clone_value(self.py));
            }
        }
        if let Some(value) = frame.captured.get(name) {
            return Ok(value.clone_value(self.py));
        }
        if let Some(value) = self.globals.borrow().get(name) {
            return Ok(value.clone_value(self.py));
        }
        if let Some(value) = builtin_value(name) {
            return Ok(value);
        }
        Err(name_error(name))
    }

    fn import_module(&self, module: &str, level: i32, fromlist: &[Name]) -> PyResult<Value> {
        let py = self.py;
        let imported = if level == 0 {
            py.import(module)?.into_any()
        } else {
            let builtins = py.import("builtins")?;
            let package = self
                .globals
                .borrow()
                .get("__package__")
                .and_then(|value| match value {
                    Value::Str(text) => Some(text.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            builtins
                .getattr("__import__")?
                .call1((
                    module,
                    package,
                    Value::None.to_py(py)?,
                    fromlist.iter().map(|name| name.to_string()).collect::<Vec<_>>(),
                    level,
                ))?
                .cast_into::<PyAny>()?
        };
        Ok(Value::PyObj(imported.unbind()))
    }

    fn import_star(&self, module: Value) -> PyResult<()> {
        let py = self.py;
        let object = module.to_py(py)?;
        let object = object.bind(py);
        let dict = object.getattr("__dict__")?;
        let items: Vec<(String, Py<PyAny>)> = dict
            .cast::<PyDict>()?
            .iter()
            .filter_map(|(key, value)| {
                let name = key.extract::<String>().ok()?;
                if name.starts_with('_') {
                    None
                } else {
                    Some((name, value.unbind()))
                }
            })
            .collect();
        let mut globals = self.globals.borrow_mut();
        for (name, value) in items {
            globals.insert(Name::from(name.as_str()), Value::PyObj(value));
        }
        Ok(())
    }

    fn attribute_from(&self, module: Value, name: &str) -> PyResult<Value> {
        match &module {
            Value::PyObj(object) => {
                let attribute = object.bind(self.py).getattr(name)?;
                Ok(Value::PyObj(attribute.unbind()))
            }
            _ => self.get_attribute(module, name),
        }
    }

    fn get_attribute(&self, object: Value, name: &str) -> PyResult<Value> {
        let py = self.py;
        match &object {
            Value::PyObj(obj) => {
                let value = obj.bind(py).getattr(name)?;
                Ok(Value::PyObj(value.unbind()))
            }
            Value::List(_)
            | Value::Dict(_)
            | Value::Str(_)
            | Value::Tuple(_)
            | Value::Bytes(_)
            | Value::Set(_) => Ok(Value::Method(Rc::new(MethodValue {
                receiver: object.clone_value(py),
                name: name.to_string(),
            }))),
            _ => {
                let value = object.to_py(py)?;
                let attribute = value.bind(py).getattr(name)?;
                Ok(Value::PyObj(attribute.unbind()))
            }
        }
    }

    fn set_attribute(&self, object: Value, name: &str, value: Value) -> PyResult<()> {
        let py = self.py;
        let object = object.to_py(py)?;
        object.bind(py).setattr(name, value.to_py(py)?)?;
        Ok(())
    }

    fn delete_attribute(&self, object: Value, name: &str) -> PyResult<()> {
        let py = self.py;
        let object = object.to_py(py)?;
        object.bind(py).delattr(name)?;
        Ok(())
    }

    fn make_iterator(&self, value: Value) -> PyResult<Value> {
        let py = self.py;
        match value {
            Value::Range(range) => Ok(Value::Iterator(Rc::new(RefCell::new(
                IterValue::Range {
                    current: range.start,
                    stop: range.stop,
                    step: range.step,
                },
            )))),
            Value::List(list) => Ok(Value::Iterator(Rc::new(RefCell::new(
                IterValue::Items {
                    values: list.borrow().iter().map(|v| v.clone_value(py)).collect(),
                    index: 0,
                },
            )))),
            Value::Tuple(items) => Ok(Value::Iterator(Rc::new(RefCell::new(
                IterValue::Items {
                    values: items,
                    index: 0,
                },
            )))),
            Value::Str(text) => Ok(Value::Iterator(Rc::new(RefCell::new(
                IterValue::Items {
                    values: text.chars().map(|c| Value::Str(c.to_string())).collect(),
                    index: 0,
                },
            )))),
            Value::Bytes(bytes) => Ok(Value::Iterator(Rc::new(RefCell::new(
                IterValue::Items {
                    values: bytes.into_iter().map(|b| Value::Int(b as i64)).collect(),
                    index: 0,
                },
            )))),
            Value::Dict(dict) => {
                let values = dict
                    .borrow()
                    .keys()
                    .map(|key| key_to_value(key, py))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(Value::Iterator(Rc::new(RefCell::new(
                    IterValue::Items {
                        values,
                        index: 0,
                    },
                ))))
            }
            Value::Set(set) => Ok(Value::Iterator(Rc::new(RefCell::new(
                IterValue::Items {
                    values: set.borrow().iter().map(|v| v.clone_value(py)).collect(),
                    index: 0,
                },
            )))),
            Value::Iterator(_) => Ok(value),
            other => {
                let object = other.to_py(py)?;
                let iterator = object.bind(py).try_iter()?;
                Ok(Value::PyObj(iterator.unbind().into()))
            }
        }
    }

    fn iterator_next(&self, iterator: &Value) -> PyResult<Option<Value>> {
        let py = self.py;
        match iterator {
            Value::Iterator(value) => {
                let mut borrow = value.borrow_mut();
                match &mut *borrow {
                    IterValue::Range {
                        current,
                        stop,
                        step,
                    } => {
                        if (*step > 0 && *current >= *stop) || (*step < 0 && *current <= *stop) {
                            Ok(None)
                        } else {
                            let item = *current;
                            *current += *step;
                            Ok(Some(Value::Int(item)))
                        }
                    }
                    IterValue::Items { values, index } => {
                        if *index < values.len() {
                            let item = values[*index].clone_value(py);
                            *index += 1;
                            Ok(Some(item))
                        } else {
                            Ok(None)
                        }
                    }
                }
            }
            Value::PyObj(object) => {
                let bound = object.bind(py);
                match bound.call_method0("__next__") {
                    Ok(value) => Ok(Some(Value::PyObj(value.unbind()))),
                    Err(error) => {
                        if error.is_instance_of::<PyStopIteration>(py) {
                            Ok(None)
                        } else {
                            Err(error)
                        }
                    }
                }
            }
            Value::List(list) => {
                if list.borrow().is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(list.borrow_mut().remove(0)))
                }
            }
            _ => Err(type_error("object is not an iterator")),
        }
    }

    fn call(
        &mut self,
        callable: Value,
        args: Vec<Value>,
        kwargs: Vec<(Name, Value)>,
    ) -> PyResult<Value> {
        let py = self.py;
        match callable {
            Value::Function(function) => self.call_function(function, args, kwargs),
            Value::Builtin(name) => self.call_builtin(&name, args, kwargs),
            Value::Method(method) => self.call_method(method, args, kwargs),
            Value::PyObj(object) => {
                let bound = object.bind(py);
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|value| value.to_py(py))
                    .collect::<PyResult<_>>()?;
                if kwargs.is_empty() {
                    let result = bound.call(pyo3::types::PyTuple::new(py, py_args)?, None)?;
                    Ok(Value::PyObj(result.unbind()))
                } else {
                    let dict = PyDict::new(py);
                    for (key, value) in kwargs {
                        dict.set_item(key.to_string(), value.to_py(py)?)?;
                    }
                    let result = bound.call(
                        pyo3::types::PyTuple::new(py, py_args)?,
                        Some(&dict),
                    )?;
                    Ok(Value::PyObj(result.unbind()))
                }
            }
            other => Err(type_error(format!(
                "{} object is not callable",
                self.type_name(&other)
            ))),
        }
    }

    fn call_function(
        &mut self,
        function: Rc<FunctionValue>,
        args: Vec<Value>,
        mut kwargs: Vec<(Name, Value)>,
    ) -> PyResult<Value> {
        if kwargs.is_empty() {
            if let Some(result) = self.try_jit_call(&function, &args)? {
                return Ok(result);
            }
        }
        let params = &function.code.params;
        if args.len() > params.len() {
            return Err(type_error(format!(
                "{}() takes {} positional argument(s) but {} were given",
                function.code.name,
                params.len(),
                args.len()
            )));
        }
        let mut locals = vec![Value::None; function.code.local_names.len()];
        let mut provided = vec![false; function.code.local_names.len()];
        for (index, param) in params.iter().enumerate() {
            let slot = function
                .code
                .local_names
                .iter()
                .position(|name| name == param)
                .ok_or_else(|| value_error("invalid function metadata"))?;
            if index < args.len() {
                locals[slot] = args[index].clone_value(self.py);
                provided[slot] = true;
            } else if let Some(position) = kwargs.iter().position(|(key, _)| key == param) {
                let value = kwargs.remove(position).1;
                locals[slot] = value;
                provided[slot] = true;
            } else if !function.defaults.is_empty() {
                let default_start = params.len() - function.defaults.len();
                if index >= default_start {
                    locals[slot] = function.defaults[index - default_start].clone_value(self.py);
                    provided[slot] = true;
                }
            }
        }
        if !kwargs.is_empty() {
            return Err(type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                function.code.name, kwargs[0].0
            )));
        }
        for (index, param) in params.iter().enumerate() {
            let slot = function.code.local_names.iter().position(|name| name == param);
            if let Some(slot) = slot {
                if !provided[slot] {
                    let _ = index;
                    return Err(type_error(format!(
                        "{}() missing required argument '{param}'",
                        function.code.name
                    )));
                }
            }
        }
        let mut frame = Frame {
            code: Rc::clone(&function.code),
            ip: 0,
            stack: Vec::with_capacity(32),
            locals,
            captured: function.captured.clone(),
            handlers: Vec::new(),
        };
        self.execute_frame(&mut frame)
    }

    fn try_jit_call(
        &mut self,
        function: &Rc<FunctionValue>,
        args: &[Value],
    ) -> PyResult<Option<Value>> {
        if !function.defaults.is_empty() || args.len() != function.code.params.len() {
            return Ok(None);
        }
        let mut int_args = Vec::with_capacity(args.len());
        for value in args {
            match value.as_int() {
                Some(value) => int_args.push(value),
                None => return Ok(None),
            }
        }
        let key = Rc::as_ptr(&function.code);
        let cached = JIT_CACHE.with(|cache| cache.borrow().get(&key).cloned());
        let entry = match cached {
            Some(entry) => entry,
            None => {
                let built = jit::compile_int_fn(
                    &function.code.name,
                    function.code.params.len(),
                    function.code.local_names.len(),
                    &owned_instructions(&function.code),
                    &self.constants,
                )
                .map(Rc::new);
                JIT_CACHE.with(|cache| {
                    cache.borrow_mut().insert(key, built.clone());
                });
                built
            }
        };
        match entry {
            Some(jitted) => Ok(Some(Value::Int(jitted.call(&int_args)))),
            None => Ok(None),
        }
    }

    fn call_method(
        &mut self,
        method: Rc<MethodValue>,
        args: Vec<Value>,
        kwargs: Vec<(Name, Value)>,
    ) -> PyResult<Value> {
        let py = self.py;
        let receiver = method.receiver.clone_value(py);
        let name = method.name.as_str();
        match &receiver {
            Value::Str(text) => self.string_method(text, name, args),
            Value::List(list) => self.list_method(list, name, args),
            Value::Dict(dict) => self.dict_method(dict, name, args),
            Value::Tuple(items) => self.tuple_method(items, name, args),
            Value::Bytes(bytes) => self.bytes_method(bytes, name, args),
            Value::Set(set) => self.set_method(set, name, args),
            _ => {
                let object = receiver.to_py(py)?;
                let bound = object.bind(py).getattr(name)?;
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|value| value.to_py(py))
                    .collect::<PyResult<_>>()?;
                let dict = PyDict::new(py);
                for (key, value) in kwargs {
                    dict.set_item(key.to_string(), value.to_py(py)?)?;
                }
                let result = bound.call(
                    PyTuple::new(py, py_args)?,
                    Some(&dict),
                )?;
                Ok(Value::PyObj(result.unbind()))
            }
        }
    }

    fn string_method(
        &self,
        text: &str,
        name: &str,
        args: Vec<Value>,
    ) -> PyResult<Value> {
        let py = self.py;
        let arg = |index: usize| -> PyResult<&Value> {
            args.get(index).ok_or_else(|| type_error("missing argument"))
        };
        match name {
            "upper" => Ok(Value::Str(text.to_uppercase())),
            "lower" => Ok(Value::Str(text.to_lowercase())),
            "strip" => Ok(Value::Str(text.trim().to_string())),
            "lstrip" => Ok(Value::Str(text.trim_start().to_string())),
            "rstrip" => Ok(Value::Str(text.trim_end().to_string())),
            "replace" => {
                let old = self.py_str(arg(0)?)?;
                let new = self.py_str(arg(1)?)?;
                Ok(Value::Str(text.replace(&old, &new)))
            }
            "startswith" => {
                let prefix = self.py_str(arg(0)?)?;
                Ok(Value::Bool(text.starts_with(&prefix)))
            }
            "endswith" => {
                let suffix = self.py_str(arg(0)?)?;
                Ok(Value::Bool(text.ends_with(&suffix)))
            }
            "split" => {
                let parts: Vec<Value> = if args.is_empty() {
                    text.split_whitespace()
                        .map(|part| Value::Str(part.to_string()))
                        .collect()
                } else {
                    let separator = self.py_str(arg(0)?)?;
                    text.split(&separator)
                        .map(|part| Value::Str(part.to_string()))
                        .collect()
                };
                Ok(Value::List(Rc::new(RefCell::new(parts))))
            }
            "join" => {
                let items = self.sequence_items(arg(0)?)?;
                let mut out = String::new();
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(text);
                    }
                    out.push_str(&self.py_str(item)?);
                }
                Ok(Value::Str(out))
            }
            "format" => {
                let object = Value::Str(text.to_string()).to_py(py)?;
                let bound = object.bind(py).getattr("format")?;
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|value| value.to_py(py))
                    .collect::<PyResult<_>>()?;
                let result = bound.call(PyTuple::new(py, py_args)?, None)?;
                Ok(Value::Str(result.extract()?))
            }
            "find" => {
                let needle = self.py_str(arg(0)?)?;
                Ok(Value::Int(
                    text.find(&needle).map(|value| value as i64).unwrap_or(-1),
                ))
            }
            "count" => {
                let needle = self.py_str(arg(0)?)?;
                Ok(Value::Int(text.matches(&needle).count() as i64))
            }
            "isdigit" => Ok(Value::Bool(
                !text.is_empty() && text.chars().all(|c| c.is_ascii_digit()),
            )),
            "isalpha" => Ok(Value::Bool(
                !text.is_empty() && text.chars().all(|c| c.is_alphabetic()),
            )),
            "title" => Ok(Value::Str(
                text.split_whitespace()
                    .map(|word| {
                        let mut chars = word.chars();
                        match chars.next() {
                            Some(first) => format!(
                                "{}{}",
                                first.to_uppercase(),
                                chars.as_str().to_lowercase()
                            ),
                            None => String::new(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
            )),
            _ => {
                let object = Value::Str(text.to_string()).to_py(py)?;
                let bound = object.bind(py).getattr(name)?;
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|value| value.to_py(py))
                    .collect::<PyResult<_>>()?;
                let result = bound.call(PyTuple::new(py, py_args)?, None)?;
                Ok(Value::PyObj(result.unbind()))
            }
        }
    }

    fn list_method(
        &self,
        list: &Rc<RefCell<Vec<Value>>>,
        name: &str,
        args: Vec<Value>,
    ) -> PyResult<Value> {
        let py = self.py;
        match name {
            "append" => {
                list.borrow_mut().push(
                    args.into_iter()
                        .next()
                        .ok_or_else(|| type_error("append() takes one argument"))?,
                );
                Ok(Value::None)
            }
            "extend" => {
                let items = self.sequence_items(
                    args.first().ok_or_else(|| type_error("extend() takes one argument"))?,
                )?;
                list.borrow_mut().extend(items);
                Ok(Value::None)
            }
            "insert" => {
                let index = args
                    .first()
                    .and_then(Value::as_int)
                    .ok_or_else(|| type_error("insert() needs an index"))?;
                let value = args
                    .get(1)
                    .ok_or_else(|| type_error("insert() needs a value"))?
                    .clone_value(py);
                let mut items = list.borrow_mut();
                let length = items.len() as i64;
                let position = if index < 0 { (length + index).max(0) } else { index.min(length) };
                items.insert(position as usize, value);
                Ok(Value::None)
            }
            "pop" => {
                let index = args.first().and_then(Value::as_int).unwrap_or(-1);
                let mut items = list.borrow_mut();
                let length = items.len() as i64;
                let position = if index < 0 { length + index } else { index };
                if position < 0 || position >= length {
                    return Err(PyIndexError::new_err("pop index out of range"));
                }
                Ok(items.remove(position as usize))
            }
            "clear" => {
                list.borrow_mut().clear();
                Ok(Value::None)
            }
            "reverse" => {
                list.borrow_mut().reverse();
                Ok(Value::None)
            }
            "sort" => {
                let mut items = list.borrow_mut();
                let mut error = None;
                items.sort_by(|a, b| match self.compare(CompareOpKind::Lt, a, b) {
                    Ok(true) => std::cmp::Ordering::Less,
                    Ok(false) => match self.compare(CompareOpKind::Eq, a, b) {
                        Ok(true) => std::cmp::Ordering::Equal,
                        Ok(_) => std::cmp::Ordering::Greater,
                        Err(e) => {
                            error = Some(e);
                            std::cmp::Ordering::Equal
                        }
                    },
                    Err(e) => {
                        error = Some(e);
                        std::cmp::Ordering::Equal
                    }
                });
                if let Some(error) = error {
                    return Err(error);
                }
                Ok(Value::None)
            }
            "copy" => Ok(Value::List(Rc::new(RefCell::new(
                list.borrow().iter().map(|v| v.clone_value(py)).collect(),
            )))),
            "count" => {
                let target = args.first().ok_or_else(|| type_error("count() needs an argument"))?;
                let mut count = 0;
                for item in list.borrow().iter() {
                    if self.compare(CompareOpKind::Eq, item, target)? {
                        count += 1;
                    }
                }
                Ok(Value::Int(count))
            }
            "index" => {
                let target = args.first().ok_or_else(|| type_error("index() needs an argument"))?;
                for (index, item) in list.borrow().iter().enumerate() {
                    if self.compare(CompareOpKind::Eq, item, target)? {
                        return Ok(Value::Int(index as i64));
                    }
                }
                Err(value_error("value is not in list"))
            }
            _ => Err(type_error(format!("list has no attribute '{name}'"))),
        }
    }

    fn dict_method(
        &self,
        dict: &Rc<RefCell<HashMap<DictKey, Value>>>,
        name: &str,
        args: Vec<Value>,
    ) -> PyResult<Value> {
        let py = self.py;
        match name {
            "get" => {
                let key = DictKey::try_from(
                    args.first().ok_or_else(|| type_error("get() needs a key"))?,
                )
                .map_err(|_| type_error("unhashable type"))?;
                let fallback = args
                    .get(1)
                    .map(|value| value.clone_value(py))
                    .unwrap_or(Value::None);
                Ok(dict
                    .borrow()
                    .get(&key)
                    .map(|value| value.clone_value(py))
                    .unwrap_or(fallback))
            }
            "keys" => {
                let values = dict
                    .borrow()
                    .keys()
                    .map(|key| key_to_value(key, py))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(Value::List(Rc::new(RefCell::new(values))))
            }
            "values" => Ok(Value::List(Rc::new(RefCell::new(
                dict.borrow().values().map(|value| value.clone_value(py)).collect(),
            )))),
            "items" => {
                let mut items = Vec::new();
                for (key, value) in dict.borrow().iter() {
                    items.push(Value::Tuple(vec![
                        key_to_value(key, py)?,
                        value.clone_value(py),
                    ]));
                }
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            "pop" => {
                let key = DictKey::try_from(
                    args.first().ok_or_else(|| type_error("pop() needs a key"))?,
                )
                .map_err(|_| type_error("unhashable type"))?;
                dict.borrow_mut()
                    .remove(&key)
                    .map(|value| value)
                    .ok_or_else(|| PyKeyError::new_err("key not found"))
            }
            "update" => {
                let other = args.first().ok_or_else(|| type_error("update() needs an argument"))?;
                if let Value::Dict(other) = other {
                    let entries: Vec<(DictKey, Value)> = other
                        .borrow()
                        .iter()
                        .map(|(key, value)| (key.clone(), value.clone_value(py)))
                        .collect();
                    let mut target = dict.borrow_mut();
                    for (key, value) in entries {
                        target.insert(key, value);
                    }
                } else {
                    for (key, value) in self.mapping_items(other)? {
                        dict.borrow_mut().insert(
                            DictKey::try_from(&key).map_err(|_| type_error("unhashable type"))?,
                            value,
                        );
                    }
                }
                Ok(Value::None)
            }
            "clear" => {
                dict.borrow_mut().clear();
                Ok(Value::None)
            }
            "copy" => Ok(Value::Dict(Rc::new(RefCell::new(
                dict.borrow()
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone_value(py)))
                    .collect(),
            )))),
            _ => Err(type_error(format!("dict has no attribute '{name}'"))),
        }
    }

    fn tuple_method(&self, items: &[Value], name: &str, args: Vec<Value>) -> PyResult<Value> {
        match name {
            "count" => {
                let target = args.first().ok_or_else(|| type_error("count() needs an argument"))?;
                let mut count = 0;
                for item in items {
                    if self.compare(CompareOpKind::Eq, item, target)? {
                        count += 1;
                    }
                }
                Ok(Value::Int(count))
            }
            "index" => {
                let target = args.first().ok_or_else(|| type_error("index() needs an argument"))?;
                for (index, item) in items.iter().enumerate() {
                    if self.compare(CompareOpKind::Eq, item, target)? {
                        return Ok(Value::Int(index as i64));
                    }
                }
                Err(value_error("tuple.index(x): x not in tuple"))
            }
            _ => Err(type_error(format!("tuple has no attribute '{name}'"))),
        }
    }

    fn bytes_method(&self, _bytes: &[u8], name: &str, _args: Vec<Value>) -> PyResult<Value> {
        Err(type_error(format!("bytes has no attribute '{name}'")))
    }

    fn set_method(
        &self,
        set: &Rc<RefCell<Vec<Value>>>,
        name: &str,
        args: Vec<Value>,
    ) -> PyResult<Value> {
        match name {
            "add" => {
                let value = args
                    .into_iter()
                    .next()
                    .ok_or_else(|| type_error("add() needs an argument"))?;
                if !set.borrow().iter().any(|item| {
                    self.compare(CompareOpKind::Eq, item, &value).unwrap_or(false)
                }) {
                    set.borrow_mut().push(value);
                }
                Ok(Value::None)
            }
            "remove" | "discard" => {
                let value = args
                    .into_iter()
                    .next()
                    .ok_or_else(|| type_error("remove() needs an argument"))?;
                let position = set.borrow().iter().position(|item| {
                    self.compare(CompareOpKind::Eq, item, &value).unwrap_or(false)
                });
                if let Some(position) = position {
                    set.borrow_mut().remove(position);
                    Ok(Value::None)
                } else if name == "remove" {
                    Err(PyKeyError::new_err("value not found"))
                } else {
                    Ok(Value::None)
                }
            }
            "clear" => {
                set.borrow_mut().clear();
                Ok(Value::None)
            }
            _ => Err(type_error(format!("set has no attribute '{name}'"))),
        }
    }

    fn call_builtin(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kwargs: Vec<(Name, Value)>,
    ) -> PyResult<Value> {
        let py = self.py;
        match name {
            "__quantar_apply__" => {
                let module = py.import("lang_systems.runtime")?;
                let function = module.getattr("apply_quantar_operator")?;
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|value| value.to_py(py))
                    .collect::<PyResult<_>>()?;
                let result = function.call(PyTuple::new(py, py_args)?, None)?;
                Ok(Value::PyObj(result.unbind()))
            }
            "print" => {
                let mut separator = " ".to_string();
                let mut end = "\n".to_string();
                let mut file: Option<Py<PyAny>> = None;
                for (key, value) in kwargs {
                    match key.as_ref() {
                        "sep" => separator = self.py_str(&value)?,
                        "end" => end = self.py_str(&value)?,
                        "file" => file = Some(value.to_py(py)?),
                        _ => {}
                    }
                }
                let text = args
                    .iter()
                    .map(|value| self.py_str(value))
                    .collect::<PyResult<Vec<_>>>()?
                    .join(&separator);
                if let Some(file) = file {
                    file.bind(py).call_method1("write", (format!("{text}{end}"),))?;
                } else {
                    print!("{text}{end}");
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
                Ok(Value::None)
            }
            "input" => {
                let prompt = match args.first() {
                    Some(value) => self.py_str(value)?,
                    None => String::new(),
                };
                if !prompt.is_empty() {
                    print!("{prompt}");
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
                let mut line = String::new();
                std::io::stdin().read_line(&mut line)?;
                while line.ends_with('\n') || line.ends_with('\r') {
                    line.pop();
                }
                Ok(Value::Str(line))
            }
            "len" => {
                let value = args.first().ok_or_else(|| type_error("len() needs an argument"))?;
                Ok(Value::Int(self.length(value)? as i64))
            }
            "range" => {
                let numbers = args
                    .iter()
                    .map(|value| value.as_int().ok_or_else(|| type_error("range() expects integers")))
                    .collect::<PyResult<Vec<_>>>()?;
                let (start, stop, step) = match numbers.as_slice() {
                    [] => (0, 0, 1),
                    [stop] => (0, *stop, 1),
                    [start, stop] => (*start, *stop, 1),
                    [start, stop, step] => (*start, *stop, *step),
                    _ => return Err(type_error("range() takes at most 3 arguments")),
                };
                if step == 0 {
                    return Err(value_error("range() step argument must not be zero"));
                }
                Ok(Value::Range(RangeValue { start, stop, step }))
            }
            "int" => {
                if args.is_empty() {
                    return Ok(Value::Int(0));
                }
                let base = args.get(1).and_then(Value::as_int).unwrap_or(10);
                match &args[0] {
                    Value::Bool(value) => Ok(Value::Int(i64::from(*value))),
                    Value::Int(value) => Ok(Value::Int(*value)),
                    Value::BigInt(value) => Ok(Value::BigInt(value.clone())),
                    Value::Float(value) => Ok(Value::Int(*value as i64)),
                    Value::Str(text) => {
                        let trimmed = text.trim();
                        if let Ok(value) = trimmed.parse::<i64>() {
                            Ok(Value::Int(value))
                        } else if let Ok(value) = i64::from_str_radix(trimmed, base as u32) {
                            Ok(Value::Int(value))
                        } else if let Some(value) = BigInt::parse_bytes(trimmed.as_bytes(), base as u32) {
                            Ok(Value::BigInt(value))
                        } else {
                            Err(value_error(format!(
                                "invalid literal for int() with base {base}: '{text}'"
                            )))
                        }
                    }
                    Value::PyObj(value) => Ok(Value::PyObj(
                        py.import("builtins")?
                            .getattr("int")?
                            .call1((value.bind(py),))?
                            .unbind(),
                    )),
                    other => Err(type_error(format!(
                        "int() cannot convert {}",
                        self.type_name(other)
                    ))),
                }
            }
            "float" => match args.first() {
                None => Ok(Value::Float(0.0)),
                Some(Value::Float(value)) => Ok(Value::Float(*value)),
                Some(Value::Int(value)) => Ok(Value::Float(*value as f64)),
                Some(Value::Str(text)) => text
                    .trim()
                    .parse::<f64>()
                    .map(Value::Float)
                    .map_err(|_| value_error(format!("could not convert string to float: '{text}'"))),
                Some(other) => {
                    let value = other.to_py(py)?;
                    Ok(Value::Float(
                        py.import("builtins")?
                            .getattr("float")?
                            .call1((value.bind(py),))?
                            .extract()?,
                    ))
                }
            },
            "str" => match args.first() {
                None => Ok(Value::Str(String::new())),
                Some(value) => Ok(Value::Str(self.py_str(value)?)),
            },
            "repr" => match args.first() {
                None => Ok(Value::Str(String::new())),
                Some(value) => Ok(Value::Str(self.py_repr(value)?)),
            },
            "bool" => match args.first() {
                None => Ok(Value::Bool(false)),
                Some(value) => Ok(Value::Bool(value.truthy(py)?)),
            },
            "abs" => match args.first() {
                Some(Value::Int(value)) => Ok(Value::Int(value.abs())),
                Some(Value::Float(value)) => Ok(Value::Float(value.abs())),
                Some(Value::BigInt(value)) => Ok(Value::BigInt(value.abs())),
                Some(value) => {
                    let object = value.to_py(py)?;
                    Ok(Value::PyObj(
                        py.import("builtins")?.getattr("abs")?.call1((object.bind(py),))?.unbind(),
                    ))
                }
                None => Err(type_error("abs() needs an argument")),
            },
            "sum" => {
                let values = self.sequence_items(
                    args.first().ok_or_else(|| type_error("sum() needs an argument"))?,
                )?;
                let mut total = args
                    .get(1)
                    .map(|value| value.clone_value(py))
                    .unwrap_or(Value::Int(0));
                for value in values {
                    total = self.binary(BinOpKind::Add, total, value)?;
                }
                Ok(total)
            }
            "min" | "max" => {
                let values = if args.len() == 1 {
                    self.sequence_items(&args[0])?
                } else {
                    args
                };
                let mut best = values
                    .first()
                    .ok_or_else(|| value_error(format!("{name}() arg is an empty sequence")))?
                    .clone_value(py);
                for value in values.iter().skip(1) {
                    let comparison = if name == "min" {
                        self.compare(CompareOpKind::Lt, value, &best)?
                    } else {
                        self.compare(CompareOpKind::Gt, value, &best)?
                    };
                    if comparison {
                        best = value.clone_value(py);
                    }
                }
                Ok(best)
            }
            "sorted" => {
                let items = self.sequence_items(
                    args.first().ok_or_else(|| type_error("sorted() needs an argument"))?,
                )?;
                let mut items = items;
                let reverse = kwargs
                    .iter()
                    .find(|(key, _)| key.as_ref() == "reverse")
                    .map(|(_, value)| value.truthy(py))
                    .transpose()?
                    .unwrap_or(false);
                items.sort_by(|a, b| {
                    if self.compare(CompareOpKind::Lt, a, b).unwrap_or(false) {
                        std::cmp::Ordering::Less
                    } else if self.compare(CompareOpKind::Gt, a, b).unwrap_or(false) {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });
                if reverse {
                    items.reverse();
                }
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            "list" | "tuple" | "set" => {
                let items = match args.first() {
                    Some(value) => self.sequence_items(value)?,
                    None => Vec::new(),
                };
                match name {
                    "list" => Ok(Value::List(Rc::new(RefCell::new(items)))),
                    "tuple" => Ok(Value::Tuple(items)),
                    _ => Ok(Value::Set(Rc::new(RefCell::new(items)))),
                }
            }
            "dict" => {
                let mut map = HashMap::new();
                if let Some(value) = args.first() {
                    for (key, value) in self.mapping_items(value)? {
                        map.insert(
                            DictKey::try_from(&key).map_err(|_| type_error("unhashable type"))?,
                            value,
                        );
                    }
                }
                for (key, value) in kwargs {
                    map.insert(DictKey::Str(key.to_string()), value);
                }
                Ok(Value::Dict(Rc::new(RefCell::new(map))))
            }
            "enumerate" => {
                let items = self.sequence_items(
                    args.first().ok_or_else(|| type_error("enumerate() needs an argument"))?,
                )?;
                let start = args.get(1).and_then(Value::as_int).unwrap_or(0);
                let values = items
                    .into_iter()
                    .enumerate()
                    .map(|(index, value)| {
                        Value::Tuple(vec![Value::Int(start + index as i64), value])
                    })
                    .collect();
                Ok(Value::List(Rc::new(RefCell::new(values))))
            }
            "zip" => {
                let sequences = args
                    .iter()
                    .map(|value| self.sequence_items(value))
                    .collect::<PyResult<Vec<_>>>()?;
                let length = sequences.iter().map(Vec::len).min().unwrap_or(0);
                let mut rows = Vec::with_capacity(length);
                for index in 0..length {
                    rows.push(Value::Tuple(
                        sequences
                            .iter()
                            .map(|sequence| sequence[index].clone_value(py))
                            .collect(),
                    ));
                }
                Ok(Value::List(Rc::new(RefCell::new(rows))))
            }
            "isinstance" => {
                let object = args.first().ok_or_else(|| type_error("isinstance() needs arguments"))?;
                let class = args.get(1).ok_or_else(|| type_error("isinstance() needs arguments"))?;
                let py_object = object.to_py(py)?;
                let py_class = class.to_py(py)?;
                let result = py
                    .import("builtins")?
                    .getattr("isinstance")?
                    .call1((py_object.bind(py), py_class.bind(py)))?;
                Ok(Value::Bool(result.extract()?))
            }
            "type" => {
                let object = args.first().ok_or_else(|| type_error("type() needs an argument"))?;
                let py_object = object.to_py(py)?;
                Ok(Value::PyObj(
                    py.import("builtins")?
                        .getattr("type")?
                        .call1((py_object.bind(py),))?
                        .unbind(),
                ))
            }
            "chr" => {
                let code = args
                    .first()
                    .and_then(Value::as_int)
                    .ok_or_else(|| type_error("chr() expects an integer"))?;
                let character = char::from_u32(code as u32)
                    .ok_or_else(|| value_error("chr() arg not in range"))?;
                Ok(Value::Str(character.to_string()))
            }
            "ord" => {
                let text = match args.first() {
                    Some(Value::Str(text)) => text.clone(),
                    _ => return Err(type_error("ord() expects a string")),
                };
                let mut chars = text.chars();
                let first = chars.next().ok_or_else(|| type_error("ord() expected a character"))?;
                Ok(Value::Int(first as i64))
            }
            "round" => {
                let value = args.first().ok_or_else(|| type_error("round() needs an argument"))?;
                let digits = args.get(1).and_then(Value::as_int).unwrap_or(0);
                let number = match value {
                    Value::Int(value) => *value as f64,
                    Value::Float(value) => *value,
                    _ => return Err(type_error("round() expects a number")),
                };
                let factor = 10f64.powi(digits as i32);
                let rounded = (number * factor).round() / factor;
                if digits <= 0 {
                    Ok(Value::Int(rounded as i64))
                } else {
                    Ok(Value::Float(rounded))
                }
            }
            "pow" => {
                let left = args.first().ok_or_else(|| type_error("pow() needs arguments"))?.clone_value(py);
                let right = args.get(1).ok_or_else(|| type_error("pow() needs arguments"))?.clone_value(py);
                self.binary(BinOpKind::Pow, left, right)
            }
            "callable" => {
                let value = args.first().ok_or_else(|| type_error("callable() needs an argument"))?;
                let result = match value {
                    Value::Function(_) | Value::Builtin(_) | Value::Method(_) | Value::PyObj(_) => true,
                    _ => false,
                };
                Ok(Value::Bool(result))
            }
            "iter" => {
                let value = args.first().ok_or_else(|| type_error("iter() needs an argument"))?.clone_value(py);
                self.make_iterator(value)
            }
            "next" => {
                let value = args.first().ok_or_else(|| type_error("next() needs an argument"))?.clone_value(py);
                match self.iterator_next(&value)? {
                    Some(value) => Ok(value),
                    None => Err(stop_iteration(py)),
                }
            }
            "reversed" => {
                let mut items = self.sequence_items(
                    args.first().ok_or_else(|| type_error("reversed() needs an argument"))?,
                )?;
                items.reverse();
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            "any" | "all" => {
                let items = self.sequence_items(
                    args.first().ok_or_else(|| type_error("expected an iterable"))?,
                )?;
                let mut result = name == "all";
                for item in items {
                    let truthy = item.truthy(py)?;
                    if name == "any" && truthy {
                        result = true;
                        break;
                    }
                    if name == "all" && !truthy {
                        result = false;
                        break;
                    }
                }
                Ok(Value::Bool(result))
            }
            _ => {
                let builtins = py.import("builtins")?;
                if let Ok(function) = builtins.getattr(name) {
                    let py_args: Vec<Py<PyAny>> = args
                        .iter()
                        .map(|value| value.to_py(py))
                        .collect::<PyResult<_>>()?;
                    let dict = PyDict::new(py);
                    for (key, value) in kwargs {
                        dict.set_item(key.to_string(), value.to_py(py)?)?;
                    }
                    let result = function.call(PyTuple::new(py, py_args)?, Some(&dict))?;
                    Ok(Value::PyObj(result.unbind()))
                } else {
                    Err(name_error(name))
                }
            }
        }
    }

    fn binary(&self, kind: BinOpKind, left: Value, right: Value) -> PyResult<Value> {
        let py = self.py;
        if let (Some(a), Some(b)) = (left.as_int(), right.as_int()) {
            if let Some(value) = self.int_binary(kind, a, b) {
                return Ok(value);
            }
        }
        match (&left, &right) {
            (Value::Float(a), Value::Float(b)) => return self.float_binary(kind, *a, *b),
            (Value::Float(a), Value::Int(b)) => return self.float_binary(kind, *a, *b as f64),
            (Value::Int(a), Value::Float(b)) => return self.float_binary(kind, *a as f64, *b),
            (Value::Complex(a), Value::Complex(b)) => {
                return Ok(Value::Complex(self.complex_binary(kind, *a, *b)));
            }
            (Value::Complex(a), Value::Int(b)) => {
                return Ok(Value::Complex(self.complex_binary(
                    kind,
                    *a,
                    Complex64::new(*b as f64, 0.0),
                )));
            }
            (Value::Int(a), Value::Complex(b)) => {
                return Ok(Value::Complex(self.complex_binary(
                    kind,
                    Complex64::new(*a as f64, 0.0),
                    *b,
                )));
            }
            (Value::Str(a), Value::Str(b)) if kind == BinOpKind::Add => {
                return Ok(Value::Str(format!("{a}{b}")));
            }
            (Value::Str(a), Value::Int(b)) if kind == BinOpKind::Mul => {
                if *b < 0 {
                    return Ok(Value::Str(String::new()));
                }
                return Ok(Value::Str(a.repeat(*b as usize)));
            }
            (Value::Int(a), Value::Str(b)) if kind == BinOpKind::Mul => {
                if *a < 0 {
                    return Ok(Value::Str(String::new()));
                }
                return Ok(Value::Str(b.repeat(*a as usize)));
            }
            (Value::List(a), Value::List(b)) if kind == BinOpKind::Add => {
                let mut items = a.borrow().iter().map(|v| v.clone_value(py)).collect::<Vec<_>>();
                items.extend(b.borrow().iter().map(|v| v.clone_value(py)));
                return Ok(Value::List(Rc::new(RefCell::new(items))));
            }
            (Value::Tuple(a), Value::Tuple(b)) if kind == BinOpKind::Add => {
                let mut items = a.clone();
                items.extend(b.iter().map(|v| v.clone_value(py)));
                return Ok(Value::Tuple(items));
            }
            (Value::List(a), Value::Int(b)) if kind == BinOpKind::Mul => {
                let original = a.borrow().iter().map(|v| v.clone_value(py)).collect::<Vec<_>>();
                let mut items = Vec::new();
                for _ in 0..(*b).max(0) {
                    items.extend(original.iter().map(|v| v.clone_value(py)));
                }
                return Ok(Value::List(Rc::new(RefCell::new(items))));
            }
            (Value::Tuple(a), Value::Int(b)) if kind == BinOpKind::Mul => {
                let mut items = Vec::new();
                for _ in 0..(*b).max(0) {
                    items.extend(a.iter().map(|v| v.clone_value(py)));
                }
                return Ok(Value::Tuple(items));
            }
            (Value::Dict(a), Value::Dict(b)) if kind == BinOpKind::BitOr => {
                let mut map = a.borrow().clone();
                for (key, value) in b.borrow().iter() {
                    map.insert(key.clone(), value.clone_value(py));
                }
                return Ok(Value::Dict(Rc::new(RefCell::new(map))));
            }
            _ => {}
        }
        if matches!(left, Value::PyObj(_)) || matches!(right, Value::PyObj(_)) {
            return self.py_binary(kind, &left, &right);
        }
        if matches!(kind, BinOpKind::Mod) {
            return self.py_binary(kind, &left, &right);
        }
        Err(type_error(format!(
            "unsupported operand type(s) for {}: '{}' and '{}'",
            binop_text(kind),
            self.type_name(&left),
            self.type_name(&right)
        )))
    }

    fn int_binary(&self, kind: BinOpKind, a: i64, b: i64) -> Option<Value> {
        match kind {
            BinOpKind::Add => a.checked_add(b).map(Value::Int),
            BinOpKind::Sub => a.checked_sub(b).map(Value::Int),
            BinOpKind::Mul => a.checked_mul(b).map(Value::Int),
            BinOpKind::FloorDiv => {
                if b == 0 {
                    None
                } else {
                    let mut quotient = a / b;
                    if (a % b != 0) && ((a < 0) != (b < 0)) {
                        quotient -= 1;
                    }
                    Some(Value::Int(quotient))
                }
            }
            BinOpKind::Mod => {
                if b == 0 {
                    None
                } else {
                    let mut remainder = a % b;
                    if remainder != 0 && ((remainder < 0) != (b < 0)) {
                        remainder += b;
                    }
                    Some(Value::Int(remainder))
                }
            }
            BinOpKind::Pow => {
                if b >= 0 && b <= 63 {
                    let mut result: i64 = 1;
                    let mut base = a;
                    let mut exponent = b;
                    let mut overflow = false;
                    while exponent > 0 {
                        if exponent & 1 == 1 {
                            match result.checked_mul(base) {
                                Some(value) => result = value,
                                None => {
                                    overflow = true;
                                    break;
                                }
                            }
                        }
                        exponent >>= 1;
                        if exponent > 0 {
                            match base.checked_mul(base) {
                                Some(value) => base = value,
                                None => {
                                    overflow = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !overflow {
                        return Some(Value::Int(result));
                    }
                }
                None
            }
            BinOpKind::LShift => a.checked_shl(b as u32).map(Value::Int),
            BinOpKind::RShift => a.checked_shr(b as u32).map(Value::Int),
            BinOpKind::BitAnd => Some(Value::Int(a & b)),
            BinOpKind::BitOr => Some(Value::Int(a | b)),
            BinOpKind::BitXor => Some(Value::Int(a ^ b)),
            _ => None,
        }
    }

    fn float_binary(&self, kind: BinOpKind, a: f64, b: f64) -> PyResult<Value> {
        let result = match kind {
            BinOpKind::Add => a + b,
            BinOpKind::Sub => a - b,
            BinOpKind::Mul => a * b,
            BinOpKind::Div => a / b,
            BinOpKind::FloorDiv => (a / b).floor(),
            BinOpKind::Mod => a % b,
            BinOpKind::Pow => a.powf(b),
            _ => {
                return Err(type_error(format!(
                    "unsupported operand type(s) for {}: 'float' and 'float'",
                    binop_text(kind)
                )))
            }
        };
        Ok(Value::Float(result))
    }

    fn complex_binary(&self, kind: BinOpKind, a: Complex64, b: Complex64) -> Complex64 {
        match kind {
            BinOpKind::Add => a + b,
            BinOpKind::Sub => a - b,
            BinOpKind::Mul => a * b,
            BinOpKind::Div => a / b,
            BinOpKind::Pow => a.powc(b),
            _ => Complex64::new(0.0, 0.0),
        }
    }

    fn py_binary(&self, kind: BinOpKind, left: &Value, right: &Value) -> PyResult<Value> {
        let py = self.py;
        let left_py = left.to_py(py)?;
        let right_py = right.to_py(py)?;
        let method = binop_method(kind);
        match left_py.bind(py).call_method1(method, (right_py.bind(py),)) {
            Ok(value) => Ok(Value::PyObj(value.unbind())),
            Err(error) => {
                if matches!(left, Value::PyObj(_)) {
                    let reverse = format!("__r{}", &method[2..]);
                    if let Ok(value) = right_py.bind(py).call_method1(reverse, (left_py.bind(py),)) {
                        return Ok(Value::PyObj(value.unbind()));
                    }
                }
                Err(error)
            }
        }
    }

    fn unary(&self, kind: UnaryOpKind, value: Value) -> PyResult<Value> {
        let py = self.py;
        match kind {
            UnaryOpKind::Not => Ok(Value::Bool(!value.truthy(py)?)),
            UnaryOpKind::Pos => match value {
                Value::Int(_) | Value::BigInt(_) | Value::Float(_) | Value::Complex(_) => Ok(value),
                other => Err(type_error(format!(
                    "bad operand type for unary +: '{}'",
                    self.type_name(&other)
                ))),
            },
            UnaryOpKind::Neg => match value {
                Value::Int(value) => Ok(Value::Int(-value)),
                Value::BigInt(value) => Ok(Value::BigInt(-value)),
                Value::Float(value) => Ok(Value::Float(-value)),
                Value::Complex(value) => Ok(Value::Complex(-value)),
                other => Err(type_error(format!(
                    "bad operand type for unary -: '{}'",
                    self.type_name(&other)
                ))),
            },
            UnaryOpKind::Invert => match value {
                Value::Int(value) => Ok(Value::Int(!value)),
                Value::BigInt(value) => Ok(Value::BigInt(!value)),
                Value::Bool(value) => Ok(Value::Int(!i64::from(value))),
                other => Err(type_error(format!(
                    "bad operand type for unary ~: '{}'",
                    self.type_name(&other)
                ))),
            },
        }
    }

    fn compare(&self, kind: CompareOpKind, left: &Value, right: &Value) -> PyResult<bool> {
        let py = self.py;
        if let (Some(a), Some(b)) = (left.as_int(), right.as_int()) {
            return Ok(match kind {
                CompareOpKind::Lt => a < b,
                CompareOpKind::Le => a <= b,
                CompareOpKind::Eq => a == b,
                CompareOpKind::Neq => a != b,
                CompareOpKind::Gt => a > b,
                CompareOpKind::Ge => a >= b,
                CompareOpKind::In | CompareOpKind::NotIn | CompareOpKind::Is | CompareOpKind::IsNot => false,
            });
        }
        match (left, right) {
            (Value::Float(a), Value::Float(b)) => {
                return Ok(compare_numbers(kind, *a, *b));
            }
            (Value::Float(a), Value::Int(b)) => {
                return Ok(compare_numbers(kind, *a, *b as f64));
            }
            (Value::Int(a), Value::Float(b)) => {
                return Ok(compare_numbers(kind, *a as f64, *b));
            }
            (Value::Str(a), Value::Str(b)) => {
                return Ok(match kind {
                    CompareOpKind::Lt => a < b,
                    CompareOpKind::Le => a <= b,
                    CompareOpKind::Eq => a == b,
                    CompareOpKind::Neq => a != b,
                    CompareOpKind::Gt => a > b,
                    CompareOpKind::Ge => a >= b,
                    _ => false,
                });
            }
            (Value::Bool(a), Value::Bool(b)) => {
                return Ok(match kind {
                    CompareOpKind::Eq => a == b,
                    CompareOpKind::Neq => a != b,
                    _ => false,
                });
            }
            (Value::Tuple(a), Value::Tuple(b)) => {
                if matches!(kind, CompareOpKind::Eq | CompareOpKind::Neq) {
                    let equal = self.sequence_equal(a, b)?;
                    return Ok(if matches!(kind, CompareOpKind::Eq) { equal } else { !equal });
                }
            }
            (Value::List(a), Value::List(b)) => {
                if matches!(kind, CompareOpKind::Eq | CompareOpKind::Neq) {
                    let equal = {
                        let left = a.borrow();
                        let right = b.borrow();
                        self.sequence_equal(&left, &right)?
                    };
                    return Ok(if matches!(kind, CompareOpKind::Eq) { equal } else { !equal });
                }
            }
            (Value::Dict(a), Value::Dict(b)) => {
                if matches!(kind, CompareOpKind::Eq | CompareOpKind::Neq) {
                    let equal = {
                        let left = a.borrow();
                        let right = b.borrow();
                        if left.len() != right.len() {
                            false
                        } else {
                            let mut same = true;
                            for (key, value) in left.iter() {
                                match right.get(key) {
                                    Some(other) => {
                                        if !self.compare(CompareOpKind::Eq, value, other)? {
                                            same = false;
                                            break;
                                        }
                                    }
                                    None => {
                                        same = false;
                                        break;
                                    }
                                }
                            }
                            same
                        }
                    };
                    return Ok(if matches!(kind, CompareOpKind::Eq) { equal } else { !equal });
                }
            }
            _ => {}
        }
        match kind {
            CompareOpKind::In | CompareOpKind::NotIn => {
                let contained = self.contains(right, left)?;
                return Ok(if matches!(kind, CompareOpKind::In) { contained } else { !contained });
            }
            CompareOpKind::Is | CompareOpKind::IsNot => {
                let same = self.identity(left, right)?;
                return Ok(if matches!(kind, CompareOpKind::Is) { same } else { !same });
            }
            _ => {}
        }
        if matches!(left, Value::PyObj(_)) || matches!(right, Value::PyObj(_)) {
            let left_py = left.to_py(py)?;
            let right_py = right.to_py(py)?;
            let operation = match kind {
                CompareOpKind::Lt => PyCompareOp::Lt,
                CompareOpKind::Le => PyCompareOp::Le,
                CompareOpKind::Eq => PyCompareOp::Eq,
                CompareOpKind::Neq => PyCompareOp::Ne,
                CompareOpKind::Gt => PyCompareOp::Gt,
                CompareOpKind::Ge => PyCompareOp::Ge,
                _ => PyCompareOp::Eq,
            };
            return Ok(left_py.bind(py).rich_compare(right_py.bind(py), operation)?.is_truthy()?);
        }
        Ok(false)
    }

    fn sequence_equal(&self, left: &[Value], right: &[Value]) -> PyResult<bool> {
        if left.len() != right.len() {
            return Ok(false);
        }
        for (a, b) in left.iter().zip(right.iter()) {
            if !self.compare(CompareOpKind::Eq, a, b)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn contains(&self, container: &Value, item: &Value) -> PyResult<bool> {
        let py = self.py;
        match container {
            Value::List(list) => {
                for value in list.borrow().iter() {
                    if self.compare(CompareOpKind::Eq, value, item)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Tuple(items) => {
                for value in items {
                    if self.compare(CompareOpKind::Eq, value, item)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Set(items) => {
                for value in items.borrow().iter() {
                    if self.compare(CompareOpKind::Eq, value, item)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Str(text) => match item {
                Value::Str(needle) => Ok(text.contains(needle)),
                _ => Err(type_error("'in <string>' requires string as left operand")),
            },
            Value::Dict(dict) => {
                let key = DictKey::try_from(item).map_err(|_| type_error("unhashable type"))?;
                Ok(dict.borrow().contains_key(&key))
            }
            Value::PyObj(object) => {
                let item_py = item.to_py(py)?;
                Ok(object.bind(py).contains(item_py.bind(py))?)
            }
            _ => Err(type_error(format!(
                "argument of type '{}' is not iterable",
                self.type_name(container)
            ))),
        }
    }

    fn identity(&self, left: &Value, right: &Value) -> PyResult<bool> {
        let py = self.py;
        if matches!(left, Value::None) && matches!(right, Value::None) {
            return Ok(true);
        }
        if let (Value::Bool(a), Value::Bool(b)) = (left, right) {
            return Ok(a == b);
        }
        match (left, right) {
            (Value::PyObj(a), Value::PyObj(b)) => Ok(a.bind(py).is(b.bind(py))),
            (Value::List(a), Value::List(b)) => Ok(Rc::ptr_eq(a, b)),
            (Value::Dict(a), Value::Dict(b)) => Ok(Rc::ptr_eq(a, b)),
            (Value::Function(a), Value::Function(b)) => Ok(Rc::ptr_eq(a, b)),
            _ => Ok(false),
        }
    }

    fn subscript(&self, object: Value, index: Value) -> PyResult<Value> {
        let py = self.py;
        match &object {
            Value::List(list) => {
                let items = list.borrow();
                match &index {
                    Value::Int(raw) => {
                        let length = items.len() as i64;
                        let position = if *raw < 0 { length + *raw } else { *raw };
                        if position < 0 || position >= length {
                            return Err(PyIndexError::new_err("list index out of range"));
                        }
                        Ok(items[position as usize].clone_value(py))
                    }
                    Value::Slice(slice) => {
                        let (start, stop, step) = slice_bounds(slice, items.len() as i64);
                        let mut values = Vec::new();
                        let mut current = start;
                        if step > 0 {
                            while current < stop {
                                values.push(items[current as usize].clone_value(py));
                                current += step;
                            }
                        } else {
                            while current > stop {
                                values.push(items[current as usize].clone_value(py));
                                current += step;
                            }
                        }
                        Ok(Value::List(Rc::new(RefCell::new(values))))
                    }
                    _ => Err(type_error("list indices must be integers or slices")),
                }
            }
            Value::Tuple(items) => match &index {
                Value::Int(raw) => {
                    let length = items.len() as i64;
                    let position = if *raw < 0 { length + *raw } else { *raw };
                    if position < 0 || position >= length {
                        return Err(PyIndexError::new_err("tuple index out of range"));
                    }
                    Ok(items[position as usize].clone_value(py))
                }
                Value::Slice(slice) => {
                    let (start, stop, step) = slice_bounds(slice, items.len() as i64);
                    let mut values = Vec::new();
                    let mut current = start;
                    if step > 0 {
                        while current < stop {
                            values.push(items[current as usize].clone_value(py));
                            current += step;
                        }
                    } else {
                        while current > stop {
                            values.push(items[current as usize].clone_value(py));
                            current += step;
                        }
                    }
                    Ok(Value::Tuple(values))
                }
                _ => Err(type_error("tuple indices must be integers or slices")),
            },
            Value::Str(text) => match &index {
                Value::Int(raw) => {
                    let chars: Vec<char> = text.chars().collect();
                    let length = chars.len() as i64;
                    let position = if *raw < 0 { length + *raw } else { *raw };
                    if position < 0 || position >= length {
                        return Err(PyIndexError::new_err("string index out of range"));
                    }
                    Ok(Value::Str(chars[position as usize].to_string()))
                }
                Value::Slice(slice) => {
                    let chars: Vec<char> = text.chars().collect();
                    let (start, stop, step) = slice_bounds(slice, chars.len() as i64);
                    let mut result = String::new();
                    let mut current = start;
                    if step > 0 {
                        while current < stop {
                            result.push(chars[current as usize]);
                            current += step;
                        }
                    } else {
                        while current > stop {
                            result.push(chars[current as usize]);
                            current += step;
                        }
                    }
                    Ok(Value::Str(result))
                }
                _ => Err(type_error("string indices must be integers")),
            },
            Value::Bytes(bytes) => match &index {
                Value::Int(raw) => {
                    let length = bytes.len() as i64;
                    let position = if *raw < 0 { length + *raw } else { *raw };
                    if position < 0 || position >= length {
                        return Err(PyIndexError::new_err("index out of range"));
                    }
                    Ok(Value::Int(bytes[position as usize] as i64))
                }
                _ => Err(type_error("bytes indices must be integers")),
            },
            Value::Dict(dict) => {
                let key = DictKey::try_from(&index).map_err(|_| type_error("unhashable type"))?;
                dict.borrow()
                    .get(&key)
                    .map(|value| value.clone_value(py))
                    .ok_or_else(|| PyKeyError::new_err("key not found"))
            }
            Value::Range(range) => {
                let position = index
                    .as_int()
                    .ok_or_else(|| type_error("range indices must be integers"))?;
                let length = range_length(range);
                let position = if position < 0 { length + position } else { position };
                if position < 0 || position >= length {
                    return Err(PyIndexError::new_err("range object index out of range"));
                }
                Ok(Value::Int(range.start + position * range.step))
            }
            Value::PyObj(object) => {
                let index_py = index.to_py(py)?;
                let value = object.bind(py).get_item(index_py.bind(py))?;
                Ok(Value::PyObj(value.unbind()))
            }
            _ => Err(type_error(format!(
                "'{}' object is not subscriptable",
                self.type_name(&object)
            ))),
        }
    }

    fn store_subscript(&self, object: Value, index: Value, value: Value) -> PyResult<()> {
        let py = self.py;
        match &object {
            Value::List(list) => {
                let mut items = list.borrow_mut();
                match index {
                    Value::Int(raw) => {
                        let length = items.len() as i64;
                        let position = if raw < 0 { length + raw } else { raw };
                        if position < 0 || position >= length {
                            return Err(PyIndexError::new_err("list assignment index out of range"));
                        }
                        items[position as usize] = value;
                        Ok(())
                    }
                    Value::Slice(slice) => {
                        let replacement = self.sequence_items(&value)?;
                        let (start, stop, step) = slice_bounds(&slice, items.len() as i64);
                        if step != 1 {
                            return Err(value_error("extended slice assignment is not supported"));
                        }
                        let start = start as usize;
                        let stop = stop as usize;
                        items.splice(start..stop, replacement);
                        Ok(())
                    }
                    _ => Err(type_error("list indices must be integers or slices")),
                }
            }
            Value::Dict(dict) => {
                let key = DictKey::try_from(&index).map_err(|_| type_error("unhashable type"))?;
                dict.borrow_mut().insert(key, value);
                Ok(())
            }
            Value::PyObj(object) => {
                let index_py = index.to_py(py)?;
                let value_py = value.to_py(py)?;
                object.bind(py).set_item(index_py.bind(py), value_py.bind(py))?;
                Ok(())
            }
            _ => Err(type_error(format!(
                "'{}' object does not support item assignment",
                self.type_name(&object)
            ))),
        }
    }

    fn delete_subscript(&self, object: Value, index: Value) -> PyResult<()> {
        let py = self.py;
        match &object {
            Value::List(list) => {
                let position = index
                    .as_int()
                    .ok_or_else(|| type_error("list indices must be integers"))?;
                let mut items = list.borrow_mut();
                let length = items.len() as i64;
                let position = if position < 0 { length + position } else { position };
                if position < 0 || position >= length {
                    return Err(PyIndexError::new_err("list assignment index out of range"));
                }
                items.remove(position as usize);
                Ok(())
            }
            Value::Dict(dict) => {
                let key = DictKey::try_from(&index).map_err(|_| type_error("unhashable type"))?;
                dict.borrow_mut().remove(&key);
                Ok(())
            }
            Value::PyObj(object) => {
                let index_py = index.to_py(py)?;
                object.bind(py).del_item(index_py.bind(py))?;
                Ok(())
            }
            _ => Err(type_error("object does not support item deletion")),
        }
    }

    fn sequence_items(&self, value: &Value) -> PyResult<Vec<Value>> {
        let py = self.py;
        match value {
            Value::List(list) => Ok(list.borrow().iter().map(|v| v.clone_value(py)).collect()),
            Value::Tuple(items) => Ok(items.iter().map(|v| v.clone_value(py)).collect()),
            Value::Set(items) => Ok(items.borrow().iter().map(|v| v.clone_value(py)).collect()),
            Value::Str(text) => Ok(text.chars().map(|c| Value::Str(c.to_string())).collect()),
            Value::Bytes(bytes) => Ok(bytes.iter().map(|b| Value::Int(*b as i64)).collect()),
            Value::Dict(dict) => dict
                .borrow()
                .keys()
                .map(|key| key_to_value(key, py))
                .collect(),
            Value::Range(range) => {
                let mut values = Vec::new();
                let mut current = range.start;
                if range.step > 0 {
                    while current < range.stop {
                        values.push(Value::Int(current));
                        current += range.step;
                    }
                } else {
                    while current > range.stop {
                        values.push(Value::Int(current));
                        current += range.step;
                    }
                }
                Ok(values)
            }
            Value::Iterator(_) => {
                let iterator = value.clone_value(py);
                let mut values = Vec::new();
                while let Some(item) = self.iterator_next(&iterator)? {
                    values.push(item);
                }
                Ok(values)
            }
            Value::PyObj(object) => {
                let bound = object.bind(py);
                let mut values = Vec::new();
                for item in bound.try_iter()? {
                    values.push(Value::from_py(&item?)?);
                }
                Ok(values)
            }
            _ => Err(type_error(format!(
                "'{}' object is not iterable",
                self.type_name(value)
            ))),
        }
    }

    fn mapping_items(&self, value: &Value) -> PyResult<Vec<(Value, Value)>> {
        let py = self.py;
        match value {
            Value::Dict(dict) => {
                let mut items = Vec::new();
                for (key, value) in dict.borrow().iter() {
                    items.push((key_to_value(key, py)?, value.clone_value(py)));
                }
                Ok(items)
            }
            Value::PyObj(object) => {
                let bound = object.bind(py);
                let mut items = Vec::new();
                if let Ok(keys) = bound.call_method0("keys") {
                    for key in keys.try_iter()? {
                        let key = key?;
                        let item = bound.get_item(&key)?;
                        items.push((Value::from_py(&key)?, Value::from_py(&item)?));
                    }
                    Ok(items)
                } else {
                    for pair in bound.try_iter()? {
                        let pair = pair?;
                        let pair = pair.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
                        items.push((Value::from_py(&pair.0)?, Value::from_py(&pair.1)?));
                    }
                    Ok(items)
                }
            }
            _ => {
                let pairs = self.sequence_items(value)?;
                let mut items = Vec::new();
                for pair in pairs {
                    let values = self.sequence_items(&pair)?;
                    if values.len() != 2 {
                        return Err(value_error("dictionary update sequence element has length other than 2"));
                    }
                    items.push((values[0].clone_value(py), values[1].clone_value(py)));
                }
                Ok(items)
            }
        }
    }

    fn length(&self, value: &Value) -> PyResult<usize> {
        let py = self.py;
        match value {
            Value::List(list) => Ok(list.borrow().len()),
            Value::Tuple(items) => Ok(items.len()),
            Value::Set(items) => Ok(items.borrow().len()),
            Value::Str(text) => Ok(text.chars().count()),
            Value::Bytes(bytes) => Ok(bytes.len()),
            Value::Dict(dict) => Ok(dict.borrow().len()),
            Value::Range(range) => Ok(range_length(range) as usize),
            Value::PyObj(object) => Ok(object.bind(py).len()?),
            _ => Err(type_error(format!(
                "object of type '{}' has no len()",
                self.type_name(value)
            ))),
        }
    }

    fn py_str(&self, value: &Value) -> PyResult<String> {
        let py = self.py;
        match value {
            Value::Str(text) => Ok(text.clone()),
            Value::Int(value) => Ok(value.to_string()),
            Value::BigInt(value) => Ok(value.to_string()),
            Value::Float(value) => Ok(format_float(*value)),
            Value::Bool(value) => Ok(if *value { "True" } else { "False" }.to_string()),
            Value::None => Ok("None".to_string()),
            Value::Complex(value) => {
                if value.im == 0.0 {
                    Ok(format_float(value.re))
                } else if value.re == 0.0 {
                    Ok(format!("{}j", format_float(value.im)))
                } else {
                    Ok(format!("{}{:+}j", format_float(value.re), value.im))
                }
            }
            _ => {
                let object = value.to_py(py)?;
                Ok(object.bind(py).str()?.to_string())
            }
        }
    }

    fn py_repr(&self, value: &Value) -> PyResult<String> {
        let py = self.py;
        match value {
            Value::Str(text) => Ok(format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))),
            Value::None => Ok("None".to_string()),
            Value::Bool(value) => Ok(if *value { "True" } else { "False" }.to_string()),
            Value::Int(value) => Ok(value.to_string()),
            Value::BigInt(value) => Ok(value.to_string()),
            Value::Float(value) => Ok(format_float(*value)),
            Value::List(list) => {
                let items = list
                    .borrow()
                    .iter()
                    .map(|value| self.py_repr(value))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(format!("[{}]", items.join(", ")))
            }
            Value::Tuple(items) => {
                let values = items
                    .iter()
                    .map(|value| self.py_repr(value))
                    .collect::<PyResult<Vec<_>>>()?;
                if values.len() == 1 {
                    Ok(format!("({},)", values[0]))
                } else {
                    Ok(format!("({})", values.join(", ")))
                }
            }
            Value::Dict(dict) => {
                let mut parts = Vec::new();
                for (key, value) in dict.borrow().iter() {
                    parts.push(format!(
                        "{}: {}",
                        key_to_value(key, py)
                            .and_then(|value| self.py_repr(&value))?,
                        self.py_repr(value)?
                    ));
                }
                Ok(format!("{{{}}}", parts.join(", ")))
            }
            _ => {
                let object = value.to_py(py)?;
                Ok(object.bind(py).repr()?.to_string())
            }
        }
    }

    fn py_ascii(&self, value: &Value) -> PyResult<String> {
        let py = self.py;
        let object = value.to_py(py)?;
        Ok(object.bind(py).repr()?.to_string())
    }

    fn format_with_spec(&self, value: &Value, spec: &str) -> PyResult<String> {
        let py = self.py;
        let builtins = py.import("builtins")?;
        let result = builtins
            .getattr("format")?
            .call1((value.to_py(py)?.bind(py), spec))?;
        Ok(result.extract()?)
    }

    fn as_exception(&self, value: Value) -> PyErr {
        match value {
            Value::PyObj(object) => {
                let py = self.py;
                let bound = object.bind(py);
                if bound.is_instance_of::<pyo3::exceptions::PyBaseException>() {
                    PyErr::from_value(bound.clone())
                } else {
                    PyRuntimeError::new_err(self.py_str(&Value::PyObj(object.clone_ref(py))).unwrap_or_default())
                }
            }
            other => PyRuntimeError::new_err(self.py_str(&other).unwrap_or_default()),
        }
    }

    fn type_name(&self, value: &Value) -> &'static str {
        match value {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) | Value::BigInt(_) => "int",
            Value::Float(_) => "float",
            Value::Complex(_) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
            Value::Set(_) => "set",
            Value::Range(_) => "range",
            Value::Iterator(_) => "iterator",
            Value::Slice(_) => "slice",
            Value::Method(_) => "method",
            Value::Function(_) => "function",
            Value::Builtin(_) => "builtin_function_or_method",
            Value::PyObj(_) => "object",
        }
    }

    fn pop_optional_int(&self, frame: &mut Frame) -> PyResult<Option<i64>> {
        let value = self.pop(frame)?;
        match value {
            Value::None => Ok(None),
            other => other
                .as_int()
                .map(Some)
                .ok_or_else(|| type_error("slice indices must be integers or None")),
        }
    }
}

enum FastStep {
    Store(usize),
    Move {
        dst: usize,
        src: Operand,
    },
    Bin {
        dst: usize,
        lhs: Operand,
        rhs: Operand,
        kind: BinOpKind,
    },
    Unary {
        dst: usize,
        src: Operand,
        kind: UnaryOpKind,
    },
    Compare {
        dst: usize,
        lhs: Operand,
        rhs: Operand,
        kind: CompareOpKind,
    },
}

#[derive(Clone, Copy)]
enum FastRegOperand {
    Register(usize),
    Constant(i128),
}

enum FastRegStep {
    Store(usize),
    Move {
        dst: usize,
        src: FastRegOperand,
    },
    Bin {
        dst: usize,
        lhs: FastRegOperand,
        rhs: FastRegOperand,
        kind: BinOpKind,
    },
    Unary {
        dst: usize,
        src: FastRegOperand,
        kind: UnaryOpKind,
    },
    Compare {
        dst: usize,
        lhs: FastRegOperand,
        rhs: FastRegOperand,
        kind: CompareOpKind,
    },
}

fn read_register(registers: &[Option<i128>], operand: FastRegOperand) -> Option<i128> {
    match operand {
        FastRegOperand::Register(index) => registers.get(index).copied().flatten(),
        FastRegOperand::Constant(value) => Some(value),
    }
}

fn fast_wide_bin(kind: BinOpKind, left: Option<i128>, right: Option<i128>) -> Option<i128> {
    let a = left?;
    let b = right?;
    match kind {
        BinOpKind::Add => Some(a + b),
        BinOpKind::Sub => Some(a - b),
        BinOpKind::Mul => Some(a * b),
        BinOpKind::FloorDiv => {
            if b == 0 {
                None
            } else {
                let mut quotient = a / b;
                if (a % b != 0) && ((a < 0) != (b < 0)) {
                    quotient -= 1;
                }
                Some(quotient)
            }
        }
        BinOpKind::Mod => {
            if b == 0 {
                None
            } else {
                let mut remainder = a % b;
                if remainder != 0 && ((remainder < 0) != (b < 0)) {
                    remainder += b;
                }
                Some(remainder)
            }
        }
        BinOpKind::BitAnd => Some(a & b),
        BinOpKind::BitOr => Some(a | b),
        BinOpKind::BitXor => Some(a ^ b),
        BinOpKind::LShift => {
            if b >= 0 && b < 96 {
                Some(a << b)
            } else {
                None
            }
        }
        BinOpKind::RShift => {
            if b >= 0 && b < 128 {
                Some(a >> b)
            } else {
                None
            }
        }
        BinOpKind::Pow => {
            if b >= 0 && b <= 40 {
                let mut result: i128 = 1;
                for _ in 0..b {
                    result = result.checked_mul(a)?;
                }
                Some(result)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fast_wide_unary(kind: UnaryOpKind, value: i128) -> Option<i128> {
    match kind {
        UnaryOpKind::Pos => Some(value),
        UnaryOpKind::Neg => Some(-value),
        UnaryOpKind::Invert => Some(!value),
        UnaryOpKind::Not => Some(i128::from(value == 0)),
    }
}

fn fast_wide_compare(kind: CompareOpKind, a: i128, b: i128) -> bool {
    match kind {
        CompareOpKind::Lt => a < b,
        CompareOpKind::Le => a <= b,
        CompareOpKind::Eq => a == b,
        CompareOpKind::Neq => a != b,
        CompareOpKind::Gt => a > b,
        CompareOpKind::Ge => a >= b,
        _ => false,
    }
}

fn fast_register_operand(
    slots: &mut Vec<usize>,
    constants: &[Value],
    operand: Operand,
) -> Option<FastRegOperand> {
    match operand {
        Operand::Local(slot) => match slots.iter().position(|item| *item == slot) {
            Some(index) => Some(FastRegOperand::Register(index)),
            None => {
                slots.push(slot);
                Some(FastRegOperand::Register(slots.len() - 1))
            }
        },
        Operand::Const(index) => constants
            .get(index)
            .and_then(Value::as_int)
            .map(|value| FastRegOperand::Constant(i128::from(value))),
    }
}

fn owned_instructions(code: &CodeObject) -> Vec<crate::ops::Instruction> {
    code.instructions.iter().map(|rc| (**rc).clone()).collect()
}

fn builtin_value(name: &str) -> Option<Value> {
    let names = [
        "print", "input", "len", "range", "int", "float", "str", "repr", "bool", "abs", "sum",
        "min", "max", "sorted", "list", "tuple", "set", "dict", "enumerate", "zip", "isinstance",
        "type", "chr", "ord", "round", "pow", "callable", "iter", "next", "reversed", "any", "all",
        "__quantar_apply__",
    ];
    if names.contains(&name) {
        Some(Value::Builtin(name.to_string()))
    } else {
        None
    }
}

fn compare_numbers(kind: CompareOpKind, a: f64, b: f64) -> bool {
    match kind {
        CompareOpKind::Lt => a < b,
        CompareOpKind::Le => a <= b,
        CompareOpKind::Eq => a == b,
        CompareOpKind::Neq => a != b,
        CompareOpKind::Gt => a > b,
        CompareOpKind::Ge => a >= b,
        _ => false,
    }
}

fn binop_text(kind: BinOpKind) -> &'static str {
    match kind {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mul => "*",
        BinOpKind::Div => "/",
        BinOpKind::FloorDiv => "//",
        BinOpKind::Mod => "%",
        BinOpKind::Pow => "**",
        BinOpKind::LShift => "<<",
        BinOpKind::RShift => ">>",
        BinOpKind::BitAnd => "&",
        BinOpKind::BitOr => "|",
        BinOpKind::BitXor => "^",
        BinOpKind::MatMul => "@",
    }
}

fn binop_method(kind: BinOpKind) -> &'static str {
    match kind {
        BinOpKind::Add => "__add__",
        BinOpKind::Sub => "__sub__",
        BinOpKind::Mul => "__mul__",
        BinOpKind::Div => "__truediv__",
        BinOpKind::FloorDiv => "__floordiv__",
        BinOpKind::Mod => "__mod__",
        BinOpKind::Pow => "__pow__",
        BinOpKind::LShift => "__lshift__",
        BinOpKind::RShift => "__rshift__",
        BinOpKind::BitAnd => "__and__",
        BinOpKind::BitOr => "__or__",
        BinOpKind::BitXor => "__xor__",
        BinOpKind::MatMul => "__matmul__",
    }
}

fn key_to_value(key: &DictKey, py: Python<'_>) -> PyResult<Value> {
    match key {
        DictKey::None => Ok(Value::None),
        DictKey::Bool(value) => Ok(Value::Bool(*value)),
        DictKey::Int(value) => {
            if let Some(value) = value.to_i64() {
                Ok(Value::Int(value))
            } else {
                Ok(Value::BigInt(value.clone()))
            }
        }
        DictKey::Str(text) => Ok(Value::Str(text.clone())),
        DictKey::Bytes(bytes) => Ok(Value::Bytes(bytes.clone())),
        DictKey::Tuple(items) => Ok(Value::Tuple(
            items
                .iter()
                .map(|item| key_to_value(item, py))
                .collect::<PyResult<_>>()?,
        )),
    }
}

fn slice_bounds(slice: &SliceValue, length: i64) -> (i64, i64, i64) {
    let step = slice.step.unwrap_or(1);
    if step == 0 {
        return (0, 0, 1);
    }
    let start = match slice.start {
        Some(value) if value < 0 => (length + value).max(if step > 0 { 0 } else { -1 }),
        Some(value) => value.min(if step > 0 { length } else { length - 1 }),
        None => {
            if step > 0 {
                0
            } else {
                length - 1
            }
        }
    };
    let stop = match slice.stop {
        Some(value) if value < 0 => (length + value).max(if step > 0 { 0 } else { -1 }),
        Some(value) => value.min(if step > 0 { length } else { length - 1 }),
        None => {
            if step > 0 {
                length
            } else {
                -1
            }
        }
    };
    (start, stop, step)
}

fn range_length(range: &RangeValue) -> i64 {
    if range.step > 0 {
        if range.stop <= range.start {
            0
        } else {
            (range.stop - range.start + range.step - 1) / range.step
        }
    } else if range.stop >= range.start {
        0
    } else {
        (range.start - range.stop - range.step - 1) / (-range.step)
    }
}

fn format_float(value: f64) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value.is_infinite() {
        if value > 0.0 { "inf".to_string() } else { "-inf".to_string() }
    } else if value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}
