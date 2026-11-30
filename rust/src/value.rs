use num_bigint::BigInt;
use num_complex::Complex64;
use pyo3::{
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

use crate::ops::{Instruction, Name};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DictKey {
    None,
    Bool(bool),
    Int(BigInt),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<DictKey>),
}

impl DictKey {
    pub fn to_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            DictKey::None => Ok(py.None()),
            DictKey::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
            DictKey::Int(i) => {
                let builtins = py.import("builtins")?;
                let py_int = builtins.getattr("int")?.call1((i.to_string(),))?;
                Ok(py_int.unbind())
            }
            DictKey::Str(s) => Ok(PyString::new(py, s).into_any().unbind()),
            DictKey::Bytes(b) => Ok(PyBytes::new(py, b).into_any().unbind()),
            DictKey::Tuple(items) => {
                let py_items: Vec<Py<PyAny>> = items
                    .iter()
                    .map(|item| item.to_py(py))
                    .collect::<PyResult<_>>()?;
                Ok(PyTuple::new(py, py_items)?.into_any().unbind())
            }
        }
    }
}

impl TryFrom<&Value> for DictKey {
    type Error = String;

    fn try_from(val: &Value) -> Result<Self, Self::Error> {
        match val {
            Value::None => Ok(DictKey::None),
            Value::Bool(b) => Ok(DictKey::Bool(*b)),
            Value::Int(i) => Ok(DictKey::Int(BigInt::from(*i))),
            Value::BigInt(i) => Ok(DictKey::Int(i.clone())),
            Value::Str(s) => Ok(DictKey::Str(s.clone())),
            Value::Bytes(b) => Ok(DictKey::Bytes(b.clone())),
            Value::Tuple(items) => {
                let keys = items
                    .iter()
                    .map(DictKey::try_from)
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(DictKey::Tuple(keys))
            }
            _ => Err("TypeError: unhashable type".to_string()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CodeObject {
    pub name: Name,
    pub params: Vec<Name>,
    pub local_names: Vec<Name>,
    pub globals: Vec<Name>,
    pub instructions: Vec<std::rc::Rc<Instruction>>,
    pub line: Option<usize>,
    pub is_module: bool,
}

#[derive(Debug)]
pub struct FunctionValue {
    pub code: Rc<CodeObject>,
    pub defaults: Vec<Value>,
    pub captured: HashMap<Name, Value>,
    pub module_globals: Rc<RefCell<HashMap<Name, Value>>>,
}

#[derive(Debug, Clone)]
pub struct RangeValue {
    pub start: i64,
    pub stop: i64,
    pub step: i64,
}

#[derive(Debug)]
pub enum IterValue {
    Range { current: i64, stop: i64, step: i64 },
    Items { values: Vec<Value>, index: usize },
}

#[derive(Debug, Clone)]
pub struct SliceValue {
    pub start: Option<i64>,
    pub stop: Option<i64>,
    pub step: Option<i64>,
}

#[derive(Debug)]
pub struct MethodValue {
    pub receiver: Value,
    pub name: String,
}

#[derive(Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    BigInt(BigInt),
    Str(String),
    Complex(Complex64),
    Float(f64),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<HashMap<DictKey, Value>>>),
    Set(Rc<RefCell<Vec<Value>>>),
    Range(RangeValue),
    Iterator(Rc<RefCell<IterValue>>),
    Slice(SliceValue),
    Method(Rc<MethodValue>),
    Function(Rc<FunctionValue>),
    Builtin(String),
    PyObj(Py<PyAny>),
}

impl Clone for Value {
    fn clone(&self) -> Self {
        Python::attach(|py| self.clone_value(py))
    }
}

impl Value {
    pub fn clone_value(&self, py: Python<'_>) -> Value {
        match self {
            Value::None => Value::None,
            Value::Bool(b) => Value::Bool(*b),
            Value::Int(i) => Value::Int(*i),
            Value::BigInt(i) => Value::BigInt(i.clone()),
            Value::Float(f) => Value::Float(*f),
            Value::Complex(c) => Value::Complex(*c),
            Value::Bytes(bytes) => Value::Bytes(bytes.clone()),
            Value::Str(s) => Value::Str(s.clone()),
            Value::Dict(d) => Value::Dict(Rc::clone(d)),
            Value::Function(func) => Value::Function(Rc::clone(func)),
            Value::List(list) => Value::List(Rc::clone(list)),
            Value::Set(set) => Value::Set(Rc::clone(set)),
            Value::Tuple(tuple) => {
                Value::Tuple(tuple.iter().map(|val| val.clone_value(py)).collect())
            }
            Value::Range(range) => Value::Range(range.clone()),
            Value::Iterator(iterator) => Value::Iterator(Rc::clone(iterator)),
            Value::Slice(slice) => Value::Slice(slice.clone()),
            Value::Method(method) => Value::Method(Rc::clone(method)),
            Value::Builtin(name) => Value::Builtin(name.clone()),
            Value::PyObj(obj) => Value::PyObj(obj.clone_ref(py)),
        }
    }

    pub fn to_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Value::None => Ok(py.None()),
            Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
            Value::Int(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
            Value::BigInt(i) => {
                let builtins = py.import("builtins")?;
                let py_int = builtins.getattr("int")?.call1((i.to_string(),))?;
                Ok(py_int.unbind())
            }
            Value::Float(f) => Ok(PyFloat::new(py, *f).into_any().unbind()),
            Value::Complex(c) => {
                let builtins = py.import("builtins")?;
                let py_complex = builtins.getattr("complex")?.call1((c.re, c.im))?;
                Ok(py_complex.unbind())
            }
            Value::Str(s) => Ok(PyString::new(py, s).into_any().unbind()),
            Value::Bytes(b) => Ok(PyBytes::new(py, b).into_any().unbind()),
            Value::Tuple(items) => {
                let py_items: Vec<Py<PyAny>> = items
                    .iter()
                    .map(|item| item.to_py(py))
                    .collect::<PyResult<_>>()?;
                Ok(PyTuple::new(py, py_items)?.into_any().unbind())
            }
            Value::List(list) => {
                let py_items: Vec<Py<PyAny>> = list
                    .borrow()
                    .iter()
                    .map(|item| item.to_py(py))
                    .collect::<PyResult<_>>()?;
                Ok(PyList::new(py, py_items)?.into_any().unbind())
            }
            Value::Dict(dict) => {
                let py_dict = PyDict::new(py);
                for (k, v) in dict.borrow().iter() {
                    py_dict.set_item(k.to_py(py)?, v.to_py(py)?)?;
                }
                Ok(py_dict.into_any().unbind())
            }
            Value::Set(set) => {
                let py_items: Vec<Py<PyAny>> = set
                    .borrow()
                    .iter()
                    .map(|item| item.to_py(py))
                    .collect::<PyResult<_>>()?;
                let builtins = py.import("builtins")?;
                Ok(builtins
                    .getattr("set")?
                    .call1((PyList::new(py, py_items)?,))?
                    .unbind())
            }
            Value::Range(range) => {
                let builtins = py.import("builtins")?;
                let value = builtins
                    .getattr("range")?
                    .call1((range.start, range.stop, range.step))?;
                Ok(value.unbind())
            }
            Value::Iterator(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "cannot pass a Quantar iterator to Python",
            )),
            Value::Slice(slice) => {
                let builtins = py.import("builtins")?;
                let value = builtins.getattr("slice")?.call1((
                    slice.start,
                    slice.stop,
                    slice.step,
                ))?;
                Ok(value.unbind())
            }
            Value::Method(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "cannot pass a Quantar method to Python",
            )),
            Value::Function(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "cannot pass a Quantar function to Python",
            )),
            Value::Builtin(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "cannot pass a Quantar builtin to Python",
            )),
            Value::PyObj(obj) => Ok(obj.clone_ref(py)),
        }
    }

    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            Ok(Value::None)
        } else if obj.is_instance_of::<PyBool>() {
            Ok(Value::Bool(obj.extract::<bool>()?))
        } else if obj.is_instance_of::<PyInt>() {
            if let Ok(value) = obj.extract::<i64>() {
                return Ok(Value::Int(value));
            }
            let s: String = obj.str()?.extract()?;
            let big = s.parse::<BigInt>().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("invalid int: {e}"))
            })?;
            Ok(Value::BigInt(big))
        } else if obj.is_instance_of::<PyFloat>() {
            Ok(Value::Float(obj.extract::<f64>()?))
        } else if obj.is_instance_of::<PyString>() {
            Ok(Value::Str(obj.extract::<String>()?))
        } else if obj.is_instance_of::<PyBytes>() {
            Ok(Value::Bytes(obj.extract::<Vec<u8>>()?))
        } else {
            Ok(Value::PyObj(obj.clone().unbind()))
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    pub fn as_bigint(&self) -> Option<BigInt> {
        match self {
            Value::Int(i) => Some(BigInt::from(*i)),
            Value::BigInt(i) => Some(i.clone()),
            Value::Bool(b) => Some(BigInt::from(i64::from(*b))),
            _ => None,
        }
    }

    pub fn truthy(&self, py: Python<'_>) -> PyResult<bool> {
        match self {
            Value::None => Ok(false),
            Value::Bool(b) => Ok(*b),
            Value::Int(i) => Ok(*i != 0),
            Value::BigInt(i) => Ok(i != &BigInt::from(0)),
            Value::Float(f) => Ok(*f != 0.0),
            Value::Complex(c) => Ok(c.re != 0.0 || c.im != 0.0),
            Value::Str(s) => Ok(!s.is_empty()),
            Value::Bytes(b) => Ok(!b.is_empty()),
            Value::Tuple(t) => Ok(!t.is_empty()),
            Value::List(l) => Ok(!l.borrow().is_empty()),
            Value::Dict(d) => Ok(!d.borrow().is_empty()),
            Value::Set(s) => Ok(!s.borrow().is_empty()),
            Value::Range(r) => Ok(if r.step > 0 {
                r.start < r.stop
            } else {
                r.start > r.stop
            }),
            Value::Iterator(_) => Ok(true),
            Value::Slice(_) => Ok(true),
            Value::Method(_) => Ok(true),
            Value::Function(_) | Value::Builtin(_) => Ok(true),
            Value::PyObj(obj) => obj.bind(py).is_truthy(),
        }
    }
}
