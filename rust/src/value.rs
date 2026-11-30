#![allow(dead_code)]

use num_bigint::BigInt;
use num_complex::Complex64;
use pyo3::{
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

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
            Value::Int(i) => Ok(DictKey::Int(i.clone())),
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

#[derive(Debug)]
pub struct BytecodeFunction {
    pub name: String,
    pub params: Vec<String>, // TODO: implement OP
}

#[derive(Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(BigInt),
    Str(String),
    Complex(Complex64),
    Float(f64),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<HashMap<DictKey, Value>>>),
    Function(Rc<BytecodeFunction>),
    PyObj(Py<PyAny>),
}

impl Value {
    fn clone_self(&self, py: Python<'_>) -> Value {
        match self {
            Value::None => Value::None,
            Value::Bool(b) => Value::Bool(*b),
            Value::Float(f) => Value::Float(*f),
            Value::Complex(c) => Value::Complex(*c),
            Value::Bytes(bytes) => Value::Bytes(bytes.clone()),
            Value::Int(i) => Value::Int(i.clone()),
            Value::Str(s) => Value::Str(s.clone()),
            Value::Dict(d) => Value::Dict(Rc::clone(d)),
            Value::Function(func) => Value::Function(Rc::clone(func)),
            Value::List(list) => Value::List(Rc::clone(list)),
            Value::PyObj(obj) => Value::PyObj(obj.clone_ref(py)),
            Value::Tuple(tuple) => {
                Value::Tuple(tuple.iter().map(|val| val.clone_self(py)).collect())
            }
        }
    }

    pub fn to_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Value::None => Ok(py.None()),
            Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
            Value::Int(i) => {
                // Convert via decimal string so arbitrary-precision BigInt never overflows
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
            Value::PyObj(obj) => Ok(obj.clone_ref(py)),
            Value::Function(_) => Err(pyo3::exceptions::PyTypeError::new_err(
                "cannot pass Quantar bytecode function directly to Python yet",
            )),
        }
    }

    /// Wrap or convert a Python object (`Bound<'_, PyAny>`) back into a Quantar `Value`.
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            Ok(Value::None)
        } else if obj.is_instance_of::<PyBool>() {
            Ok(Value::Bool(obj.extract::<bool>()?))
        } else if obj.is_instance_of::<PyInt>() {
            // Extract via string so large Python ints fit cleanly in BigInt
            let s: String = obj.str()?.extract()?;
            let big = s.parse::<BigInt>().map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("invalid int: {e}"))
            })?;
            Ok(Value::Int(big))
        } else if obj.is_instance_of::<PyFloat>() {
            Ok(Value::Float(obj.extract::<f64>()?))
        } else if obj.is_instance_of::<PyString>() {
            Ok(Value::Str(obj.extract::<String>()?))
        } else if obj.is_instance_of::<PyBytes>() {
            Ok(Value::Bytes(obj.extract::<Vec<u8>>()?))
        } else {
            // Keep lists, dicts, and custom Quantar/quantum objects as PyObj
            // so mutating them in Python mutates the exact same object!
            Ok(Value::PyObj(obj.clone().unbind()))
        }
    }
}
