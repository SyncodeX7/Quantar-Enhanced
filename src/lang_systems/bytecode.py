from __future__ import annotations

import ast
import base64
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from lang_systems import ast_builder


class CompileError(Exception):
    pass


class _NotReg(Exception):
    pass


_CONST_KINDS = (int, float, bool, str, type(None))


_BINOPS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.MatMult: "@",
}

_UNARY_OPS = {
    ast.UAdd: "+",
    ast.USub: "-",
    ast.Invert: "~",
    ast.Not: "not",
}

_COMPARE_OPS = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.In: "in",
    ast.NotIn: "not in",
    ast.Is: "is",
    ast.IsNot: "is not",
}


def _constant(value):
    if value is None:
        return {"kind": "none"}
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        text = str(value)
        if -(2**63) <= value < 2**63:
            return {"kind": "int", "value": value}
        return {"kind": "int", "value": text}
    if isinstance(value, float):
        if math.isnan(value):
            text = "nan"
        elif math.isinf(value):
            text = "inf" if value > 0 else "-inf"
        else:
            text = repr(value)
        return {"kind": "float", "value": text}
    if isinstance(value, complex):
        return {"kind": "complex", "real": repr(value.real), "imag": repr(value.imag)}
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, bytes):
        return {"kind": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple):
        return {"kind": "tuple", "values": [_constant(item) for item in value]}
    raise CompileError(f"unsupported constant: {type(value).__name__}")


def _target_names(node, names):
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            _target_names(item, names)
    elif isinstance(node, ast.Starred):
        _target_names(node.value, names)


class _LocalCollector(ast.NodeVisitor):
    def __init__(self):
        self.names = []
        self.globals = set()
        self.nonlocals = set()

    def add(self, name):
        if name not in self.names and name not in self.globals:
            self.names.append(name)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.add(node.id)

    def visit_Global(self, node):
        self.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.nonlocals.update(node.names)

    def visit_FunctionDef(self, node):
        self.add(node.name)

    def visit_AsyncFunctionDef(self, node):
        self.add(node.name)

    def visit_ClassDef(self, node):
        self.add(node.name)

    def visit_Lambda(self, node):
        pass

    def visit_ListComp(self, node):
        pass

    def visit_SetComp(self, node):
        pass

    def visit_DictComp(self, node):
        pass

    def visit_GeneratorExp(self, node):
        pass

    def visit_Assign(self, node):
        for target in node.targets:
            self.visit(target)
        self.visit(node.value)

    def visit_AnnAssign(self, node):
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_AugAssign(self, node):
        self.visit(node.target)
        self.visit(node.value)

    def visit_For(self, node):
        self.visit(node.target)
        self.visit(node.iter)
        for statement in node.body + node.orelse:
            self.visit(statement)

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
        for statement in node.body:
            self.visit(statement)

    def visit_Import(self, node):
        for alias in node.names:
            self.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name != "*":
                self.add(alias.asname or alias.name)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.add(node.name)
        self.generic_visit(node)


@dataclass
class _Scope:
    module: bool = False
    name: str = "<module>"
    params: list[str] = field(default_factory=list)
    local_names: list[str] = field(default_factory=list)
    globals: set[str] = field(default_factory=set)
    temps: int = 0
    parent: "_Compiler | None" = None

    def slot(self, name):
        try:
            return self.local_names.index(name)
        except ValueError:
            return None


class _Compiler:
    def __init__(self, name="<module>", params=None, parent=None, module=False):
        self.instructions = []
        self.constants = parent.constants if parent is not None else []
        self.parent = parent
        self.scope = _Scope(
            module=module,
            name=name,
            params=params or [],
            parent=parent,
        )

    def emit(self, op, arg=None, **extra):
        item = {"op": op}
        if arg is not None:
            item["arg"] = arg
        item.update(extra)
        self.instructions.append(item)
        return len(self.instructions) - 1

    def patch(self, index, target):
        self.instructions[index]["arg"] = target

    def constant(self, value):
        self.constants.append(_constant(value))
        return len(self.constants) - 1

    def temp_slot(self):
        name = f"__reg{self.scope.temps}"
        self.scope.temps += 1
        self.scope.local_names.append(name)
        return len(self.scope.local_names) - 1

    def operand(self, node):
        if isinstance(node, ast.Name):
            slot = self.scope.slot(node.id)
            if slot is not None:
                return ["local", slot]
            raise _NotReg()
        if isinstance(node, ast.Constant) and isinstance(node.value, _CONST_KINDS):
            return ["const", self.constant(node.value)]
        raise _NotReg()

    def reg_expr(self, node, dst=None):
        if isinstance(node, (ast.Name, ast.Constant)):
            operand = self.operand(node)
            if dst is not None and operand != ["local", dst]:
                self.emit("REG_MOVE", dst=dst, src=operand)
                return ["local", dst]
            return operand
        if isinstance(node, ast.BinOp):
            kind = _BINOPS.get(type(node.op))
            if kind is None:
                raise _NotReg()
            left = self.reg_expr(node.left)
            right = self.reg_expr(node.right)
            target = dst if dst is not None else self.temp_slot()
            self.emit("REG_BIN", dst=target, lhs=left, rhs=right, kind=kind)
            return ["local", target]
        if isinstance(node, ast.UnaryOp):
            kind = _UNARY_OPS.get(type(node.op))
            if kind is None:
                raise _NotReg()
            src = self.reg_expr(node.operand)
            target = dst if dst is not None else self.temp_slot()
            self.emit("REG_UNARY", dst=target, src=src, kind=kind)
            return ["local", target]
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            kind = _COMPARE_OPS.get(type(node.ops[0]))
            if kind is None:
                raise _NotReg()
            left = self.reg_expr(node.left)
            right = self.reg_expr(node.comparators[0])
            target = dst if dst is not None else self.temp_slot()
            self.emit("REG_COMPARE", dst=target, lhs=left, rhs=right, kind=kind)
            return ["local", target]
        raise _NotReg()

    def load_name(self, name):
        slot = self.scope.slot(name)
        if slot is not None:
            self.emit("LOAD_LOCAL", slot)
        elif name in self.scope.globals:
            self.emit("LOAD_GLOBAL", name)
        else:
            self.emit("LOAD_NAME", name)

    def store_name(self, name):
        slot = self.scope.slot(name)
        if slot is not None:
            self.emit("STORE_LOCAL", slot)
        elif name in self.scope.globals:
            self.emit("STORE_GLOBAL", name)
        else:
            self.emit("STORE_NAME", name)

    def compile_module(self, tree):
        for statement in tree.body:
            self.statement(statement)
        self.emit("LOAD_CONST", self.constant(None))
        self.emit("RETURN_VALUE")
        return {
            "magic": "QUANTAR-BYTECODE",
            "version": 2,
            "source": getattr(tree, "_quantar_source", "<quantar>"),
            "name": self.scope.name,
            "constants": self.constants,
            "instructions": self.instructions,
            "local_names": self.scope.local_names,
            "globals": sorted(self.scope.globals),
        }

    def statement(self, node):
        method = getattr(self, "stmt_" + type(node).__name__, None)
        if method is None:
            raise CompileError(f"unsupported statement: {type(node).__name__}")
        method(node)

    def expr(self, node):
        method = getattr(self, "expr_" + type(node).__name__, None)
        if method is None:
            raise CompileError(f"unsupported expression: {type(node).__name__}")
        method(node)

    def stmt_Expr(self, node):
        self.expr(node.value)
        self.emit("POP_TOP")

    def stmt_Pass(self, node):
        pass

    def stmt_Break(self, node):
        if not getattr(self, "_loops", None):
            raise CompileError("'break' outside loop")
        index = self.emit("JUMP", 0)
        self._loops[-1]["breaks"].append(index)

    def stmt_Continue(self, node):
        if not getattr(self, "_loops", None):
            raise CompileError("'continue' outside loop")
        index = self.emit("JUMP", 0)
        self._loops[-1]["continues"].append(index)

    def stmt_Return(self, node):
        if node.value is None:
            self.emit("LOAD_CONST", self.constant(None))
        else:
            self.expr(node.value)
        self.emit("RETURN_VALUE")

    def stmt_Delete(self, node):
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.emit("DELETE_NAME", target.id)
            elif isinstance(target, ast.Attribute):
                self.expr(target.value)
                self.emit("DELETE_ATTR", target.attr)
            elif isinstance(target, ast.Subscript):
                self.expr(target.value)
                self.expr(target.slice)
                self.emit("DELETE_SUBSCR")
            else:
                raise CompileError("unsupported delete target")

    def stmt_Assign(self, node):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            slot = self.scope.slot(node.targets[0].id)
            if slot is not None:
                try:
                    self.reg_expr(node.value, dst=slot)
                    return
                except _NotReg:
                    pass
        if len(node.targets) > 1:
            self.expr(node.value)
            for target in node.targets[:-1]:
                self.emit("DUP_TOP")
                self.store_target(target)
            self.store_target(node.targets[-1])
        else:
            self.expr(node.value)
            self.store_target(node.targets[0])

    def stmt_AnnAssign(self, node):
        if node.value is not None:
            self.expr(node.value)
            self.store_target(node.target)

    def stmt_AugAssign(self, node):
        target = node.target
        if isinstance(target, ast.Name):
            slot = self.scope.slot(target.id)
            if slot is not None:
                try:
                    left = ["local", slot]
                    if isinstance(node.value, (ast.Name, ast.Constant)):
                        right = self.operand(node.value)
                    else:
                        right = self.reg_expr(node.value)
                    self.emit(
                        "REG_BIN",
                        dst=slot,
                        lhs=left,
                        rhs=right,
                        kind=_BINOPS[type(node.op)],
                    )
                    return
                except _NotReg:
                    pass
            self.load_name(target.id)
            self.expr(node.value)
            self.emit("BINARY_OP", _BINOPS[type(node.op)])
            self.store_name(target.id)
        elif isinstance(target, ast.Attribute):
            self.expr(target.value)
            self.emit("DUP_TOP")
            self.emit("LOAD_ATTR", target.attr)
            self.expr(node.value)
            self.emit("BINARY_OP", _BINOPS[type(node.op)])
            self.emit("ROT_TWO")
            self.emit("STORE_ATTR", target.attr)
        elif isinstance(target, ast.Subscript):
            self.expr(target.value)
            self.expr(target.slice)
            self.emit("DUP_TOP_TWO")
            self.emit("BINARY_SUBSCR")
            self.expr(node.value)
            self.emit("BINARY_OP", _BINOPS[type(node.op)])
            self.emit("ROT_THREE")
            self.emit("STORE_SUBSCR")
        else:
            raise CompileError("unsupported augmented assignment target")

    def stmt_If(self, node):
        self.expr(node.test)
        false_jump = self.emit("POP_JUMP_IF_FALSE", 0)
        for statement in node.body:
            self.statement(statement)
        end_jump = self.emit("JUMP", 0)
        self.patch(false_jump, len(self.instructions))
        for statement in node.orelse:
            self.statement(statement)
        self.patch(end_jump, len(self.instructions))

    def stmt_While(self, node):
        start = len(self.instructions)
        self.expr(node.test)
        exit_jump = self.emit("POP_JUMP_IF_FALSE", 0)
        loop = {"breaks": [], "continues": [], "start": start}
        self._loops = getattr(self, "_loops", []) + [loop]
        for statement in node.body:
            self.statement(statement)
        for index in loop["continues"]:
            self.patch(index, start)
        self.emit("JUMP", start)
        self.patch(exit_jump, len(self.instructions))
        for statement in node.orelse:
            self.statement(statement)
        for index in loop["breaks"]:
            self.patch(index, len(self.instructions))
        self._loops.pop()

    def stmt_For(self, node):
        self.expr(node.iter)
        self.emit("GET_ITER")
        start = len(self.instructions)
        exit_jump = self.emit("FOR_ITER", 0)
        self.store_target(node.target)
        loop = {"breaks": [], "continues": [], "start": start}
        self._loops = getattr(self, "_loops", []) + [loop]
        for statement in node.body:
            self.statement(statement)
        for index in loop["continues"]:
            self.patch(index, start)
        self.emit("JUMP", start)
        self.patch(exit_jump, len(self.instructions))
        for statement in node.orelse:
            self.statement(statement)
        for index in loop["breaks"]:
            self.patch(index, len(self.instructions))
        self._loops.pop()

    def stmt_With(self, node):
        exits = []
        for item in node.items:
            self.expr(item.context_expr)
            self.emit("ENTER_WITH")
            exits.append(True)
            if item.optional_vars is not None:
                self.store_target(item.optional_vars)
        for statement in node.body:
            self.statement(statement)
        for _ in exits:
            self.emit("EXIT_WITH")

    def stmt_Import(self, node):
        for alias in node.names:
            self.emit(
                "IMPORT_NAME",
                alias.name,
                module=alias.name,
                level=0,
                fromlist=[],
            )
            bound = alias.asname or alias.name.split(".")[0]
            self.store_name(bound)

    def stmt_ImportFrom(self, node):
        module = node.module or ""
        names = [alias.name for alias in node.names if alias.name != "*"]
        self.emit(
            "IMPORT_NAME",
            module,
            module=module,
            level=node.level or 0,
            fromlist=names,
        )
        if any(alias.name == "*" for alias in node.names):
            self.emit("IMPORT_STAR")
            return
        for alias in node.names:
            self.emit("DUP_TOP")
            self.emit("IMPORT_FROM", alias.name)
            self.store_name(alias.asname or alias.name)
        self.emit("POP_TOP")

    def stmt_Assert(self, node):
        self.expr(node.test)
        self.emit("ASSERT")
        if node.msg is not None:
            self.expr(node.msg)
            self.emit("POP_TOP")

    def stmt_FunctionDef(self, node):
        self._function(node)

    def stmt_AsyncFunctionDef(self, node):
        raise CompileError("async functions are not supported")

    def stmt_ClassDef(self, node):
        raise CompileError("class definitions are not supported")

    def stmt_Global(self, node):
        self.scope.globals.update(node.names)

    def stmt_Nonlocal(self, node):
        pass

    def stmt_Try(self, node):
        raise CompileError("try/except is not supported")

    def stmt_Raise(self, node):
        if node.exc is None:
            self.emit("LOAD_CONST", self.constant(None))
        else:
            self.expr(node.exc)
        self.emit("RAISE")

    def _function(self, node):
        collector = _LocalCollector()
        for argument in (
            list(getattr(node.args, "posonlyargs", []))
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        ):
            collector.add(argument.arg)
        if node.args.vararg is not None:
            collector.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            collector.add(node.args.kwarg.arg)
        for statement in node.body:
            collector.visit(statement)
        local_names = [name for name in collector.names if name not in collector.globals]
        for name in node.args.kwonlyargs:
            if name.arg not in local_names:
                local_names.append(name.arg)
        params = (
            [argument.arg for argument in getattr(node.args, "posonlyargs", [])]
            + [argument.arg for argument in node.args.args]
        )

        compiler = _Compiler(node.name, params=params, parent=self)
        compiler.scope.local_names = local_names
        compiler.scope.globals = set(collector.globals)
        if node.args.vararg is not None:
            compiler.scope.local_names.append(node.args.vararg.arg)
        if node.args.kwarg is not None:
            compiler.scope.local_names.append(node.args.kwarg.arg)
        for statement in node.body:
            compiler.statement(statement)
        compiler.emit("LOAD_CONST", compiler.constant(None))
        compiler.emit("RETURN_VALUE")

        defaults = list(node.args.defaults)
        for default in defaults:
            self.expr(default)
        self.emit(
            "MAKE_FUNCTION",
            name=node.name,
            params=params,
            defaults=len(defaults),
            code=compiler.instructions,
            local_names=compiler.scope.local_names,
            globals=sorted(compiler.scope.globals),
            line=getattr(node, "lineno", None),
        )
        for decorator in reversed(node.decorator_list):
            self.expr(decorator)
            self.emit("ROT_TWO")
            self.emit("CALL", positional=1, keywords=[])
        self.store_name(node.name)

    def store_target(self, node):
        if isinstance(node, ast.Name):
            self.store_name(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            self.emit("UNPACK_SEQUENCE", len(node.elts))
            for item in node.elts:
                self.store_target(item)
        elif isinstance(node, ast.Starred):
            raise CompileError("starred assignment is not supported")
        elif isinstance(node, ast.Attribute):
            self.expr(node.value)
            self.emit("STORE_ATTR", node.attr)
        elif isinstance(node, ast.Subscript):
            self.expr(node.value)
            self.expr(node.slice)
            self.emit("STORE_SUBSCR")
        else:
            raise CompileError(f"unsupported assignment target: {type(node).__name__}")

    def expr_Constant(self, node):
        self.emit("LOAD_CONST", self.constant(node.value))

    def expr_Name(self, node):
        self.load_name(node.id)

    def expr_Attribute(self, node):
        self.expr(node.value)
        self.emit("LOAD_ATTR", node.attr)

    def expr_Subscript(self, node):
        self.expr(node.value)
        self.expr(node.slice)
        self.emit("BINARY_SUBSCR")

    def expr_Slice(self, node):
        count = 0
        for item in (node.lower, node.upper, node.step):
            if item is None:
                self.emit("LOAD_CONST", self.constant(None))
            else:
                self.expr(item)
            count += 1
        self.emit("BUILD_SLICE", count)

    def expr_BinOp(self, node):
        self.expr(node.left)
        self.expr(node.right)
        self.emit("BINARY_OP", _BINOPS[type(node.op)])

    def expr_UnaryOp(self, node):
        self.expr(node.operand)
        self.emit("UNARY_OP", _UNARY_OPS[type(node.op)])

    def expr_BoolOp(self, node):
        jump_op = "JumpIfFalseOrPop" if isinstance(node.op, ast.And) else "JumpIfTrueOrPop"
        opname = "JUMP_IF_FALSE_OR_POP" if isinstance(node.op, ast.And) else "JUMP_IF_TRUE_OR_POP"
        jumps = []
        for index, value in enumerate(node.values):
            self.expr(value)
            if index < len(node.values) - 1:
                jumps.append(self.emit(opname, 0))
        for index in jumps:
            self.patch(index, len(self.instructions))

    def expr_Compare(self, node):
        self.expr(node.left)
        for comparator in node.comparators:
            self.expr(comparator)
        self.emit("COMPARE_CHAIN", [_COMPARE_OPS[type(op)] for op in node.ops])

    def expr_IfExp(self, node):
        self.expr(node.test)
        false_jump = self.emit("POP_JUMP_IF_FALSE", 0)
        self.expr(node.body)
        end_jump = self.emit("JUMP", 0)
        self.patch(false_jump, len(self.instructions))
        self.expr(node.orelse)
        self.patch(end_jump, len(self.instructions))

    def expr_List(self, node):
        for item in node.elts:
            if isinstance(item, ast.Starred):
                self.expr(item.value)
            else:
                self.expr(item)
        self.emit("BUILD_LIST", len(node.elts))

    def expr_Tuple(self, node):
        for item in node.elts:
            if isinstance(item, ast.Starred):
                self.expr(item.value)
            else:
                self.expr(item)
        self.emit("BUILD_TUPLE", len(node.elts))

    def expr_Set(self, node):
        for item in node.elts:
            self.expr(item)
        self.emit("BUILD_SET", len(node.elts))

    def expr_Dict(self, node):
        count = 0
        for key, value in zip(node.keys, node.values):
            if key is None:
                self.expr(value)
            else:
                self.expr(key)
                self.expr(value)
                count += 1
        self.emit("BUILD_DICT", count)

    def expr_Call(self, node):
        self.expr(node.func)
        positional = []
        keywords = []
        varargs = None
        varkw = None
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                varargs = argument.value
            else:
                positional.append(argument)
        for keyword in node.keywords:
            if keyword.arg is None:
                varkw = keyword.value
            else:
                keywords.append(keyword)
        for argument in positional:
            self.expr(argument)
        if varargs is not None:
            self.expr(varargs)
        for keyword in keywords:
            self.expr(keyword.value)
        if varkw is not None:
            self.expr(varkw)
        if varargs is None and varkw is None:
            self.emit(
                "CALL",
                positional=len(positional),
                keywords=[keyword.arg for keyword in keywords],
            )
        else:
            self.emit(
                "CALL_EX",
                positional=len(positional),
                keywords=[keyword.arg for keyword in keywords],
                varargs=varargs is not None,
                varkw=varkw is not None,
            )

    def expr_Lambda(self, node):
        collector = _LocalCollector()
        params = [argument.arg for argument in node.args.args]
        for param in params:
            collector.add(param)
        collector.visit(node.body)
        compiler = _Compiler("<lambda>", params=params, parent=self)
        compiler.scope.local_names = collector.names
        compiler.expr(node.body)
        compiler.emit("RETURN_VALUE")
        defaults = list(node.args.defaults)
        for default in defaults:
            self.expr(default)
        self.emit(
            "MAKE_FUNCTION",
            name="<lambda>",
            params=params,
            defaults=len(defaults),
            code=compiler.instructions,
            local_names=compiler.scope.local_names,
            globals=[],
            line=getattr(node, "lineno", None),
        )

    def expr_JoinedStr(self, node):
        count = 0
        for value in node.values:
            if isinstance(value, ast.Constant):
                self.emit("LOAD_CONST", self.constant(str(value.value)))
            elif isinstance(value, ast.FormattedValue):
                self.expr(value.value)
                spec = None
                if value.format_spec is not None:
                    spec = "".join(
                        str(part.value)
                        for part in value.format_spec.values
                        if isinstance(part, ast.Constant)
                    )
                self.emit(
                    "FORMAT_VALUE",
                    conversion=value.conversion,
                    spec=spec,
                )
            else:
                raise CompileError("unsupported f-string component")
            count += 1
        self.emit("BUILD_STRING", count)

    def expr_NamedExpr(self, node):
        self.expr(node.value)
        self.emit("DUP_TOP")
        self.store_target(node.target)

    def expr_Starred(self, node):
        self.expr(node.value)

    def _comprehension(self, node, kind):
        generators = node.generators
        name = {"list": "<listcomp>", "set": "<setcomp>", "dict": "<dictcomp>", "gen": "<genexpr>"}[kind]
        compiler = _Compiler(name, params=["__iter0"], parent=self)
        local_names = ["__iter0", "__result"]
        for generator in generators:
            names = set()
            _target_names(generator.target, names)
            for item in sorted(names):
                if item not in local_names:
                    local_names.append(item)
        compiler.scope.local_names = local_names
        result_slot = local_names.index("__result")
        compiler.emit("BUILD_DICT" if kind == "dict" else "BUILD_LIST", 0)
        compiler.emit("STORE_LOCAL", result_slot)
        starts = []
        exits = []
        for position, generator in enumerate(generators):
            if position == 0:
                compiler.emit("LOAD_LOCAL", 0)
            else:
                compiler.expr(generator.iter)
            compiler.emit("GET_ITER")
            start = len(compiler.instructions)
            starts.append(start)
            exit_jump = compiler.emit("FOR_ITER", 0)
            exits.append(exit_jump)
            compiler.store_target(generator.target)
            for condition in generator.ifs:
                compiler.expr(condition)
                compiler.emit("POP_JUMP_IF_FALSE", start)
        if kind == "dict":
            compiler.emit("LOAD_LOCAL", result_slot)
            compiler.expr(node.key)
            compiler.expr(node.value)
            compiler.emit("STORE_SUBSCR")
        elif kind == "set":
            compiler.emit("LOAD_LOCAL", result_slot)
            compiler.emit("LOAD_ATTR", "add")
            compiler.expr(node.elt)
            compiler.emit("CALL", positional=1, keywords=[])
            compiler.emit("POP_TOP")
        else:
            compiler.emit("LOAD_LOCAL", result_slot)
            compiler.emit("LOAD_ATTR", "append")
            compiler.expr(node.elt)
            compiler.emit("CALL", positional=1, keywords=[])
            compiler.emit("POP_TOP")
        for position in range(len(generators) - 1, -1, -1):
            compiler.emit("JUMP", starts[position])
            compiler.patch(exits[position], len(compiler.instructions))
            if position > 0:
                compiler.emit("JUMP", starts[position - 1])
        compiler.emit("LOAD_LOCAL", result_slot)
        compiler.emit("RETURN_VALUE")

        self.expr(generators[0].iter)
        self.emit(
            "MAKE_FUNCTION",
            name=name,
            params=["__iter0"],
            defaults=0,
            code=compiler.instructions,
            local_names=local_names,
            globals=[],
            line=getattr(node, "lineno", None),
        )
        self.emit("ROT_TWO")
        self.emit("CALL", positional=1, keywords=[])

    def expr_ListComp(self, node):
        self._comprehension(node, "list")

    def expr_SetComp(self, node):
        self._comprehension(node, "set")

    def expr_GeneratorExp(self, node):
        self._comprehension(node, "gen")

    def expr_DictComp(self, node):
        self._comprehension(node, "dict")


def compile_ast(tree, filename="<quantar>"):
    compiler = _Compiler(module=True)
    result = compiler.compile_module(tree)
    result["source"] = filename
    return result


def compile_source(source, filename="<quantar>"):
    tree = ast_builder.parse_ast(source, filename)
    lowered = ast_builder.lower_ast(tree)
    return compile_ast(lowered, filename)


def compile_file(path, output=None):
    path = Path(path)
    payload = compile_source(path.read_text(encoding="utf-8"), str(path))
    text = json.dumps(payload, separators=(",", ":"))
    if output is not None:
        Path(output).write_text(text, encoding="utf-8")
    return text


def run_payload(payload):
    from quantum import backend as quantum_backend

    kernels = quantum_backend.get_backend_module()
    kernels.run_bytecode(json.dumps(payload))


def run_source(source, filename="<quantar>"):
    run_payload(compile_source(source, filename))


def run_file(path):
    path = Path(path)
    if path.suffix == ".qtb":
        from quantum import backend as quantum_backend

        kernels = quantum_backend.get_backend_module()
        kernels.run_bytecode(path.read_bytes())
        return path
    payload = compile_source(path.read_text(encoding="utf-8"), str(path))
    run_payload(payload)
    return path


def build_file(path, output=None):
    path = Path(path)
    text = compile_file(path)
    if output is None:
        output = path.with_suffix(".qtb")
    output = Path(output)
    output.write_bytes(container_bytes(text))
    return output


def container_bytes(text):
    data = text.encode("utf-8")
    return b"QUANTAR\x00BYTECODE" + len(data).to_bytes(8, "little") + data
