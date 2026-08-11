# -*- coding: utf-8 -*-
"""
安全的 Band Math 表达式解析器
替代 eval，只允许数学运算符、函数和已注册的波段变量。
"""

import ast
import operator as op
import numpy as np
import math
import logging
from typing import Any, Dict

logger = logging.getLogger('rs_geology')


_ALLOWED_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}

_ALLOWED_UNARY_OPS = {
    ast.UAdd: op.pos,
    ast.USub: op.neg,
}

_ALLOWED_FUNCS = {
    'sqrt': np.sqrt,
    'log': np.log,
    'log10': np.log10,
    'exp': np.exp,
    'abs': np.abs,
    'sin': np.sin,
    'cos': np.cos,
    'tan': np.tan,
    'max': np.maximum,
    'min': np.minimum,
    'clip': np.clip,
    'where': np.where,
}


def _safe_eval_node(node: ast.AST, variables: Dict[str, np.ndarray]) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return np.float32(node.value)
        raise ValueError(f"不支持的常量类型: {type(node.value)}")

    if isinstance(node, ast.Name):
        name = node.id
        if name in variables:
            return variables[name]
        # 支持大小写不敏感的波段名（如 b1/B1）
        lower_map = {k.lower(): k for k in variables}
        lookup = name.lower()
        if lookup in lower_map:
            return variables[lower_map[lookup]]
        if name in _ALLOWED_FUNCS:
            return _ALLOWED_FUNCS[name]
        raise ValueError(f"未定义的变量或函数: {name}")

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BIN_OPS:
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        left = _safe_eval_node(node.left, variables)
        right = _safe_eval_node(node.right, variables)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore', under='ignore'):
            return _ALLOWED_BIN_OPS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _ALLOWED_UNARY_OPS:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        operand = _safe_eval_node(node.operand, variables)
        return _ALLOWED_UNARY_OPS[type(node.op)](operand)

    if isinstance(node, ast.Call):
        func = _safe_eval_node(node.func, variables)
        args = [_safe_eval_node(arg, variables) for arg in node.args]
        kwargs = {kw.arg: _safe_eval_node(kw.value, variables) for kw in node.keywords}
        return func(*args, **kwargs)

    if isinstance(node, ast.Subscript):
        # 不支持下标访问，避免复杂表达式
        raise ValueError("表达式中不允许下标访问")

    raise ValueError(f"不支持的语法节点: {type(node).__name__}")


def safe_eval_expr(rs_data, expression: str, extra_vars: Dict[str, np.ndarray] = None) -> np.ndarray:
    """
    安全计算 Band Math 表达式。
    表达式中可使用波段名作为变量，以及 sqrt/log/abs 等函数。
    """
    expression = expression.strip()
    variables = {name: rs_data.bands[name] for name in rs_data.names}
    if extra_vars:
        variables.update(extra_vars)

    try:
        tree = ast.parse(expression, mode='eval')
        result = _safe_eval_node(tree, variables)
        if not isinstance(result, np.ndarray):
            result = np.full(rs_data.shape, float(result), dtype=np.float32)
        return np.asarray(result, dtype=np.float32)
    except Exception as e:
        logger.error(f"Band Math 表达式计算失败: {expression}, 错误: {e}")
        raise ValueError(f"表达式 '{expression}' 计算失败: {e}")


def sample_line_profile(arr: np.ndarray, p1, p2, n_samples: int = None) -> Dict:
    """
    沿直线采样像元值。
    p1, p2 为 (x, y) 像素坐标，返回 dict：{distance, values, coords}。
    """
    x0, y0 = p1
    x1, y1 = p2
    if n_samples is None:
        n_samples = max(int(np.ceil(np.hypot(x1 - x0, y1 - y0))), 2)
    t = np.linspace(0, 1, n_samples)
    xs = np.clip(np.round(x0 + t * (x1 - x0)).astype(int), 0, arr.shape[1] - 1)
    ys = np.clip(np.round(y0 + t * (y1 - y0)).astype(int), 0, arr.shape[0] - 1)
    values = arr[ys, xs]
    distances = np.linspace(0, np.hypot(x1 - x0, y1 - y0), n_samples)
    return {
        'distance': distances,
        'values': np.asarray(values),
        'coords': list(zip(xs.tolist(), ys.tolist())),
    }
