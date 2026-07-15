# -*- coding: utf-8 -*-
"""
模糊逻辑 (Fuzzy Logic) 成矿预测
- 隶属度函数：线性、高斯、S 型、Z 型
- 模糊算子：AND (min)、OR (max)、代数积、代数和
- 加权综合
"""

import numpy as np
import logging
from typing import Callable, Dict, List, Optional

logger = logging.getLogger('rs_geology')


def membership_linear(x: np.ndarray, a: float, b: float,
                      increasing: bool = True) -> np.ndarray:
    """
    线性隶属度函数。
    increasing=True:  从 a 的 0 线性增加到 b 的 1
    increasing=False: 从 a 的 1 线性减小到 b 的 0
    """
    x = np.asarray(x, dtype=np.float32)
    if increasing:
        mu = (x - a) / (b - a + 1e-9)
    else:
        mu = (b - x) / (b - a + 1e-9)
    return np.clip(mu, 0.0, 1.0)


def membership_gaussian(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    """高斯隶属度函数。"""
    return np.exp(-((x - center) ** 2) / (2 * sigma ** 2 + 1e-9))


def membership_sigmoid(x: np.ndarray, center: float, gain: float) -> np.ndarray:
    """S 型隶属度函数。"""
    return 1.0 / (1.0 + np.exp(-gain * (x - center)))


def membership_z(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Z 型隶属度函数：在 a 以上为 0，b 以下为 1，中间递减。"""
    return membership_linear(x, a, b, increasing=False)


def membership_s(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """S 型隶属度函数：在 a 以下为 0，b 以上为 1，中间递增。"""
    return membership_linear(x, a, b, increasing=True)


FUZZY_OPERATORS = {
    'min': lambda layers: np.min(np.stack(layers, axis=0), axis=0),
    'max': lambda layers: np.max(np.stack(layers, axis=0), axis=0),
    'product': lambda layers: np.prod(np.stack(layers, axis=0), axis=0),
    'sum': lambda layers: np.clip(np.sum(np.stack(layers, axis=0), axis=0), 0, 1),
    'gamma': lambda layers, gamma=0.5: _gamma_operator(layers, gamma),
}


def _gamma_operator(layers: List[np.ndarray], gamma: float = 0.5) -> np.ndarray:
    """Gamma 算子：代数积的 1-gamma 次方 × 代数和的 gamma 次方。"""
    stacked = np.stack(layers, axis=0)
    product = np.prod(stacked, axis=0)
    sum_comp = 1.0 - np.prod(1.0 - stacked, axis=0)
    return (product ** (1 - gamma)) * (sum_comp ** gamma)


def fuzzy_membership(layer: np.ndarray,
                     func_type: str = 'linear',
                     params: Optional[Dict] = None) -> np.ndarray:
    """
    对单个证据图层计算模糊隶属度。
    func_type: 'linear', 'gaussian', 'sigmoid', 'z', 's'
    params: 对应函数的参数
    """
    params = params or {}
    x = np.asarray(layer, dtype=np.float32)
    if func_type == 'linear':
        return membership_linear(x, params.get('a', 0), params.get('b', 1),
                                 params.get('increasing', True))
    elif func_type == 'gaussian':
        return membership_gaussian(x, params.get('center', 0), params.get('sigma', 1))
    elif func_type == 'sigmoid':
        return membership_sigmoid(x, params.get('center', 0), params.get('gain', 1))
    elif func_type == 'z':
        return membership_z(x, params.get('a', 0), params.get('b', 1))
    elif func_type == 's':
        return membership_s(x, params.get('a', 0), params.get('b', 1))
    else:
        raise ValueError(f"未知隶属度函数类型: {func_type}")


def fuzzy_aggregate(membership_layers: List[np.ndarray],
                    operator: str = 'gamma',
                    weights: Optional[np.ndarray] = None,
                    gamma: float = 0.5) -> np.ndarray:
    """
    聚合多个模糊隶属度图层。
    operator: 'min', 'max', 'product', 'sum', 'gamma', 'weighted'
    weights: 当 operator='weighted' 时使用
    """
    if not membership_layers:
        raise ValueError("membership_layers 为空")

    stacked = np.stack(membership_layers, axis=0)

    if operator == 'weighted':
        if weights is None:
            weights = np.ones(len(membership_layers)) / len(membership_layers)
        weights = np.asarray(weights).reshape(-1, 1, 1)
        return np.clip(np.sum(stacked * weights, axis=0), 0, 1)
    elif operator in FUZZY_OPERATORS:
        if operator == 'gamma':
            return FUZZY_OPERATORS[operator](membership_layers, gamma)
        return FUZZY_OPERATORS[operator](membership_layers)
    else:
        raise ValueError(f"未知模糊算子: {operator}")


def fuzzy_pipeline(evidence_layers: Dict[str, np.ndarray],
                   fuzzy_configs: List[Dict],
                   operator: str = 'gamma',
                   weights: Optional[np.ndarray] = None,
                   gamma: float = 0.5) -> Dict:
    """
    模糊逻辑完整流程。
    fuzzy_configs: 每个证据图层的模糊化配置
        [{'name': 'fault_dist', 'func_type': 'linear', 'params': {'a': 0, 'b': 5000, 'increasing': False}}, ...]
    """
    memberships = []
    for cfg in fuzzy_configs:
        name = cfg['name']
        layer = evidence_layers[name]
        mu = fuzzy_membership(layer, cfg.get('func_type', 'linear'), cfg.get('params', {}))
        memberships.append(mu)
        logger.info(f"模糊化 {name}: range [{mu.min():.3f}, {mu.max():.3f}]")

    aggregated = fuzzy_aggregate(memberships, operator=operator, weights=weights, gamma=gamma)
    return {
        'memberships': dict(zip([c['name'] for c in fuzzy_configs], memberships)),
        'aggregated': aggregated,
        'operator': operator,
        'weights': weights,
    }
