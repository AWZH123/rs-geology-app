# -*- coding: utf-8 -*-
"""
证据权重法 (Weights of Evidence, WofE)
- 基于二值化证据图层计算 W+、W-、Contrast
- 合成后验概率成矿有利度图
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


def _safe_logit(p: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """安全 logit 变换。"""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def wofe_weights(evidence: np.ndarray, deposits: np.ndarray,
                 area_units: float = 1.0) -> Dict:
    """
    计算单个二值证据图层的 W+、W-、Contrast、方差、Studentized contrast。
    evidence: 二值证据图层（1 表示证据存在，0 表示不存在，nan 为无效）
    deposits: 矿点二值图层（1 为矿点，0 为非矿点）
    area_units: 像元面积（用于面积加权，默认 1）
    """
    ev_flat = evidence.ravel()
    dep_flat = deposits.ravel()
    valid = np.isfinite(ev_flat) & np.isfinite(dep_flat)
    ev = ev_flat[valid].astype(bool)
    dep = dep_flat[valid].astype(bool)

    n_dep = int(dep.sum())
    n_total = len(dep)
    if n_dep == 0:
        raise ValueError("没有矿点，无法计算证据权重")

    # 面积加权计数
    ev_area = ev.sum() * area_units
    no_ev_area = (~ev).sum() * area_units
    dep_area = dep.sum() * area_units
    dep_and_ev = (ev & dep).sum() * area_units
    dep_and_no_ev = ((~ev) & dep).sum() * area_units

    # 防止除零
    eps = 1e-12
    p_ev_given_dep = dep_and_ev / (dep_area + eps)
    p_ev_given_no_dep = (ev_area - dep_and_ev) / (n_total * area_units - dep_area + eps)
    p_no_ev_given_dep = dep_and_no_ev / (dep_area + eps)
    p_no_ev_given_no_dep = (no_ev_area - dep_and_no_ev) / (n_total * area_units - dep_area + eps)

    w_plus = np.log((p_ev_given_dep + eps) / (p_ev_given_no_dep + eps))
    w_minus = np.log((p_no_ev_given_dep + eps) / (p_no_ev_given_no_dep + eps))
    contrast = w_plus - w_minus

    # 方差估计 (Bonham-Carter, 1994)
    var_w_plus = 1.0 / (dep_and_ev + eps) + 1.0 / (ev_area - dep_and_ev + eps)
    var_w_minus = 1.0 / (dep_and_no_ev + eps) + 1.0 / (no_ev_area - dep_and_no_ev + eps)
    std_contrast = contrast / np.sqrt(var_w_plus + var_w_minus + eps)

    return {
        'w_plus': float(w_plus),
        'w_minus': float(w_minus),
        'contrast': float(contrast),
        'std_contrast': float(std_contrast),
        'var_w_plus': float(var_w_plus),
        'var_w_minus': float(var_w_minus),
        'n_dep_in_ev': int(dep_and_ev / area_units),
        'n_dep_total': n_dep,
        'ev_area': float(ev_area),
    }


def wofe_predict(evidence_layers: Dict[str, np.ndarray],
                 weights: Dict[str, Dict],
                 prior_prob: float = 0.5) -> np.ndarray:
    """
    根据证据权重合成后验概率图。
    evidence_layers: {name: 二值证据图层}
    weights: {name: wofe_weights 返回的字典}
    prior_prob: 先验概率
    """
    names = list(evidence_layers.keys())
    if not names:
        raise ValueError("证据图层为空")

    shape = evidence_layers[names[0]].shape
    logit_post = np.full(shape, _safe_logit(prior_prob), dtype=np.float32)

    for name in names:
        ev = evidence_layers[name]
        w = weights[name]
        # 证据存在用 W+，不存在用 W-
        contrib = np.where(ev > 0, w['w_plus'], w['w_minus'])
        contrib[np.isnan(ev)] = 0.0
        logit_post = logit_post + contrib

    post_prob = 1.0 / (1.0 + np.exp(-logit_post))
    return post_prob


def wofe_pipeline(evidence_layers: Dict[str, np.ndarray],
                  deposits: np.ndarray,
                  prior_prob: float = 0.5,
                  min_contrast: Optional[float] = None) -> Dict:
    """
    WofE 完整流程：计算权重 + 预测后验概率。
    min_contrast: 若指定，只保留 |Contrast| >= min_contrast 的证据图层。
    """
    weights = {}
    for name, ev in evidence_layers.items():
        weights[name] = wofe_weights(ev, deposits)
        logger.info(f"WofE {name}: C={weights[name]['contrast']:.3f}, "
                    f"StdC={weights[name]['std_contrast']:.3f}")

    if min_contrast is not None:
        weights = {k: v for k, v in weights.items() if abs(v['contrast']) >= min_contrast}
        evidence_layers = {k: evidence_layers[k] for k in weights.keys()}

    prediction = wofe_predict(evidence_layers, weights, prior_prob)
    return {
        'weights': weights,
        'prediction': prediction,
        'evidence_layers': evidence_layers,
        'prior_prob': prior_prob,
    }


def wofe_table(weights: Dict[str, Dict]) -> pd.DataFrame:
    """将权重结果转为 DataFrame。"""
    rows = []
    for name, w in weights.items():
        row = {'evidence': name}
        row.update(w)
        rows.append(row)
    return pd.DataFrame(rows)
