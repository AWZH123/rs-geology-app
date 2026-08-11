# -*- coding: utf-8 -*-
"""
三位一体证据组织（叶天竺勘查区找矿预测框架）
=========================================
把证据层归类为三大类，并据此综合为「三位一体有利度图」：

- 成矿地质体 (geological_body)：侵入岩体、含矿地层、成矿专属地质体
- 成矿结构面 (structural_plane)：断裂、构造破碎带、岩性/岩相界面、接触带
- 成矿作用特征标志 (mineralization_marker)：蚀变、地球化学异常、矿化指示标志

综合策略：类内按（可选）权重取加权和归一化到 [0,1]；类间按类权重取加权和，
得到 [0,1] 的三位一体综合有利度图。可直接作为知识驱动预测的先验/约束，
也用于论文「三位一体」证据组织章节的图件与统计。
"""

from typing import Dict, List, Optional

import numpy as np

# 角色键
GEOLOGICAL_BODY = 'geological_body'
STRUCTURAL_PLANE = 'structural_plane'
MINERALIZATION_MARKER = 'mineralization_marker'

ROLE_KEYS = [GEOLOGICAL_BODY, STRUCTURAL_PLANE, MINERALIZATION_MARKER]
ROLE_LABELS = {
    GEOLOGICAL_BODY: '成矿地质体',
    STRUCTURAL_PLANE: '成矿结构面',
    MINERALIZATION_MARKER: '成矿作用特征标志',
}
DEFAULT_CATEGORY_WEIGHTS = {
    GEOLOGICAL_BODY: 0.40,
    STRUCTURAL_PLANE: 0.30,
    MINERALIZATION_MARKER: 0.30,
}

# 启发式默认归类（按图层名关键词）
_BODY_HINTS = ['侵入', '岩体', '花岗', '地层', '地质体', '火山', '基底', 'body', 'intrus']
_PLANE_HINTS = ['断裂', '断层', '构造', '破碎', '接触', '界面', '节理', 'fault', 'struct', 'contact']
_MARKER_HINTS = ['蚀变', '异常', '化探', '羟基', '铁染', '矿化', '指示', 'alter', 'geochem', 'anom']


def trinity_roles_default(layer_names: List[str]) -> Dict[str, str]:
    """按图层名关键词启发式分配三位一体角色。"""
    roles: Dict[str, str] = {}
    for name in layer_names:
        n = name.lower()
        if any(h.lower() in n for h in _BODY_HINTS):
            roles[name] = GEOLOGICAL_BODY
        elif any(h.lower() in n for h in _PLANE_HINTS):
            roles[name] = STRUCTURAL_PLANE
        else:
            roles[name] = MINERALIZATION_MARKER
    return roles


def categorize_evidence(layers: Dict[str, np.ndarray],
                        roles: Dict[str, str]) -> Dict[str, List[str]]:
    """把证据层名按角色分组。"""
    out = {k: [] for k in ROLE_KEYS}
    for name in layers:
        role = roles.get(name, MINERALIZATION_MARKER)
        out.setdefault(role, []).append(name)
    return out


def validate_trinity_roles(layer_names: List[str],
                           roles: Dict[str, str]) -> List[str]:
    """返回尚未分配角色的证据层名（空列表表示全部已分配）。"""
    return [n for n in layer_names if n not in roles]


def _norm(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    lo, hi = np.nanmin(a), np.nanmax(a)
    if not np.isfinite(hi - lo) or hi - lo < 1e-12:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def weighted_trinity_map(layers: Dict[str, np.ndarray],
                         roles: Dict[str, str],
                         layer_weights: Optional[Dict[str, float]] = None,
                         category_weights: Optional[Dict[str, float]] = None
                         ) -> Dict:
    """
    生成三位一体综合有利度图。

    返回 dict:
        trinity_map: 综合有利度图 [0,1]
        category_maps: {role: 类内综合图 [0,1]}
        categorized: {role: [层名]}
        info: 统计信息
    """
    layer_weights = layer_weights or {}
    cat_w = dict(DEFAULT_CATEGORY_WEIGHTS)
    if category_weights:
        cat_w.update({k: v for k, v in category_weights.items() if k in ROLE_KEYS})

    categorized = categorize_evidence(layers, roles)
    category_maps = {}
    for role in ROLE_KEYS:
        names = categorized.get(role, [])
        if not names:
            continue
        weighted = []
        wsum = 0.0
        for nm in names:
            arr = layers[nm]
            w = float(layer_weights.get(nm, 1.0))
            weighted.append(_norm(arr) * w)
            wsum += w
        if wsum <= 0:
            catmap = np.mean([_norm(layers[nm]) for nm in names], axis=0)
        else:
            catmap = np.sum(weighted, axis=0) / wsum
        category_maps[role] = np.clip(catmap, 0.0, 1.0)

    total_w = sum(cat_w.get(r, 0.0) for r in category_maps)
    if total_w <= 0 or not category_maps:
        trinity_map = np.zeros_like(next(iter(layers.values())), dtype=np.float64)
    else:
        acc = None
        for r, m in category_maps.items():
            cw = cat_w.get(r, 0.0) / total_w
            acc = m * cw if acc is None else acc + m * cw
        trinity_map = np.clip(acc, 0.0, 1.0)

    info = {
        'n_layers': len(layers),
        'n_body': len(categorized.get(GEOLOGICAL_BODY, [])),
        'n_plane': len(categorized.get(STRUCTURAL_PLANE, [])),
        'n_marker': len(categorized.get(MINERALIZATION_MARKER, [])),
        'category_weights': {r: cat_w.get(r, 0.0) for r in ROLE_KEYS},
    }
    return {
        'trinity_map': trinity_map,
        'category_maps': category_maps,
        'categorized': categorized,
        'info': info,
    }


def plot_trinity(result: Dict, grid=None, deposit_points=None,
                 title: str = '三位一体综合有利度图'):
    """绘制 2×2：综合图 + 三类图。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .evaluation import _set_chinese_font
    _set_chinese_font()

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ax0 = axes[0, 0]
    im = ax0.imshow(result['trinity_map'], cmap='jet')
    ax0.set_title(title)
    fig.colorbar(im, ax=ax0, fraction=0.046)
    if deposit_points is not None and len(deposit_points):
        xs = [p[0] for p in deposit_points]
        ys = [p[1] for p in deposit_points]
        ax0.plot(xs, ys, 'r*', markersize=10)

    cats = result.get('category_maps', {})
    slots = [(0, 1), (1, 0), (1, 1)]
    for role, (i, j) in zip(ROLE_KEYS, slots):
        ax = axes[i, j]
        if role in cats:
            ax.imshow(cats[role], cmap='viridis')
            ax.set_title(ROLE_LABELS.get(role, role))
        else:
            ax.text(0.5, 0.5, f"{ROLE_LABELS.get(role, role)}\n（无证据层）",
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    return fig
