# -*- coding: utf-8 -*-
"""
模型可解释性：SHAP 分析。

支持 TreeExplainer、KernelExplainer、LinearExplainer，
可根据模型类型自动选择最合适的解释器。
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger('rs_geology')


def _import_shap():
    try:
        import shap
        return shap
    except ImportError:
        raise ImportError("需要安装 shap: pip install shap")


def _is_tree_model(model) -> bool:
    """判断模型是否为树模型（可用 TreeExplainer）。"""
    tree_modules = (
        'sklearn.ensemble._forest',
        'sklearn.ensemble._gb',
        'xgboost.sklearn',
        'lightgbm.sklearn',
    )
    module = getattr(model, '__module__', '')
    return any(module.startswith(m) for m in tree_modules)


def _is_linear_model(model) -> bool:
    """判断模型是否为线性模型（可用 LinearExplainer）。"""
    linear_modules = (
        'sklearn.linear_model',
        'sklearn.svm',
    )
    module = getattr(model, '__module__', '')
    return any(module.startswith(m) for m in linear_modules)


def shap_explain(model, X_train: np.ndarray, X_test: np.ndarray,
                 feature_cols: List[str], background_samples: int = 100,
                 explainer_type: Optional[str] = None) -> Dict:
    """
    用 SHAP 解释模型。

    参数:
        model: 训练好的模型
        X_train: 训练集特征，用于构建背景分布
        X_test: 测试集特征，用于计算 SHAP 值
        feature_cols: 特征名称
        background_samples: 背景样本数（KernelExplainer 用）
        explainer_type: 强制指定解释器类型，可选 'tree'/'kernel'/'linear'/'auto'

    返回:
        包含 shap_values、expected_value、feature_cols、X_test、summary 的字典。
    """
    shap = _import_shap()

    if explainer_type is None or explainer_type == 'auto':
        if _is_tree_model(model):
            explainer_type = 'tree'
        elif _is_linear_model(model):
            explainer_type = 'linear'
        else:
            explainer_type = 'kernel'

    logger.info(f"使用 SHAP {explainer_type} explainer")

    if explainer_type == 'tree':
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    elif explainer_type == 'linear':
        # 线性模型需要背景数据作为期望值参考
        background = shap.sample(X_train, min(background_samples, len(X_train)))
        explainer = shap.LinearExplainer(model, background)
        shap_values = explainer.shap_values(X_test)
    else:
        background = shap.sample(X_train, min(background_samples, len(X_train)))
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test, nsamples=min(100, len(background)))

    # 二分类时可能返回 list，取正类
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    summary = dict(zip(feature_cols, mean_abs_shap))

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)) and len(np.atleast_1d(expected)) > 1:
        expected = float(np.atleast_1d(expected)[1])
    else:
        expected = float(expected)

    return {
        'shap_values': shap_values,
        'expected_value': expected,
        'feature_cols': feature_cols,
        'X_test': X_test,
        'summary': summary,
        'explainer_type': explainer_type,
    }


def shap_summary_plot(shap_result: Dict, plot_type: str = 'bar',
                      max_display: int = 20, show: bool = False):
    """
    SHAP 摘要图（bar 或 beeswarm）。
    返回 matplotlib Figure 对象。
    """
    shap = _import_shap()
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, max(6, max_display * 0.4)))
    shap.summary_plot(
        shap_result['shap_values'],
        shap_result['X_test'],
        feature_names=shap_result['feature_cols'],
        max_display=max_display,
        show=show,
        plot_type=plot_type,
    )
    return fig


def shap_dependence_plot(shap_result: Dict, feature_name: str,
                         interaction_feature: Optional[str] = None,
                         show: bool = False):
    """
    SHAP 依赖图：展示单个特征取值对预测的影响。
    """
    shap = _import_shap()
    import matplotlib.pyplot as plt

    feature_cols = shap_result['feature_cols']
    if feature_name not in feature_cols:
        raise ValueError(f"特征 {feature_name} 不在 feature_cols 中")

    fig = plt.figure(figsize=(8, 5))
    interaction = None
    if interaction_feature and interaction_feature in feature_cols:
        interaction = interaction_feature

    shap.dependence_plot(
        feature_name,
        shap_result['shap_values'],
        shap_result['X_test'],
        feature_names=feature_cols,
        interaction_index=interaction,
        show=show,
    )
    return fig


def shap_force_plot(shap_result: Dict, index: int = 0, show: bool = False):
    """
    SHAP 力图（单个样本）。
    返回 matplotlib Figure 对象。
    """
    shap = _import_shap()
    import matplotlib.pyplot as plt

    shap_values = shap_result['shap_values']
    X_test = shap_result['X_test']
    feature_cols = shap_result['feature_cols']
    expected = shap_result['expected_value']

    fig = plt.figure(figsize=(12, 4))
    shap.force_plot(
        float(expected),
        shap_values[index],
        X_test[index],
        feature_names=feature_cols,
        matplotlib=True,
        show=show,
    )
    return fig


def partial_dependence(model, X: np.ndarray, feature_cols: List[str],
                       feature_name: str, n_grid: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算单个特征的部分依赖（PDP）。
    返回 (grid_values, predictions)。
    """
    if feature_name not in feature_cols:
        raise ValueError(f"特征 {feature_name} 不在 feature_cols 中")

    idx = feature_cols.index(feature_name)
    x_min, x_max = np.nanpercentile(X[:, idx], [5, 95])
    grid = np.linspace(x_min, x_max, n_grid)

    preds = []
    X_modified = X.copy()
    for val in grid:
        X_modified[:, idx] = val
        proba = model.predict_proba(X_modified)
        preds.append(proba[:, 1].mean())

    return grid.astype(np.float32), np.array(preds, dtype=np.float32)


def partial_dependence_2d(model, X: np.ndarray, feature_cols: List[str],
                          feature_x: str, feature_y: str,
                          n_grid: int = 20) -> Dict:
    """
    计算两个特征的交互部分依赖。
    返回 {'grid_x', 'grid_y', 'values'}。
    """
    ix = feature_cols.index(feature_x)
    iy = feature_cols.index(feature_y)
    x_min, x_max = np.nanpercentile(X[:, ix], [5, 95])
    y_min, y_max = np.nanpercentile(X[:, iy], [5, 95])
    grid_x = np.linspace(x_min, x_max, n_grid)
    grid_y = np.linspace(y_min, y_max, n_grid)

    X_modified = X.copy()
    values = np.zeros((n_grid, n_grid), dtype=np.float32)
    for i, vx in enumerate(grid_x):
        for j, vy in enumerate(grid_y):
            X_modified[:, ix] = vx
            X_modified[:, iy] = vy
            proba = model.predict_proba(X_modified)
            values[i, j] = proba[:, 1].mean()

    return {
        'grid_x': grid_x.astype(np.float32),
        'grid_y': grid_y.astype(np.float32),
        'values': values,
    }
