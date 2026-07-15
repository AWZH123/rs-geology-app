# -*- coding: utf-8 -*-
"""
成矿预测机器学习

- 统一接口支持多种分类模型（通过 model_registry）
- 可选特征缩放、SMOTE 过采样、空间交叉验证
- 返回成矿有利度概率图
"""

import numpy as np
import pandas as pd
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from .model_registry import create_estimator, get_model_spec

logger = logging.getLogger('rs_geology')


SCALERS = {
    'standard': 'sklearn.preprocessing.StandardScaler',
    'minmax': 'sklearn.preprocessing.MinMaxScaler',
    'robust': 'sklearn.preprocessing.RobustScaler',
}


def _get_scaler(name: Optional[str]):
    """根据名称构造缩放器，None 表示不缩放。"""
    if name is None:
        return None
    path = SCALERS.get(name)
    if path is None:
        raise ValueError(f"不支持的缩放器: {name}，可选: {list(SCALERS.keys())}")
    module_name, class_name = path.rsplit('.', 1)
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)()


def _apply_smote(X_train: np.ndarray, y_train: np.ndarray,
                 random_state: int = 42, k_neighbors: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    对训练集应用 SMOTE 过采样。
    若某个类别样本数不足 k_neighbors，则自动降低 k_neighbors。
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError("SMOTE 需要 imbalanced-learn: pip install imbalanced-learn")

    unique, counts = np.unique(y_train, return_counts=True)
    min_count = int(counts.min())
    effective_k = min(k_neighbors, min_count - 1)
    if effective_k < 1:
        logger.warning("样本数过少，无法应用 SMOTE")
        return X_train, y_train

    smote = SMOTE(random_state=random_state, k_neighbors=effective_k)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(f"SMOTE 过采样后训练样本数: {len(y_res)} (原 {len(y_train)})")
    return X_res, y_res


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                     y_prob: np.ndarray, average: str = 'binary') -> Dict:
    """计算全面的分类评估指标。"""
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, cohen_kappa_score,
        balanced_accuracy_score, matthews_corrcoef, confusion_matrix,
        roc_curve, precision_recall_curve,
    )

    unique = np.unique(y_true)
    binary = len(unique) == 2

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0, average=average),
        'recall': recall_score(y_true, y_pred, zero_division=0, average=average),
        'f1': f1_score(y_true, y_pred, zero_division=0, average=average),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'cohen_kappa': cohen_kappa_score(y_true, y_pred),
        'matthews_corrcoef': matthews_corrcoef(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }

    if binary and y_prob is not None and len(y_prob) == len(y_true):
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        metrics['pr_auc'] = average_precision_score(y_true, y_prob)
        metrics['roc_curve'] = roc_curve(y_true, y_prob)
        metrics['pr_curve'] = precision_recall_curve(y_true, y_prob)
    else:
        metrics['roc_auc'] = np.nan
        metrics['pr_auc'] = np.nan
        metrics['roc_curve'] = None
        metrics['pr_curve'] = None

    return metrics


def _safe_n_jobs(requested):
    """在后台线程中避免 OpenMP/BLAS 多线程冲突，强制单线程。"""
    if requested is not None:
        return requested
    if threading.current_thread() is not threading.main_thread():
        return 1
    return -1


def spatial_train_test_split(X: np.ndarray, y: np.ndarray,
                             coords: np.ndarray,
                             test_size: float = 0.2,
                             random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    空间划分训练/测试集，避免空间自相关泄漏。
    按坐标进行 K-Means 聚类，然后按簇划分。
    """
    from sklearn.cluster import KMeans
    n_samples = len(X)
    n_clusters = max(2, int(1 / test_size))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    clusters = kmeans.fit_predict(coords)

    rng = np.random.default_rng(random_state)
    test_clusters = set(rng.choice(n_clusters, size=max(1, int(n_clusters * test_size)), replace=False))
    test_mask = np.array([c in test_clusters for c in clusters])
    train_mask = ~test_mask
    return X[train_mask], X[test_mask], y[train_mask], y[test_mask]


def _prepare_data(df: pd.DataFrame,
                  feature_cols: List[str],
                  label_col: str,
                  coords_cols: Optional[List[str]] = None):
    cols = feature_cols + [label_col]
    if coords_cols:
        cols = cols + coords_cols
    sub = df[cols].apply(pd.to_numeric, errors='coerce').dropna()
    if sub.empty:
        raise ValueError("特征或标签列均为缺失值，去除缺失值后无有效样本")
    if len(sub) < 2:
        raise ValueError(f"有效样本数 {len(sub)} 不足，无法划分训练/测试集")
    X = sub[feature_cols].values
    y = sub[label_col].values
    coords = None
    if coords_cols:
        coords = sub[coords_cols].values
    return X, y, coords


def train_prospectivity(df: pd.DataFrame,
                        feature_cols: List[str],
                        label_col: str,
                        model_key: str = 'random_forest',
                        model_params: Optional[Dict[str, Any]] = None,
                        coords_cols: Optional[List[str]] = None,
                        test_size: float = 0.2,
                        spatial_cv: bool = True,
                        use_smote: bool = False,
                        smote_k_neighbors: int = 5,
                        scaler: Optional[str] = None,
                        random_state: int = 42) -> Dict:
    """
    统一的成矿预测训练接口。

    参数:
        df: 包含特征和标签的 DataFrame
        feature_cols: 特征列名
        label_col: 标签列名
        model_key: 模型注册表中的 key
        model_params: 模型特定参数字典
        coords_cols: 坐标列名，用于空间交叉验证
        test_size: 测试集比例
        spatial_cv: 是否使用空间划分
        use_smote: 是否对训练集过采样
        smote_k_neighbors: SMOTE 近邻数
        scaler: 特征缩放方法，可选 'standard'/'minmax'/'robust'/None
        random_state: 随机种子

    返回:
        包含 model, model_name, X_train, X_test, y_train, y_test,
        y_pred, y_prob, feature_importance, metrics, scaler 的字典。
    """
    model_params = model_params or {}
    spec = get_model_spec(model_key)

    X, y, coords = _prepare_data(df, feature_cols, label_col, coords_cols)

    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        raise ValueError(f"标签只有单一类别 {unique_labels[0]}，无法训练分类模型")

    # 划分训练/测试集
    if spatial_cv and coords is not None:
        X_train, X_test, y_train, y_test = spatial_train_test_split(X, y, coords, test_size, random_state)
    else:
        from sklearn.model_selection import train_test_split
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y)
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state)

    # SMOTE 过采样
    if use_smote:
        X_train, y_train = _apply_smote(X_train, y_train, random_state, smote_k_neighbors)

    # 特征缩放
    scaler_obj = None
    if scaler and spec.needs_scaled:
        scaler_obj = _get_scaler(scaler)
        X_train = scaler_obj.fit_transform(X_train)
        X_test = scaler_obj.transform(X_test)

    # 创建并训练模型
    model = create_estimator(model_key, model_params, random_state=random_state)
    if hasattr(model, 'n_jobs'):
        model.n_jobs = _safe_n_jobs(model.n_jobs)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test) if spec.supports_proba else None
    y_prob = proba[:, 1] if proba is not None and proba.shape[1] > 1 else np.zeros(len(X_test), dtype=np.float32)

    metrics = _compute_metrics(y_test, y_pred, y_prob)

    # 特征重要性
    importance = {}
    if hasattr(model, 'feature_importances_'):
        importance = dict(zip(feature_cols, model.feature_importances_))
    elif hasattr(model, 'coef_'):
        # 线性模型使用系数绝对值
        coef = np.abs(model.coef_)
        if coef.ndim > 1:
            coef = coef.ravel()
        importance = dict(zip(feature_cols, coef))

    return {
        'model': model,
        'model_name': spec.name,
        'model_key': model_key,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'y_pred': y_pred, 'y_prob': y_prob,
        'feature_importance': importance,
        'metrics': metrics,
        'scaler': scaler_obj,
        'feature_cols': feature_cols,
    }


def random_forest_prospectivity(df: pd.DataFrame,
                                feature_cols: List[str],
                                label_col: str,
                                coords_cols: Optional[List[str]] = None,
                                test_size: float = 0.2,
                                spatial_cv: bool = True,
                                class_weight: str = 'balanced',
                                n_estimators: int = 200,
                                max_depth: Optional[int] = None,
                                use_smote: bool = False,
                                smote_k_neighbors: int = 5,
                                random_state: int = 42) -> Dict:
    """保留旧版 RandomForest 接口，向后兼容。"""
    params = {'n_estimators': n_estimators, 'class_weight': class_weight}
    if max_depth is not None:
        params['max_depth'] = max_depth
    return train_prospectivity(
        df, feature_cols, label_col,
        model_key='random_forest',
        model_params=params,
        coords_cols=coords_cols,
        test_size=test_size,
        spatial_cv=spatial_cv,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
        random_state=random_state,
    )


def xgboost_prospectivity(df: pd.DataFrame,
                          feature_cols: List[str],
                          label_col: str,
                          coords_cols: Optional[List[str]] = None,
                          test_size: float = 0.2,
                          spatial_cv: bool = True,
                          scale_pos_weight: Optional[float] = None,
                          max_depth: int = 6,
                          n_estimators: int = 200,
                          use_smote: bool = False,
                          smote_k_neighbors: int = 5,
                          random_state: int = 42) -> Dict:
    """保留旧版 XGBoost 接口，向后兼容。"""
    params = {'n_estimators': n_estimators, 'max_depth': max_depth}
    if scale_pos_weight is not None:
        params['scale_pos_weight'] = scale_pos_weight
    return train_prospectivity(
        df, feature_cols, label_col,
        model_key='xgboost',
        model_params=params,
        coords_cols=coords_cols,
        test_size=test_size,
        spatial_cv=spatial_cv,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
        random_state=random_state,
    )


def prospectivity_map(model, feature_stack: np.ndarray,
                      nodata_mask: Optional[np.ndarray] = None,
                      scaler=None) -> np.ndarray:
    """
    用训练好的模型预测整个研究区，返回成矿有利度概率图。

    feature_stack: (H*W, n_features) 或 (H, W, n_features)
    scaler: 训练时使用的缩放器，预测前会对特征做同样变换
    """
    def _predict_flat(flat: np.ndarray, out: np.ndarray):
        chunk_size = 1024 * 1024
        for i in range(0, flat.shape[0], chunk_size):
            chunk = flat[i:i + chunk_size]
            valid = np.all(np.isfinite(chunk), axis=1)
            if nodata_mask is not None:
                valid &= ~nodata_mask.ravel()[i:i + chunk_size]
            if valid.any():
                x = chunk[valid]
                if scaler is not None:
                    x = scaler.transform(x)
                out[i:i + chunk_size][valid] = model.predict_proba(x)[:, 1]

    if feature_stack.ndim == 3:
        h, w, n = feature_stack.shape
        probs = np.full((h, w), np.nan, dtype=np.float32)
        from ..preprocessing.block import block_windows
        for r0, r1, c0, c1 in block_windows((h, w), block_size=1024):
            block = feature_stack[r0:r1, c0:c1, :]
            block_flat = block.reshape(-1, n)
            valid = np.all(np.isfinite(block_flat), axis=1)
            if nodata_mask is not None:
                valid &= ~nodata_mask[r0:r1, c0:c1].ravel()
            if valid.any():
                x = block_flat[valid]
                if scaler is not None:
                    x = scaler.transform(x)
                block_probs = model.predict_proba(x)[:, 1]
                block_result = probs[r0:r1, c0:c1].ravel()
                block_result[valid] = block_probs
                probs[r0:r1, c0:c1] = block_result.reshape(r1 - r0, c1 - c0)
        return probs

    flat = feature_stack
    probs = np.full(flat.shape[0], np.nan, dtype=np.float32)
    _predict_flat(flat, probs)
    return probs
