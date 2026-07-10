# -*- coding: utf-8 -*-
"""
成矿预测机器学习
- 随机森林、XGBoost
- 空间交叉验证
- 成矿有利度图生成
"""

import numpy as np
import pandas as pd
import logging
import threading
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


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


def random_forest_prospectivity(df: pd.DataFrame,
                                feature_cols: List[str],
                                label_col: str,
                                coords_cols: Optional[List[str]] = None,
                                test_size: float = 0.2,
                                spatial_cv: bool = True,
                                class_weight: str = 'balanced',
                                n_estimators: int = 200,
                                max_depth: Optional[int] = None,
                                random_state: int = 42) -> Dict:
    """
    随机森林成矿预测模型。
    返回包含 model, X_train, X_test, y_train, y_test, y_pred, y_prob, feature_importance, metrics 的字典。
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

    X, y, coords = _prepare_data(df, feature_cols, label_col, coords_cols)

    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        raise ValueError(f"标签只有单一类别 {unique_labels[0]}，无法训练分类模型")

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

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=_safe_n_jobs(None),
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    y_prob = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(X_test), dtype=np.float32)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else np.nan,
        'roc_curve': roc_curve(y_test, y_prob) if len(np.unique(y_test)) > 1 else None,
    }

    importance = dict(zip(feature_cols, model.feature_importances_))

    return {
        'model': model,
        'model_name': 'RandomForest',
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'y_pred': y_pred, 'y_prob': y_prob,
        'feature_importance': importance,
        'metrics': metrics,
    }


def xgboost_prospectivity(df: pd.DataFrame,
                          feature_cols: List[str],
                          label_col: str,
                          coords_cols: Optional[List[str]] = None,
                          test_size: float = 0.2,
                          spatial_cv: bool = True,
                          scale_pos_weight: Optional[float] = None,
                          max_depth: int = 6,
                          n_estimators: int = 200,
                          random_state: int = 42) -> Dict:
    """XGBoost 成矿预测模型。"""
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("需要安装 xgboost: pip install xgboost")

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

    X, y, coords = _prepare_data(df, feature_cols, label_col, coords_cols)

    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        raise ValueError(f"标签只有单一类别 {unique_labels[0]}，无法训练分类模型")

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

    if scale_pos_weight is None:
        pos = y_train.sum()
        neg = len(y_train) - pos
        scale_pos_weight = neg / (pos + 1e-9)

    model = xgb.XGBClassifier(
        max_depth=max_depth,
        n_estimators=n_estimators,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=random_state,
        n_jobs=_safe_n_jobs(None),
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    y_prob = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(X_test), dtype=np.float32)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else np.nan,
        'roc_curve': roc_curve(y_test, y_prob) if len(np.unique(y_test)) > 1 else None,
    }

    importance = dict(zip(feature_cols, model.feature_importances_))

    return {
        'model': model,
        'model_name': 'XGBoost',
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'y_pred': y_pred, 'y_prob': y_prob,
        'feature_importance': importance,
        'metrics': metrics,
    }


def prospectivity_map(model, feature_stack: np.ndarray,
                      nodata_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    用训练好的模型预测整个研究区，返回成矿有利度概率图。
    feature_stack: (H*W, n_features) 或 (H, W, n_features)
    """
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
                block_probs = model.predict_proba(block_flat[valid])[:, 1]
                block_result = probs[r0:r1, c0:c1].ravel()
                block_result[valid] = block_probs
                probs[r0:r1, c0:c1] = block_result.reshape(r1 - r0, c1 - c0)
        return probs

    flat = feature_stack
    probs = np.full(flat.shape[0], np.nan, dtype=np.float32)
    chunk_size = 1024 * 1024
    for i in range(0, flat.shape[0], chunk_size):
        chunk = flat[i:i + chunk_size]
        valid = np.all(np.isfinite(chunk), axis=1)
        if nodata_mask is not None:
            valid &= ~nodata_mask.ravel()[i:i + chunk_size]
        if valid.any():
            probs[i:i + chunk_size][valid] = model.predict_proba(chunk[valid])[:, 1]
    return probs
