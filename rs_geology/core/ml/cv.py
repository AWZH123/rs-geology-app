# -*- coding: utf-8 -*-
"""
KMeans 空间交叉验证
====================
量化「空间自相关导致的性能高估（泄漏）」这一成矿预测中的关键方法学问题。

核心思路：
- 把样本按坐标做 K-Means 聚类，每次留一簇作为测试集（SpatialKFold），
  强制训练集与测试集在空间上互不相邻，避免近邻样本同时出现在训练/测试集。
- 对比「空间 CV」与「随机 K-Fold CV」的 ROC-AUC（或指定 scoring）：
  随机划分的 AUC 显著高于空间划分，即说明随机划分高估了模型泛化能力
  （空间自相关泄漏）。这一对比是成矿预测论文里常见、且易出创新点的论证。

纯函数，不依赖 GUI；图件由调用方以 base64 或 Figure 形式使用。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from .tuning import SpatialKFold
from .prospectivity import _prepare_data
from .model_registry import create_estimator

SCALER_MAP = {
    'standard': StandardScaler,
    'minmax': MinMaxScaler,
    'robust': RobustScaler,
}


def _build_cv_pipeline(model_key: str, use_smote: bool, scaler_name: Optional[str]) -> Pipeline:
    """构造含缩放、过采样、分类器的 Pipeline（与 tune_with_sklearn 一致）。"""
    steps = []
    if scaler_name:
        cls = SCALER_MAP.get(scaler_name)
        if cls is None:
            raise ValueError(f"不支持的缩放器: {scaler_name}")
        steps.append(('scaler', cls()))
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            steps.append(('smote', SMOTE(random_state=42, k_neighbors=5)))
        except ImportError:
            raise ImportError("SMOTE 需要 imbalanced-learn: pip install imbalanced-learn")
    steps.append(('model', create_estimator(model_key)))
    return Pipeline(steps)


def run_spatial_cv(df,
                   feature_cols: List[str],
                   label_col: str,
                   model_key: str = 'random_forest',
                   coords_cols: Optional[List[str]] = None,
                   cv: int = 5,
                   scoring: str = 'roc_auc',
                   use_smote: bool = False,
                   scaler: Optional[str] = None,
                   random_state: int = 42,
                   n_jobs: int = 1) -> Dict:
    """
    运行 KMeans 空间交叉验证，并对比随机 K-Fold 交叉验证。

    参数:
        df: 含特征、标签、坐标列的 DataFrame
        feature_cols: 特征列名
        label_col: 标签列名
        model_key: 模型注册表 key
        coords_cols: 坐标列名（空间 CV 必需）
        cv: 折数（= KMeans 簇数）
        scoring: 评估指标，默认 'roc_auc'
        use_smote / scaler: 与训练保持一致
        random_state: 随机种子

    返回:
        {
          'model_key', 'cv', 'scoring',
          'spatial': {'scores': [...], 'mean', 'std'},
          'random':   {'scores': [...], 'mean', 'std'},
          'leakage_ratio': 随机均值 / 空间均值,
          'coords': (N,2), 'clusters': (N,)  # 供可视化
        }
    """
    X, y, coords = _prepare_data(df, feature_cols, label_col, coords_cols)
    if coords is None:
        raise ValueError("空间交叉验证需要坐标列（coords_cols），请在坐标列中选择经纬度/坐标列")

    n_splits = min(cv, len(coords))
    pipeline = _build_cv_pipeline(model_key, use_smote, scaler)

    spatial_scores = cross_val_score(
        pipeline, X, y,
        cv=SpatialKFold(coords, n_splits, random_state),
        scoring=scoring, n_jobs=n_jobs)
    random_scores = cross_val_score(
        pipeline, X, y,
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state),
        scoring=scoring, n_jobs=n_jobs)

    from sklearn.cluster import KMeans
    clusters = KMeans(n_clusters=n_splits, random_state=random_state, n_init='auto').fit_predict(coords)

    spatial_mean = float(np.mean(spatial_scores))
    random_mean = float(np.mean(random_scores))
    return {
        'model_key': model_key,
        'cv': n_splits,
        'scoring': scoring,
        'spatial': {
            'scores': spatial_scores.tolist(),
            'mean': spatial_mean,
            'std': float(np.std(spatial_scores)),
        },
        'random': {
            'scores': random_scores.tolist(),
            'mean': random_mean,
            'std': float(np.std(random_scores)),
        },
        'leakage_ratio': float(random_mean / spatial_mean) if spatial_mean != 0 else float('nan'),
        'coords': coords,
        'clusters': clusters,
    }


def plot_spatial_cv(result: Dict, title: str = '空间 vs 随机 交叉验证') -> plt.Figure:
    """绘制空间 CV 与随机 CV 的逐折 AUC 对比柱状图。"""
    from .evaluation import _set_chinese_font
    _set_chinese_font()
    spatial = result['spatial']['scores']
    random = result['random']['scores']
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(spatial))
    w = 0.38
    ax.bar(x - w / 2, spatial, w,
           label=f"空间 CV ({result['spatial']['mean']:.3f}±{result['spatial']['std']:.3f})",
           color='#c0392b')
    ax.bar(x + w / 2, random, w,
           label=f"随机 CV ({result['random']['mean']:.3f}±{result['random']['std']:.3f})",
           color='#2980b9')
    ax.set_xlabel('折 (Fold)')
    ax.set_ylabel(result['scoring'])
    ax.set_xticks(x)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    return fig
