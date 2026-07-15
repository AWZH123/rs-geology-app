# -*- coding: utf-8 -*-
"""
成矿预测超参数调优

支持三种策略：
- grid: GridSearchCV 网格搜索
- random: RandomizedSearchCV 随机搜索
- optuna: Optuna 贝叶斯优化

同时支持普通 K-Fold 和空间交叉验证（基于坐标聚类）。
"""

import numpy as np
import pandas as pd
import logging
from typing import Any, Dict, List, Optional, Tuple

from sklearn.model_selection import (
    BaseCrossValidator, GridSearchCV, RandomizedSearchCV, StratifiedKFold
)
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from .model_registry import create_estimator, get_model_spec, get_search_space

logger = logging.getLogger('rs_geology')


SCALER_MAP = {
    'standard': StandardScaler,
    'minmax': MinMaxScaler,
    'robust': RobustScaler,
}


class SpatialKFold(BaseCrossValidator):
    """
    基于坐标 K-Means 聚类的空间交叉验证分割器。
    每次留一簇作为测试集，避免空间自相关泄漏。
    """

    def __init__(self, coords: np.ndarray, n_splits: int = 5, random_state: int = 42):
        self.coords = np.asarray(coords)
        self.n_splits = n_splits
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        from sklearn.cluster import KMeans
        n_splits = min(self.n_splits, len(self.coords))
        kmeans = KMeans(n_clusters=n_splits, random_state=self.random_state, n_init='auto')
        clusters = kmeans.fit_predict(self.coords)
        for test_cluster in range(n_splits):
            test_mask = clusters == test_cluster
            train_mask = ~test_mask
            yield np.where(train_mask)[0], np.where(test_mask)[0]


def _make_pipeline(model_key: str, use_smote: bool, scaler_name: Optional[str]):
    """构造包含缩放、过采样、分类器的 Pipeline。"""
    steps = []

    if scaler_name:
        scaler_cls = SCALER_MAP.get(scaler_name)
        if scaler_cls is None:
            raise ValueError(f"不支持的缩放器: {scaler_name}")
        steps.append(('scaler', scaler_cls()))

    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            steps.append(('smote', SMOTE(random_state=42, k_neighbors=5)))
        except ImportError:
            raise ImportError("SMOTE 需要 imbalanced-learn: pip install imbalanced-learn")

    # 占位符，会在搜索时替换
    steps.append(('model', create_estimator(model_key)))
    return SklearnPipeline(steps)


def _build_param_distributions(search_space: Dict[str, Any]) -> Dict[str, Any]:
    """
    把注册表中的搜索空间转换为 sklearn 的 param_distributions。
    值是列表（离散）或元组（连续范围）。
    """
    from scipy.stats import uniform, randint, loguniform
    distributions = {}
    for name, space in search_space.items():
        if isinstance(space, list):
            distributions[f'model__{name}'] = space
        elif isinstance(space, tuple) and len(space) == 2:
            low, high = space
            if isinstance(low, int) and isinstance(high, int):
                distributions[f'model__{name}'] = randint(low, high + 1)
            else:
                # 对 float 参数使用对数均匀分布，覆盖更合理的范围
                if low > 0 and high > 0 and high / low > 10:
                    distributions[f'model__{name}'] = loguniform(low, high)
                else:
                    distributions[f'model__{name}'] = uniform(low, high - low)
        else:
            logger.warning(f"参数 {name} 的搜索空间格式未识别: {space}")
    return distributions


def _build_param_grid(search_space: Dict[str, Any]) -> Dict[str, List[Any]]:
    """把搜索空间转换为 GridSearchCV 的 param_grid。"""
    grid = {}
    for name, space in search_space.items():
        if isinstance(space, list):
            grid[f'model__{name}'] = space
        elif isinstance(space, tuple) and len(space) == 2:
            low, high = space
            if isinstance(low, int) and isinstance(high, int):
                # int 参数取 3 个等距点
                grid[f'model__{name}'] = np.linspace(low, high, min(3, high - low + 1), dtype=int).tolist()
            else:
                # float 参数取 3 个对数或线性点
                if low > 0 and high > 0 and high / low > 10:
                    grid[f'model__{name}'] = np.geomspace(low, high, 3).tolist()
                else:
                    grid[f'model__{name}'] = np.linspace(low, high, 3).tolist()
        else:
            logger.warning(f"参数 {name} 的搜索空间格式未识别: {space}")
    return grid


def tune_with_sklearn(df: pd.DataFrame,
                      feature_cols: List[str],
                      label_col: str,
                      model_key: str,
                      strategy: str = 'random',
                      n_iter: int = 50,
                      cv: int = 5,
                      scoring: str = 'roc_auc',
                      use_smote: bool = False,
                      scaler: Optional[str] = None,
                      coords_cols: Optional[List[str]] = None,
                      spatial_cv: bool = False,
                      random_state: int = 42,
                      n_jobs: int = -1) -> Dict[str, Any]:
    """
    使用 sklearn 的 GridSearchCV 或 RandomizedSearchCV 调参。

    参数:
        strategy: 'grid' 或 'random'
        n_iter: random 策略时的采样次数
        cv: 折数
        scoring: 评估指标
        use_smote: 是否在 Pipeline 中加入 SMOTE
        scaler: 缩放方法
        coords_cols: 空间 CV 所需的坐标列
        spatial_cv: 是否使用空间 CV
        random_state: 随机种子
        n_jobs: 并行数
    """
    from .prospectivity import _prepare_data

    X, y, coords = _prepare_data(df, feature_cols, label_col, coords_cols)
    search_space = get_search_space(model_key)
    if not search_space:
        raise ValueError(f"模型 {model_key} 没有可调的参数")

    pipeline = _make_pipeline(model_key, use_smote, scaler)

    if spatial_cv and coords is not None:
        cv_splitter = SpatialKFold(coords, n_splits=cv, random_state=random_state)
    else:
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    if strategy == 'grid':
        param_grid = _build_param_grid(search_space)
        search = GridSearchCV(
            pipeline, param_grid,
            scoring=scoring, cv=cv_splitter,
            n_jobs=n_jobs, verbose=1, return_train_score=True
        )
    elif strategy == 'random':
        param_distributions = _build_param_distributions(search_space)
        search = RandomizedSearchCV(
            pipeline, param_distributions,
            n_iter=n_iter, scoring=scoring, cv=cv_splitter,
            random_state=random_state, n_jobs=n_jobs, verbose=1, return_train_score=True
        )
    else:
        raise ValueError(f"不支持的 sklearn 调参策略: {strategy}")

    search.fit(X, y)

    # 清理前缀，返回模型真实参数名
    best_params = {k.replace('model__', ''): v for k, v in search.best_params_.items()}

    return {
        'best_params': best_params,
        'best_score': search.best_score_,
        'best_model': search.best_estimator_,
        'cv_results': pd.DataFrame(search.cv_results_),
        'scaler': scaler,
        'strategy': strategy,
        'model_key': model_key,
    }


def tune_with_optuna(df: pd.DataFrame,
                     feature_cols: List[str],
                     label_col: str,
                     model_key: str,
                     n_trials: int = 50,
                     cv: int = 5,
                     scoring: str = 'roc_auc',
                     use_smote: bool = False,
                     scaler: Optional[str] = None,
                     coords_cols: Optional[List[str]] = None,
                     spatial_cv: bool = False,
                     random_state: int = 42,
                     timeout: Optional[int] = None,
                     direction: str = 'maximize') -> Dict[str, Any]:
    """
    使用 Optuna 进行贝叶斯优化调参。

    参数:
        n_trials: 优化轮数
        timeout: 最大运行秒数，None 表示不限制
        direction: 'maximize' 或 'minimize'
    """
    try:
        import optuna
    except ImportError:
        raise ImportError("Optuna 未安装: pip install optuna")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from sklearn.model_selection import cross_val_score
    from .prospectivity import _prepare_data

    X, y, coords = _prepare_data(df, feature_cols, label_col, coords_cols)
    spec = get_model_spec(model_key)
    search_space = get_search_space(model_key)

    if spatial_cv and coords is not None:
        cv_splitter = SpatialKFold(coords, n_splits=cv, random_state=random_state)
    else:
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    def objective(trial):
        params = {}
        for name, space in search_space.items():
            param_spec = spec.get_param(name)
            if isinstance(space, list):
                params[name] = trial.suggest_categorical(name, space)
            elif isinstance(space, tuple) and len(space) == 2:
                low, high = space
                if isinstance(low, int) and isinstance(high, int):
                    params[name] = trial.suggest_int(name, low, high)
                else:
                    # 对于学习率这类参数使用 log 尺度
                    if low > 0 and high > 0 and high / low > 10:
                        params[name] = trial.suggest_float(name, low, high, log=True)
                    else:
                        params[name] = trial.suggest_float(name, low, high)

        pipeline = _make_pipeline(model_key, use_smote, scaler)
        pipeline.set_params(model=create_estimator(model_key, params, random_state=random_state))
        scores = cross_val_score(pipeline, X, y, cv=cv_splitter, scoring=scoring, n_jobs=1)
        return float(np.mean(scores))

    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best_params = study.best_params
    best_model = _make_pipeline(model_key, use_smote, scaler)
    best_model.set_params(model=create_estimator(model_key, best_params, random_state=random_state))
    best_model.fit(X, y)

    return {
        'best_params': best_params,
        'best_score': study.best_value,
        'best_model': best_model,
        'study': study,
        'scaler': scaler,
        'strategy': 'optuna',
        'model_key': model_key,
    }


def tune_prospectivity(df: pd.DataFrame,
                       feature_cols: List[str],
                       label_col: str,
                       model_key: str,
                       strategy: str = 'random',
                       n_iter: int = 50,
                       cv: int = 5,
                       scoring: str = 'roc_auc',
                       use_smote: bool = False,
                       scaler: Optional[str] = None,
                       coords_cols: Optional[List[str]] = None,
                       spatial_cv: bool = False,
                       random_state: int = 42,
                       n_jobs: int = -1,
                       timeout: Optional[int] = None) -> Dict[str, Any]:
    """
    统一的超参数调优入口。

    参数:
        strategy: 'grid' / 'random' / 'optuna'
        n_iter: random 采样次数或 optuna trials 数
        cv: 交叉验证折数
        scoring: 评估指标，默认 roc_auc
        timeout: 仅对 optuna 有效，最大秒数
    """
    if strategy in ('grid', 'random'):
        return tune_with_sklearn(
            df, feature_cols, label_col, model_key,
            strategy=strategy, n_iter=n_iter, cv=cv, scoring=scoring,
            use_smote=use_smote, scaler=scaler,
            coords_cols=coords_cols, spatial_cv=spatial_cv,
            random_state=random_state, n_jobs=n_jobs
        )
    elif strategy == 'optuna':
        return tune_with_optuna(
            df, feature_cols, label_col, model_key,
            n_trials=n_iter, cv=cv, scoring=scoring,
            use_smote=use_smote, scaler=scaler,
            coords_cols=coords_cols, spatial_cv=spatial_cv,
            random_state=random_state, timeout=timeout
        )
    else:
        raise ValueError(f"不支持的调参策略: {strategy}，可选 grid/random/optuna")
