# -*- coding: utf-8 -*-
"""
成矿预测模型注册表

统一管理可选择的机器学习模型、默认参数、参数范围以及超参数搜索空间。
所有模型均遵循 scikit-learn 风格的 fit/predict/predict_proba 接口，
方便 GUI 和命令行统一调用。
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type, Union
import logging

logger = logging.getLogger('rs_geology')


@dataclass
class ParamSpec:
    """单个参数的定义。"""
    name: str
    dtype: str  # 'int', 'float', 'categorical', 'bool', 'str'
    default: Any
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    step: Optional[Union[int, float]] = None
    choices: Optional[List[Any]] = None
    description: str = ''
    tunable: bool = True  # 是否参与自动调参
    search_space: Optional[Any] = None  # 调参时的分布或离散取值


@dataclass
class ModelSpec:
    """模型元信息。"""
    key: str
    name: str
    estimator_class: Type
    params: List[ParamSpec]
    supports_proba: bool = True
    needs_scaled: bool = False  # 是否需要先对特征做标准化
    optional_package: Optional[str] = None  # 额外依赖包名，None 表示仅 sklearn

    def get_defaults(self) -> Dict[str, Any]:
        """返回 GUI 默认展示的参数字典。"""
        return {p.name: p.default for p in self.params}

    def get_param(self, name: str) -> Optional[ParamSpec]:
        for p in self.params:
            if p.name == name:
                return p
        return None

    def get_search_space(self) -> Dict[str, Any]:
        """返回用于 RandomizedSearch/Optuna 的搜索空间。"""
        space = {}
        for p in self.params:
            if not p.tunable:
                continue
            if p.search_space is not None:
                space[p.name] = p.search_space
            elif p.dtype == 'categorical':
                space[p.name] = p.choices
            elif p.dtype == 'int':
                space[p.name] = (int(p.min_value), int(p.max_value))
            elif p.dtype == 'float':
                space[p.name] = (float(p.min_value), float(p.max_value))
            elif p.dtype == 'bool':
                space[p.name] = [True, False]
        return space


# ---------- 参数规范 ----------
_RF_PARAMS = [
    ParamSpec('n_estimators', 'int', 200, 50, 1000, 50,
              description='决策树数量', search_space=(50, 500)),
    ParamSpec('max_depth', 'int', 20, 3, 50, 1,
              description='最大树深，None 表示不限制', search_space=(3, 30)),
    ParamSpec('min_samples_split', 'int', 2, 2, 20, 1,
              description='内部节点再划分所需最小样本数', search_space=(2, 20)),
    ParamSpec('min_samples_leaf', 'int', 1, 1, 10, 1,
              description='叶子节点最小样本数', search_space=(1, 10)),
    ParamSpec('max_features', 'categorical', 'sqrt',
              choices=['sqrt', 'log2', None],
              description='节点分裂时考虑的最大特征比例'),
    ParamSpec('class_weight', 'categorical', 'balanced',
              choices=['balanced', 'balanced_subsample', None],
              description='类别权重'),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_XGB_PARAMS = [
    ParamSpec('n_estimators', 'int', 200, 50, 1000, 50,
              description=' boosting 轮数', search_space=(50, 500)),
    ParamSpec('max_depth', 'int', 6, 3, 12, 1,
              description='树最大深度', search_space=(3, 10)),
    ParamSpec('learning_rate', 'float', 0.1, 0.01, 0.5, 0.01,
              description='学习率', search_space=(0.01, 0.3)),
    ParamSpec('subsample', 'float', 1.0, 0.5, 1.0, 0.05,
              description='每棵树采样比例', search_space=(0.6, 1.0)),
    ParamSpec('colsample_bytree', 'float', 1.0, 0.5, 1.0, 0.05,
              description='每棵树列采样比例', search_space=(0.6, 1.0)),
    ParamSpec('gamma', 'float', 0.0, 0.0, 5.0, 0.1,
              description='节点分裂所需最小损失减少', search_space=(0.0, 5.0)),
    ParamSpec('scale_pos_weight', 'float', 1.0, 0.1, 10.0, 0.1,
              description='正例权重，可自动计算', search_space=(0.5, 10.0)),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_LGB_PARAMS = [
    ParamSpec('n_estimators', 'int', 200, 50, 1000, 50,
              description=' boosting 轮数', search_space=(50, 500)),
    ParamSpec('max_depth', 'int', -1, -1, 12, 1,
              description='树最大深度，-1 表示不限制', search_space=(-1, 10)),
    ParamSpec('learning_rate', 'float', 0.1, 0.01, 0.5, 0.01,
              description='学习率', search_space=(0.01, 0.3)),
    ParamSpec('num_leaves', 'int', 31, 2, 128, 1,
              description='叶子数', search_space=(20, 100)),
    ParamSpec('subsample', 'float', 1.0, 0.5, 1.0, 0.05,
              description='采样比例', search_space=(0.6, 1.0)),
    ParamSpec('colsample_bytree', 'float', 1.0, 0.5, 1.0, 0.05,
              description='列采样比例', search_space=(0.6, 1.0)),
    ParamSpec('class_weight', 'categorical', 'balanced',
              choices=['balanced', None],
              description='类别权重'),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_GB_PARAMS = [
    ParamSpec('n_estimators', 'int', 200, 50, 1000, 50,
              description=' boosting 轮数', search_space=(50, 500)),
    ParamSpec('max_depth', 'int', 3, 2, 10, 1,
              description='树最大深度', search_space=(2, 8)),
    ParamSpec('learning_rate', 'float', 0.1, 0.01, 0.5, 0.01,
              description='学习率', search_space=(0.01, 0.3)),
    ParamSpec('subsample', 'float', 1.0, 0.5, 1.0, 0.05,
              description='采样比例', search_space=(0.6, 1.0)),
    ParamSpec('min_samples_split', 'int', 2, 2, 20, 1,
              description='节点分裂最小样本数', search_space=(2, 20)),
    ParamSpec('min_samples_leaf', 'int', 1, 1, 10, 1,
              description='叶子最小样本数', search_space=(1, 10)),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_ET_PARAMS = [
    ParamSpec('n_estimators', 'int', 200, 50, 1000, 50,
              description='决策树数量', search_space=(50, 500)),
    ParamSpec('max_depth', 'int', 20, 3, 50, 1,
              description='最大树深', search_space=(3, 30)),
    ParamSpec('min_samples_split', 'int', 2, 2, 20, 1,
              description='节点分裂最小样本数', search_space=(2, 20)),
    ParamSpec('min_samples_leaf', 'int', 1, 1, 10, 1,
              description='叶子最小样本数', search_space=(1, 10)),
    ParamSpec('max_features', 'categorical', 'sqrt',
              choices=['sqrt', 'log2', None],
              description='最大特征比例'),
    ParamSpec('class_weight', 'categorical', 'balanced',
              choices=['balanced', 'balanced_subsample', None],
              description='类别权重'),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_SVM_PARAMS = [
    ParamSpec('C', 'float', 1.0, 0.01, 100.0, 0.01,
              description='正则化强度', search_space=(0.1, 100.0)),
    ParamSpec('kernel', 'categorical', 'rbf',
              choices=['rbf', 'linear', 'poly', 'sigmoid'],
              description='核函数'),
    ParamSpec('gamma', 'categorical', 'scale',
              choices=['scale', 'auto'],
              description='核系数'),
    ParamSpec('class_weight', 'categorical', 'balanced',
              choices=['balanced', None],
              description='类别权重'),
    ParamSpec('probability', 'bool', True, tunable=False,
              description='是否启用概率输出（训练变慢）'),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_LR_PARAMS = [
    ParamSpec('C', 'float', 1.0, 0.01, 100.0, 0.01,
              description='正则化强度', search_space=(0.01, 10.0)),
    ParamSpec('penalty', 'categorical', 'l2',
              choices=['l1', 'l2', 'elasticnet', None],
              description='正则化类型'),
    ParamSpec('solver', 'categorical', 'lbfgs',
              choices=['lbfgs', 'liblinear', 'saga', 'newton-cg'],
              description='优化器'),
    ParamSpec('class_weight', 'categorical', 'balanced',
              choices=['balanced', None],
              description='类别权重'),
    ParamSpec('max_iter', 'int', 1000, 100, 5000, 100, tunable=False,
              description='最大迭代次数'),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]

_KNN_PARAMS = [
    ParamSpec('n_neighbors', 'int', 5, 1, 30, 1,
              description='近邻数', search_space=(3, 20)),
    ParamSpec('weights', 'categorical', 'uniform',
              choices=['uniform', 'distance'],
              description='权重函数'),
    ParamSpec('algorithm', 'categorical', 'auto',
              choices=['auto', 'ball_tree', 'kd_tree', 'brute'],
              description='近邻算法'),
    ParamSpec('metric', 'categorical', 'minkowski',
              choices=['minkowski', 'euclidean', 'manhattan'],
              description='距离度量'),
]

_MLP_PARAMS = [
    ParamSpec('hidden_layer_sizes', 'str', '100',
              description='隐藏层结构，例如 "100" 或 "100,50"'),
    ParamSpec('activation', 'categorical', 'relu',
              choices=['relu', 'tanh', 'logistic'],
              description='激活函数'),
    ParamSpec('solver', 'categorical', 'adam',
              choices=['adam', 'sgd', 'lbfgs'],
              description='优化器'),
    ParamSpec('alpha', 'float', 0.0001, 0.00001, 0.01, 0.00001,
              description='L2 正则化系数', search_space=(1e-5, 1e-2)),
    ParamSpec('learning_rate_init', 'float', 0.001, 0.0001, 0.1, 0.0001,
              description='初始学习率', search_space=(1e-4, 1e-2)),
    ParamSpec('max_iter', 'int', 500, 100, 2000, 100, tunable=False,
              description='最大迭代次数'),
    ParamSpec('random_state', 'int', 42, 0, 9999, 1, tunable=False,
              description='随机种子'),
]


# ---------- 注册表 ----------
_REGISTRY: Dict[str, ModelSpec] = {}


def _register(spec: ModelSpec):
    _REGISTRY[spec.key] = spec


def _import_optional(name: str, package: str):
    try:
        module = __import__(package, fromlist=[name])
        return getattr(module, name)
    except ImportError:
        return None


def _build_registry():
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier

    xgb_cls = _import_optional('XGBClassifier', 'xgboost')
    lgb_cls = _import_optional('LGBMClassifier', 'lightgbm')

    _register(ModelSpec('random_forest', 'RandomForest', RandomForestClassifier,
                        _RF_PARAMS, supports_proba=True, needs_scaled=False))
    _register(ModelSpec('xgboost', 'XGBoost',
                        xgb_cls if xgb_cls is not None else RandomForestClassifier,
                        _XGB_PARAMS, supports_proba=True, needs_scaled=False,
                        optional_package='xgboost'))
    _register(ModelSpec('lightgbm', 'LightGBM',
                        lgb_cls if lgb_cls is not None else RandomForestClassifier,
                        _LGB_PARAMS, supports_proba=True, needs_scaled=False,
                        optional_package='lightgbm'))
    _register(ModelSpec('gradient_boosting', 'GradientBoosting', GradientBoostingClassifier,
                        _GB_PARAMS, supports_proba=True, needs_scaled=False))
    _register(ModelSpec('extra_trees', 'ExtraTrees', ExtraTreesClassifier,
                        _ET_PARAMS, supports_proba=True, needs_scaled=False))
    _register(ModelSpec('svm', 'SVM', SVC, _SVM_PARAMS,
                        supports_proba=True, needs_scaled=True))
    _register(ModelSpec('logistic_regression', 'LogisticRegression', LogisticRegression,
                        _LR_PARAMS, supports_proba=True, needs_scaled=True))
    _register(ModelSpec('knn', 'k-NN', KNeighborsClassifier,
                        _KNN_PARAMS, supports_proba=True, needs_scaled=True))
    _register(ModelSpec('mlp', 'MLP', MLPClassifier,
                        _MLP_PARAMS, supports_proba=True, needs_scaled=True))


_build_registry()


# ---------- 公共接口 ----------
def list_models() -> List[str]:
    """返回所有可用的模型 key 列表。"""
    return list(_REGISTRY.keys())


def list_available_models() -> List[str]:
    """返回当前环境实际可用的模型 key 列表（可选包已安装）。"""
    available = []
    for key, spec in _REGISTRY.items():
        if spec.optional_package is None:
            available.append(key)
        else:
            try:
                __import__(spec.optional_package)
                available.append(key)
            except ImportError:
                pass
    return available


def get_model_spec(key: str) -> ModelSpec:
    if key not in _REGISTRY:
        raise KeyError(f"未知模型: {key}，可用模型: {list_models()}")
    return _REGISTRY[key]


def create_estimator(key: str, params: Optional[Dict[str, Any]] = None,
                     random_state: int = 42) -> Any:
    """
    根据模型 key 和参数字典创建估计器实例。
    会自动处理随机种子、必要时的概率输出，以及 MLP 隐藏层字符串解析。
    当可选依赖（xgboost/lightgbm）未安装时，自动回退到 RandomForest，
    并过滤为 RandomForest 支持的参数。
    """
    spec = get_model_spec(key)

    effective_params = spec.get_defaults().copy()
    if params:
        effective_params.update(params)

    if spec.optional_package:
        try:
            __import__(spec.optional_package)
        except ImportError:
            logger.warning(
                f"模型 {spec.name} 需要安装 {spec.optional_package}，"
                f"当前未安装，已自动回退到 RandomForest。"
            )
            spec = get_model_spec('random_forest')
            rf_defaults = spec.get_defaults()
            # 保留用户传入且 RandomForest 支持的参数，其余使用 RF 默认值
            effective_params = {
                **rf_defaults,
                **{k: v for k, v in effective_params.items() if k in rf_defaults}
            }
            effective_params['random_state'] = random_state

    # 确保随机种子一致
    if spec.get_param('random_state') is not None:
        effective_params['random_state'] = random_state

    # SVM 需要 probability=True 才能输出概率
    if key == 'svm':
        effective_params['probability'] = True

    # MLP 隐藏层结构解析
    if key == 'mlp' and isinstance(effective_params.get('hidden_layer_sizes'), str):
        h = effective_params['hidden_layer_sizes']
        try:
            effective_params['hidden_layer_sizes'] = tuple(
                int(x.strip()) for x in h.split(',') if x.strip()
            )
        except ValueError as e:
            raise ValueError(f"hidden_layer_sizes 格式错误: {h}") from e

    return spec.estimator_class(**effective_params)


def get_model_name(key: str) -> str:
    return get_model_spec(key).name


def get_default_params(key: str) -> Dict[str, Any]:
    return get_model_spec(key).get_defaults()


def get_search_space(key: str) -> Dict[str, Any]:
    return get_model_spec(key).get_search_space()
