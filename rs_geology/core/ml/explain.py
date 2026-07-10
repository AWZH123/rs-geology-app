# -*- coding: utf-8 -*-
"""模型可解释性：SHAP 分析。"""

import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger('rs_geology')


def shap_explain(model, X_train: np.ndarray, X_test: np.ndarray,
                 feature_cols: List[str], background_samples: int = 100) -> Dict:
    """
    用 SHAP 解释模型。
    返回 shap_values (测试集) 和 summary 数据。
    """
    try:
        import shap
    except ImportError:
        raise ImportError("需要安装 shap: pip install shap")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    # TreeExplainer 对二分类可能返回 list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    summary = dict(zip(feature_cols, mean_abs_shap))

    return {
        'shap_values': shap_values,
        'expected_value': explainer.expected_value,
        'feature_cols': feature_cols,
        'X_test': X_test,
        'summary': summary,
    }
