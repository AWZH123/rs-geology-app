# -*- coding: utf-8 -*-
"""模型持久化。"""

import joblib
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger('rs_geology')


def save_model(model, path: Union[str, Path], metadata: dict = None):
    path = Path(path)
    payload = {'model': model, 'metadata': metadata or {}}
    joblib.dump(payload, path)
    logger.info(f"模型已保存: {path}")


def load_model(path: Union[str, Path]):
    payload = joblib.load(path)
    logger.info(f"模型已加载: {path}")
    return payload.get('model'), payload.get('metadata', {})
