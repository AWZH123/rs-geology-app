# -*- coding: utf-8 -*-
"""
工作流复现 / 项目配置持久化（锦上添花）

把一次预测会话的关键配置（研究区、证据层角色、模型参数、采样与阈值、各阶段结论
指标）序列化为 JSON，可保存 / 加载，实现"换研究区重跑"的工程化复现。
注意：仅持久化**配置与标量结论**，栅格数组本身另由 GeoTIFF/项目目录管理。
"""

import json
import os
from typing import Any, Dict, Optional


def default_project_config() -> Dict[str, Any]:
    return {
        'study_area': '未命名研究区',
        'crs': 'EPSG:4326',
        'resolution': None,
        'evidence_layers': {},            # name -> {'role': 'body'/'plane'/'marker', 'weight': float}
        'trinity_category_weights': {},   # role -> weight
        'model': {'model_key': None, 'model_params': {}},
        'sampling': {'strategy': 'background', 'n_neg': None, 'exclude_radius': 3.0},
        'targeting': {'threshold': 0.70, 'min_area_px': 10, 'method': 'mean_prob'},
        'validation': {'leakage_ratio': None, 'overall_auc': None},
        'notes': '',
    }


def save_project(path: str, config: Dict[str, Any]) -> str:
    """把项目配置写入 JSON 文件。"""
    cfg = dict(config)
    cfg['_format'] = 'rs_geology.project'
    cfg['_version'] = 1
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return path


def load_project(path: str) -> Dict[str, Any]:
    """读取项目配置 JSON。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"项目文件不存在: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    if cfg.get('_format') != 'rs_geology.project':
        raise ValueError("不是有效的 rs_geology 项目文件")
    cfg.pop('_format', None)
    cfg.pop('_version', None)
    return cfg


def update_config(config: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """浅合并更新配置字段（用于增量写入）。"""
    config = dict(config)
    for k, v in kwargs.items():
        config[k] = v
    return config
