# -*- coding: utf-8 -*-
"""
项目文件管理
- 保存/加载项目配置、数据源路径、工作流历史、图层状态
- 项目文件格式：JSON
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger('rs_geology')


PROJECT_VERSION = '1.0'


def default_project_path() -> Path:
    """默认项目保存目录。"""
    path = Path.home() / '.rs_geology' / 'projects'
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_project(project_path: str, state: Dict) -> None:
    """
    保存项目状态到 JSON 文件。
    state 由调用方（如 MainWindow）构造。
    """
    project_path = Path(project_path)
    project_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'version': PROJECT_VERSION,
        'state': state,
    }
    project_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    logger.info(f"项目已保存: {project_path}")


def load_project(project_path: str) -> Dict:
    """加载项目文件，返回 state 字典。"""
    project_path = Path(project_path)
    if not project_path.exists():
        raise FileNotFoundError(f"项目文件不存在: {project_path}")
    with open(project_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    version = payload.get('version', 'unknown')
    if version != PROJECT_VERSION:
        logger.warning(f"项目文件版本 {version} 与当前版本 {PROJECT_VERSION} 可能不兼容")
    return payload.get('state', {})


def serialize_workflow_history(history: List[Dict]) -> List[Dict]:
    """序列化工作流历史（确保可 JSON 化）。"""
    return [serialize_json_safe(item) for item in history]


def serialize_json_safe(obj: Any) -> Any:
    """递归将 numpy/pandas 等对象转为 JSON 安全类型。"""
    import numpy as np
    if isinstance(obj, dict):
        return {k: serialize_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def build_project_state(app) -> Dict:
    """
    从主窗口对象提取项目状态。
    app 应为 MainWindow 实例。
    """
    state = {
        'version': PROJECT_VERSION,
        'rs_source': app.rs_data.source if app.rs_data else None,
        'rs_metadata': app.rs_data.metadata if app.rs_data else None,
        'layers': [],
        'workflow_history': [],
    }

    # 图层树状态
    if hasattr(app, 'layer_tree'):
        for i in range(app.layer_tree.topLevelItemCount()):
            item = app.layer_tree.topLevelItem(i)
            state['layers'].append({
                'name': item.text(0),
                'visible': item.checkState(0) == 2,  # Qt.Checked
            })

    # 工作流历史
    if hasattr(app, '_workflow_history'):
        state['workflow_history'] = serialize_workflow_history(app._workflow_history)

    return state
