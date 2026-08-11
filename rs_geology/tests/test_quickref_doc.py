# -*- coding: utf-8 -*-
"""课题任务速查文档与帮助菜单接线测试。"""
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
QUICKREF = REPO_ROOT / 'docs' / '课题任务速查.md'


def test_quickref_doc_exists_and_has_sections():
    assert QUICKREF.exists(), "docs/课题任务速查.md 缺失"
    text = QUICKREF.read_text(encoding='utf-8')
    for needle in ['课题任务', '三位一体', '导出预测产物包', '已知矿点验证', '靶区圈定']:
        assert needle in text, f"速查文档缺少关键章节: {needle}"


def test_main_window_help_wiring():
    from rs_geology.gui import main_window as mw_mod
    assert hasattr(mw_mod.MainWindow, '_open_quickref_doc'), \
        "MainWindow 缺少 _open_quickref_doc 方法"
    # 模块级应引用到 act_quickref（菜单项）
    src = Path(mw_mod.__file__).read_text(encoding='utf-8')
    assert 'act_quickref' in src, "帮助菜单未接线 act_quickref"
    assert '_open_quickref_doc' in src, "act_quickref 未连接处理函数"
