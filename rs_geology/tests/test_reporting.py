# -*- coding: utf-8 -*-
"""综合预测报告核心测试（不依赖 GUI）。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import matplotlib
matplotlib.use('Agg')

from rs_geology.core.mapping.cartography import make_prospectivity_map
from rs_geology.core.reporting.report import (
    build_prospectivity_report,
    fig_to_base64_png,
    export_report_html,
)
from rs_geology.core.evidence import UnifiedGrid


def _fig():
    grid = UnifiedGrid.from_bounds((0.0, 0.0, 1.0, 1.0), 0.01, 'EPSG:4326')
    return make_prospectivity_map(np.random.default_rng(0).random((40, 40)), grid=grid)


def test_fig_to_base64():
    b64 = fig_to_base64_png(_fig())
    assert isinstance(b64, str) and len(b64) > 100


def test_build_report_contains_sections():
    b64 = fig_to_base64_png(_fig())
    meta = {
        'study_area': '测试区',
        'method': '随机森林',
        'deposit_n': 5,
        'roc_auc': 0.92,
        'success_rate_auc': 0.85,
        'area_50': 0.2,
        'area_90': 0.5,
        'prospectivity_png': b64,
        'validation_png': b64,
        'shap_png': b64,
        'feature_importance': {'a': 0.5, 'b': 0.3},
        'notes': '结论。',
    }
    html = build_prospectivity_report(meta)
    assert '测试区' in html
    assert 'data:image/png;base64,' in html
    assert 'ROC-AUC' in html
    assert 'a' in html and 'b' in html


def test_build_report_skips_missing():
    # 不传验证/解释数据，应仍生成且不报错
    html = build_prospectivity_report({'study_area': 'X'})
    assert '综合信息成矿预测报告' in html
    assert 'ROC-AUC' not in html  # 无验证数据 → 跳过该章节


def test_export_report_html(tmp_path):
    html = build_prospectivity_report({'study_area': 'X'})
    p = tmp_path / 'r.html'
    export_report_html(html, str(p))
    assert p.exists() and '综合信息成矿预测报告' in p.read_text(encoding='utf-8')
