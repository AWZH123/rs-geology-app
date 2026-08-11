# -*- coding: utf-8 -*-
"""综合预测报告生成。"""

from .report import (
    build_prospectivity_report,
    fig_to_base64_png,
    export_report_html,
)

__all__ = [
    'build_prospectivity_report',
    'fig_to_base64_png',
    'export_report_html',
]
