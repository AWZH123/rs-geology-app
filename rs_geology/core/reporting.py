# -*- coding: utf-8 -*-
"""
综合报告生成
- 生成 HTML 格式报告，包含数据信息、处理流程、结果图件、模型评估
- 可导出为 PDF（需要 weasyprint 或 playwright）
"""

import logging
import base64
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger('rs_geology')


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
body {{ font-family: "Microsoft YaHei", "SimHei", sans-serif; margin: 40px; line-height: 1.6; color: #333; }}
h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
h2 {{ color: #34495e; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background-color: #f2f2f2; }}
.section {{ margin-bottom: 30px; }}
.metric {{ display: inline-block; background: #ecf0f1; padding: 10px 15px; margin: 5px; border-radius: 5px; }}
img {{ max-width: 100%; border: 1px solid #ddd; margin: 10px 0; }}
.footer {{ margin-top: 50px; font-size: 0.9em; color: #7f8c8d; border-top: 1px solid #ddd; padding-top: 10px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p>生成时间：{timestamp}</p>

<div class="section">
<h2>1. 项目概况</h2>
<table>
<tr><th>数据源</th><td>{source}</td></tr>
<tr><th>数据形状</th><td>{shape}</td></tr>
<tr><th>波段数</th><td>{n_bands}</td></tr>
<tr><th>CRS</th><td>{crs}</td></tr>
</table>
</div>

<div class="section">
<h2>2. 处理流程</h2>
{history_html}
</div>

<div class="section">
<h2>3. 模型评估</h2>
{metrics_html}
</div>

<div class="section">
<h2>4. 图件</h2>
{figures_html}
</div>

<div class="footer">
本报告由 RS Geology 自动生成
</div>
</body>
</html>
"""


def _array_to_base64_png(arr: "np.ndarray", cmap: str = 'viridis') -> str:
    """将二维数组转为 base64 PNG。"""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from io import BytesIO

    arr = np.asarray(arr)
    fig, ax = plt.subplots(figsize=(6, 5))
    valid = arr[np.isfinite(arr)]
    if valid.size > 0:
        im = ax.imshow(arr, cmap=cmap, vmin=valid.min(), vmax=valid.max())
        plt.colorbar(im, ax=ax)
    else:
        ax.imshow(arr, cmap=cmap)
    ax.set_title('结果图件')
    ax.axis('off')
    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def _build_history_html(history: List[Dict]) -> str:
    if not history:
        return "<p>暂无处理记录</p>"
    rows = []
    for item in history:
        op = item.get('operation') or item.get('name') or item.get('op', '未知')
        params = item.get('params', item.get('details', {}))
        rows.append(f"<tr><td>{op}</td><td>{str(params)[:200]}</td></tr>")
    return "<table><tr><th>操作</th><th>参数</th></tr>" + "".join(rows) + "</table>"


def _build_metrics_html(metrics: Optional[Dict]) -> str:
    if not metrics:
        return "<p>暂无模型评估结果</p>"
    items = []
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            items.append(f"<div class='metric'><strong>{k}</strong>: {v:.4f}</div>")
        elif k == 'confusion_matrix':
            items.append(f"<div class='metric'><strong>{k}</strong>: {v}</div>")
    return "".join(items)


def _build_figures_html(figures: Dict[str, "np.ndarray"]) -> str:
    if not figures:
        return "<p>暂无图件</p>"
    parts = []
    for name, arr in figures.items():
        b64 = _array_to_base64_png(arr)
        parts.append(f"<h3>{name}</h3><img src='data:image/png;base64,{b64}' alt='{name}'/>")
    return "".join(parts)


def generate_html_report(rs_data=None,
                         history: Optional[List[Dict]] = None,
                         metrics: Optional[Dict] = None,
                         figures: Optional[Dict] = None,
                         title: str = "遥感地质综合分析报告") -> str:
    """
    生成 HTML 报告字符串。
    """
    metadata = rs_data.metadata if rs_data else {}
    shape = metadata.get('shape', 'N/A')
    if isinstance(shape, (list, tuple)):
        shape = ' × '.join(str(s) for s in shape)

    html = HTML_TEMPLATE.format(
        title=title,
        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        source=metadata.get('source', 'N/A'),
        shape=shape,
        n_bands=len(metadata.get('bands', [])),
        crs=str(metadata.get('crs', 'N/A')),
        history_html=_build_history_html(history or []),
        metrics_html=_build_metrics_html(metrics),
        figures_html=_build_figures_html(figures or {}),
    )
    return html


def save_report(report_path: str, **kwargs) -> str:
    """生成并保存 HTML 报告。"""
    html = generate_html_report(**kwargs)
    path = Path(report_path)
    path.write_text(html, encoding='utf-8')
    logger.info(f"报告已保存: {path}")
    return str(path)


def export_report_to_pdf(html_path: str, pdf_path: str):
    """
    将 HTML 报告导出为 PDF（需要 weasyprint）。
    """
    try:
        from weasyprint import HTML
    except ImportError:
        raise ImportError("PDF 导出需要 weasyprint: pip install weasyprint")

    HTML(filename=html_path).write_pdf(pdf_path)
    logger.info(f"PDF 报告已保存: {pdf_path}")
