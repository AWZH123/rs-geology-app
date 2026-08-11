# -*- coding: utf-8 -*-
"""
综合预测报告自动生成
====================
把一次成矿预测会话的产物（有利度图、已知矿点验证、SHAP/特征重要性）组装为
**自包含 HTML 报告**（图件以 base64 PNG 内嵌，可单文件分享 / 浏览器打印为 PDF）。

纯函数，不依赖 GUI。图件由调用方以 base64 字符串传入（提供 fig_to_base64_png 工具）。
"""

import io
import base64
from typing import Dict, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def fig_to_base64_png(fig, dpi: int = 120) -> str:
    """把 matplotlib Figure 转为 base64 PNG 字符串（并关闭 fig 释放内存）。"""
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, bbox_inches='tight')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('ascii')
    plt.close(fig)
    return b64


def _img_tag(b64: Optional[str], alt: str) -> str:
    if not b64:
        return ''
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:100%;border:1px solid #ccc;"/>'


def _kv_table(rows: Dict[str, str]) -> str:
    trs = ''.join(f'<tr><th>{k}</th><td>{v}</td></tr>' for k, v in rows.items())
    return f'<table class="kv">{trs}</table>'


def _fi_table(fi: Optional[Dict[str, float]]) -> str:
    if not fi:
        return '<p class="muted">无特征重要性数据。</p>'
    items = sorted(fi.items(), key=lambda kv: kv[1], reverse=True)
    trs = ''.join(f'<tr><td>{k}</td><td>{v:.4f}</td></tr>' for k, v in items)
    return f'<table class="kv"><tr><th>特征</th><th>重要性</th></tr>{trs}</table>'


def build_prospectivity_report(meta: Dict) -> str:
    """
    组装成矿预测报告 HTML。

    meta 关键字段（可选字段缺失则跳过对应章节/表格）：
        study_area:       研究区名称
        method:           预测方法（如 "随机森林" / "WofE"）
        deposit_n:        已知矿点数
        roc_auc:          ROC-AUC
        success_rate_auc: 成功率曲线 AUC
        area_50:          捕捉 50% 矿点所需面积比例(0-1)
        area_90:          捕捉 90% 矿点所需面积比例(0-1)
        prospectivity_png: 有利度图 base64
        alteration_png:    综合蚀变图 base64
        validation_png:    已知矿点验证图（ROC+成功率）base64
        shap_png:          SHAP/特征重要性图 base64
        feature_importance: 特征重要性 dict
        notes:            结论 / 说明文本
    """
    study_area = meta.get('study_area') or '未命名研究区'
    method = meta.get('method') or '—'
    deposit_n = meta.get('deposit_n')
    notes = meta.get('notes') or ''

    info_rows = {'研究区': study_area, '预测方法': method}
    if deposit_n is not None:
        info_rows['已知矿点'] = f'{deposit_n} 个'

    validation_rows = {}
    if meta.get('roc_auc') is not None:
        validation_rows['ROC-AUC'] = f"{meta['roc_auc']:.3f}"
    if meta.get('success_rate_auc') is not None:
        validation_rows['成功率曲线 AUC'] = f"{meta['success_rate_auc']:.3f}"
    if meta.get('area_50') is not None:
        validation_rows['捕捉 50% 矿点所需面积'] = f"{meta['area_50'] * 100:.1f}%"
    if meta.get('area_90') is not None:
        validation_rows['捕捉 90% 矿点所需面积'] = f"{meta['area_90'] * 100:.1f}%"

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>综合信息成矿预测报告 - {study_area}</title>
<style>
  body {{ font-family: "PingFang SC","Microsoft YaHei",Arial,sans-serif; color:#222; max-width:900px; margin:24px auto; padding:0 18px; line-height:1.6; }}
  h1 {{ border-bottom:3px solid #2c6fbb; padding-bottom:8px; }}
  h2 {{ color:#2c6fbb; margin-top:28px; border-left:4px solid #2c6fbb; padding-left:10px; }}
  table.kv {{ border-collapse:collapse; margin:10px 0; }}
  table.kv th, table.kv td {{ border:1px solid #ccc; padding:6px 12px; text-align:left; }}
  table.kv th {{ background:#f0f5fb; white-space:nowrap; }}
  .muted {{ color:#888; }}
  img {{ display:block; margin:12px 0; }}
  .note {{ background:#f7f7f7; border-left:4px solid #ccc; padding:10px 14px; }}
</style>
</head>
<body>
<h1>综合信息成矿预测报告</h1>

<h2>1. 研究区与方法</h2>
{_kv_table(info_rows)}

<h2>2. 成矿有利度图</h2>
{_img_tag(meta.get('prospectivity_png'), '成矿有利度图')}
"""
    if meta.get('alteration_png'):
        html += "<h3>综合蚀变图</h3>\n" + _img_tag(meta['alteration_png'], '综合蚀变图')

    if validation_rows:
        html += f"""
<h2>3. 已知矿点验证</h2>
{_kv_table(validation_rows)}
{_img_tag(meta.get('validation_png'), '已知矿点验证')}
"""
    if meta.get('shap_png') or meta.get('feature_importance'):
        html += """
<h2>4. 模型解释（SHAP / 特征重要性）</h2>
"""
        if meta.get('shap_png'):
            html += _img_tag(meta['shap_png'], '特征重要性')
        if meta.get('feature_importance'):
            html += _fi_table(meta['feature_importance'])

    if notes:
        html += f"""
<h2>5. 结论与说明</h2>
<div class="note">{notes}</div>
"""
    html += "\n</body>\n</html>\n"
    return html


def export_report_html(html: str, path: str) -> str:
    """把 HTML 报告写入文件。"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    return path
