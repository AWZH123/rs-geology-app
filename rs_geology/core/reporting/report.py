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


def _targets_table(rows: Optional[list]) -> str:
    if not rows:
        return '<p class="muted">未圈定找矿靶区。</p>'
    trs = ''
    for t in rows:
        area = f"{t['area_km2']:.4f}" if t.get('area_km2') is not None else '—'
        trs += (f"<tr><td>{t.get('rank', '—')}</td><td>{t['id']}</td>"
                f"<td>{t['cx']:.5f}</td><td>{t['cy']:.5f}</td>"
                f"<td>{area}</td><td>{t['mean_prob']:.4f}</td>"
                f"<td>{t['max_prob']:.4f}</td></tr>")
    return (f'<table class="kv">'
            f'<tr><th>排名</th><th>编号</th><th>中心X</th><th>中心Y</th>'
            f'<th>面积(km²)</th><th>均值概率</th><th>最大概率</th></tr>'
            f'{trs}</table>')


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
        spatial_cv_png:    空间 vs 随机 交叉验证对比图 base64
        spatial_cv_mean:   空间 CV 评分均值
        spatial_cv_std:    空间 CV 评分标准差
        random_cv_mean:    随机 CV 评分均值
        random_cv_std:     随机 CV 评分标准差
        cv_folds:          交叉验证折数
        leakage_ratio:     随机 CV 均值 / 空间 CV 均值（>1 表示空间自相关泄漏）
        calibration_png:   概率校准曲线图 base64
        cal_method:        校准方法（sigmoid/isotonic）
        cal_brier_raw:     校准前 Brier 分数
        cal_brier_cal:     校准后 Brier 分数
        sensitivity_png:   敏感性分析图 base64
        sensitivity_dict:  特征敏感性 dict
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
    if meta.get('trinity_png'):
        trinity_rows = {
            '证据层数': str(meta.get('trinity_n_layers', '—')),
            '成矿地质体': str(meta.get('trinity_n_body', '—')),
            '成矿结构面': str(meta.get('trinity_n_plane', '—')),
            '成矿作用特征标志': str(meta.get('trinity_n_marker', '—')),
        }
        html += f"""
<h3>2.1 三位一体证据组织</h3>
{_kv_table(trinity_rows)}
{_img_tag(meta['trinity_png'], '三位一体综合有利度图')}
<p class="note"><b>方法依据（叶天竺「三位一体」勘查区找矿预测）。</b>
将多元证据层按成矿预测要素归类为三大类，作为综合信息成矿预测（GIS 叠加分析）的证据组织骨架：</p>
<ul>
  <li><b>成矿地质体</b>：提供成矿物质与热源的根基，如侵入岩体、含矿地层、成矿专属地质体，是矿体最直接的赋存载体；</li>
  <li><b>成矿结构面</b>：控矿/导矿/容矿的构造与界面，如断裂、构造破碎带、岩性-岩相界面、接触带，决定矿体定位；</li>
  <li><b>成矿作用特征标志</b>：矿化过程的直接/间接显示，如蚀变、地球化学异常、矿化指示标志，是浅部探测的核心线索。</li>
</ul>
<p class="muted">证据层按上述三类归类，类内按层权重归一化、类间按类权重综合，得到 [0,1] 的三位一体综合有利度图，可直接作为知识驱动预测的先验或约束，并用于综合信息预测图件的证据组织与统计。</p>
"""
    if meta.get('alteration_png'):
        html += "<h3>综合蚀变图</h3>\n" + _img_tag(meta['alteration_png'], '综合蚀变图')

    if validation_rows:
        html += f"""
<h2>3. 已知矿点验证</h2>
{_kv_table(validation_rows)}
{_img_tag(meta.get('validation_png'), '已知矿点验证')}
"""
    if meta.get('spatial_cv_png'):
        scv_rows = {
            '空间 CV ROC-AUC': f"{meta['spatial_cv_mean']:.3f} ± {meta['spatial_cv_std']:.3f}",
            '随机 CV ROC-AUC': f"{meta['random_cv_mean']:.3f} ± {meta['random_cv_std']:.3f}",
            '折数': str(meta['cv_folds']),
            '泄漏比 (随机/空间)': f"{meta['leakage_ratio']:.3f}",
        }
        html += f"""
<h3>3.1 空间交叉验证（避免空间自相关泄漏）</h3>
{_kv_table(scv_rows)}
{_img_tag(meta['spatial_cv_png'], '空间交叉验证')}
<p class="muted">随机划分的 AUC 高于空间划分，说明随机 CV 高估了模型泛化能力；"
"正式评价应以空间 CV 为准。</p>
"""
    if meta.get('neg_sample_png'):
        ns = meta.get('neg_sample_info', {})
        ns_rows = {
            '采样策略': ns.get('strategy', '—'),
            '正样本数': str(ns.get('n_pos', '—')),
            '负样本数': str(ns.get('n_neg', '—')),
            '负→正最近距离均值(像元)': f"{ns.get('neg_mean_dist_to_pos', float('nan')):.2f}",
            '负样本平均最近邻(像元)': f"{ns.get('neg_mean_nearest_neighbour', float('nan')):.2f}",
        }
        html += f"""
<h3>3.2 负样本科学采样</h3>
{_kv_table(ns_rows)}
{_img_tag(meta['neg_sample_png'], '负样本采样')}
<p class="muted">负样本排除已知矿点缓冲区并做空间去相关（decluster），"
"避免标签泄漏与空间自相关导致的 AUC 高估。</p>
"""
    if meta.get('indep_png'):
        iv = meta.get('indep_info', {})
        boot = iv.get('bootstrap', {})
        sp = iv.get('spatial_block', {})
        iv_rows = {
            '整体 AUC': f"{iv.get('overall_auc', float('nan')):.3f}",
            'AUC 95% CI': f"{boot.get('ci_low', float('nan')):.3f}–{boot.get('ci_high', float('nan')):.3f}",
            '空间分块 AUC': f"{sp.get('mean', float('nan')):.3f} ± {sp.get('std', float('nan')):.3f}",
            '分块数': str(sp.get('n_blocks', '—')),
        }
        html += f"""
<h3>3.3 独立时空验证</h3>
{_kv_table(iv_rows)}
{_img_tag(meta['indep_png'], '独立时空验证')}
<p class="muted">空间分块 AUC 反映模型在「从未参与训练/验证」的空间单元上的外推能力；"
"bootstrap 给出 AUC 的 95% 置信区间。</p>
"""
    if meta.get('shap_png') or meta.get('feature_importance'):
        html += """
<h2>4. 模型解释（SHAP / 特征重要性）</h2>
"""
        if meta.get('shap_png'):
            html += _img_tag(meta['shap_png'], '特征重要性')
        if meta.get('feature_importance'):
            html += _fi_table(meta['feature_importance'])

    if meta.get('calibration_png') or meta.get('sensitivity_png'):
        html += """
<h2>5. 模型可靠性（校准 / 敏感性）</h2>
"""
        if meta.get('calibration_png'):
            cal_rows = {
                '校准方法': meta.get('cal_method', '—'),
                'Brier（原始）': f"{meta['cal_brier_raw']:.4f}",
                'Brier（校准后）': f"{meta['cal_brier_cal']:.4f}",
            }
            html += _kv_table(cal_rows)
            html += _img_tag(meta['calibration_png'], '概率校准')
        if meta.get('sensitivity_png'):
            html += _img_tag(meta['sensitivity_png'], '敏感性分析')
            if meta.get('sensitivity_dict'):
                html += _fi_table(meta['sensitivity_dict'])

    if meta.get('targets_png') or meta.get('targets_rows'):
        html += """
<h2>6. 找矿靶区圈定与排序</h2>
"""
        if meta.get('targets_rows'):
            html += _targets_table(meta['targets_rows'])
        html += _img_tag(meta.get('targets_png'), '找矿靶区')
        if meta.get('publication_png'):
            html += _img_tag(meta['publication_png'], '论文级成矿有利度图（靶区编号 + 概率直方图）')
            html += '<p class="muted">左：成矿有利度主图（金色编号为找矿靶区，按有利度排序）；' \
                    '右：有利度概率分布直方图，红色虚线为均值+1σ 高值阈值。</p>'

    if meta.get('volume_png'):
        vi = meta.get('volume_info', {})
        vol_rows = {
            '深度层': str(vi.get('n_layers', '—')),
            '顶部深度(m)': str(vi.get('depth_top', '—')),
            '底部深度(m)': str(vi.get('depth_bottom', '—')),
            '最大投影有利度范围': (f"{vi.get('max_min', float('nan')):.3f}–"
                                  f"{vi.get('max_max', float('nan')):.3f}"),
        }
        html += f"""
<h2>7. 三维深部预测（体素）</h2>
{_kv_table(vol_rows)}
{_img_tag(meta['volume_png'], '三维深部有利度预测')}
<p class="muted">沿深度方向以「深度」为附加特征预测三维有利度体，最大投影图反映最有利深度层；"
"深部有利区可支撑三维增储与深部成矿结构面刻画。</p>
"""

    if notes:
        html += f"""
<h2>8. 结论与说明</h2>
<div class="note">{notes}</div>
"""
    html += "\n</body>\n</html>\n"
    return html


def export_report_html(html: str, path: str) -> str:
    """把 HTML 报告写入文件。"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    return path
