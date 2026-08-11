# -*- coding: utf-8 -*-
"""
一键演示：用内置合成示例数据跑通全流程
数据接入 → 遥感蚀变证据层 → 三位一体综合有利度 → 验证 → 成图 → 报告

不依赖任何真实专业数据，用于练手、教学展示，也便于向导师直观展示软件能力。
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger('rs_geology')


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """用 Mann-Whitney U / 秩和法计算 ROC-AUC，无需 sklearn。"""
    from scipy.stats import rankdata
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel()
    pos = labels == 1
    neg = labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    ranks = rankdata(scores)
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    return (np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def run_demo(output_dir, size: int = 128) -> Dict[str, str]:
    """运行演示全流程，返回产物路径字典。"""
    from .sample_data import generate_sample_data_package
    from .io.rs_data import RemoteSensingData
    from .rs_algorithms.alteration import comprehensive_alteration
    from .ml.trinity import weighted_trinity_map, trinity_roles_default
    from .io.vector_io import read_vector
    from .mapping.cartography import (make_publication_prospectivity,
                                     make_prospectivity_map, save_figure_png)
    from .reporting.report import build_prospectivity_report, fig_to_base64_png

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. 示例数据
    pkg = generate_sample_data_package(out / 'sample', size=size)
    logger.info(f"示例数据已生成: {pkg['raster']}")

    # 2. 加载影像 + 综合蚀变（证据层）
    rs = RemoteSensingData.from_multiband_file(pkg['raster'])
    iron_ix, hydroxyl_ix, combined = comprehensive_alteration(rs)

    # 3. 三位一体知识驱动综合
    evidence = {
        'alteration_iron': np.asarray(iron_ix, np.float32),
        'alteration_hydroxyl': np.asarray(hydroxyl_ix, np.float32),
        'alteration_combined': np.asarray(combined, np.float32),
    }
    tri = weighted_trinity_map(evidence, trinity_roles_default(list(evidence)))
    trinity_map = tri['trinity_map']

    # 4. 验证：已知矿点数 + 以蚀变真值区为参照目标的 ROC-AUC
    deposit_n = 0
    try:
        gdf = read_vector(pkg['deposits'])
        deposit_n = len(gdf)
    except Exception as e:
        logger.warning(f"读取矿点失败: {e}")

    target = np.zeros(rs.shape, np.uint8)
    try:
        import rasterio
        with rasterio.open(pkg['truth']) as ds:
            truth = ds.read(1)
        target = (truth == 1).astype(np.uint8)
    except Exception as e:
        logger.warning(f"读取真值失败: {e}")
    auc = _roc_auc(trinity_map, target)

    # 5. 导出三位一体图（GeoTIFF，可进 ArcGIS）
    tif_path = out / 'trinity_map.tif'
    rs.export_band(trinity_map, tif_path, band_name='trinity')

    # 6. 成图（PNG）
    fig_alt = make_prospectivity_map(combined, grid=rs.profile,
                                     title='综合蚀变（演示）')
    alt_png_path = out / 'alteration.png'
    save_figure_png(fig_alt, alt_png_path)

    fig_prosp = make_publication_prospectivity(
        trinity_map, grid=rs.profile, title='三位一体成矿有利度（演示）')
    prosp_png_path = out / 'prospectivity_publication.png'
    save_figure_png(fig_prosp, prosp_png_path)

    # 7. 报告（自包含 HTML）
    alt_b64 = fig_to_base64_png(fig_alt)
    prosp_b64 = fig_to_base64_png(fig_prosp)
    meta = {
        'study_area': '演示研究区（合成数据）',
        'method': '三位一体知识驱动综合（叶天竺勘查区找矿预测框架）',
        'deposit_n': deposit_n,
        'roc_auc': auc,
        'prospectivity_png': prosp_b64,
        'alteration_png': alt_b64,
        'notes': ('本演示使用软件内置合成示例数据，自动跑通：数据接入 → 遥感蚀变证据层 → '
                  '三位一体综合有利度 → 已知矿点统计与蚀变目标 ROC 验证 → 成图 → 报告。'
                  '无真实专业数据依赖，可用于练手与教学展示；接真实数据时在向导中选'
                  '“本地文件夹”即可替换输入。'),
    }
    html = build_prospectivity_report(meta)
    report_path = out / 'demo_report.html'
    report_path.write_text(html, encoding='utf-8')

    logger.info(f"演示完成，产物目录: {out}")
    return {
        'sample_raster': str(pkg['raster']),
        'trinity_tif': str(tif_path),
        'alteration_png': str(alt_png_path),
        'prospectivity_png': str(prosp_png_path),
        'report': str(report_path),
        'roc_auc': auc if auc is None else round(auc, 4),
        'deposit_n': deposit_n,
    }
