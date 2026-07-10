# -*- coding: utf-8 -*-
"""
结果导出与报告生成模块
支持 GeoTIFF、PNG、CSV、HTML、PDF 报告。
"""

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger('rs_geology')


def _array_to_png_bytes(arr: np.ndarray, cmap: str = 'jet', title: str = '') -> bytes:
    """将数组编码为 PNG 字节。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    if arr.ndim == 3 and arr.shape[2] == 3:
        ax.imshow(np.clip(arr, 0, 1))
    elif np.issubdtype(arr.dtype, np.integer) and arr.max() <= 20:
        ax.imshow(arr, cmap='tab10', interpolation='nearest')
    else:
        valid = arr[np.isfinite(arr)]
        vmin, vmax = np.nanpercentile(arr, [2, 98]) if valid.size > 0 else (0, 1)
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _png_to_base64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode('utf-8')


class ReportBuilder:
    """HTML/PDF 报告构建器。"""

    def __init__(self, title: str = '遥感地质分析报告'):
        self.title = title
        self.sections: List[Dict[str, Any]] = []

    def add_heading(self, text: str, level: int = 2):
        self.sections.append({'type': 'heading', 'level': level, 'text': text})

    def add_text(self, text: str):
        self.sections.append({'type': 'text', 'text': text})

    def add_table(self, title: str, data: pd.DataFrame):
        self.sections.append({'type': 'table', 'title': title, 'data': data})

    def add_image(self, title: str, arr: np.ndarray, cmap: str = 'jet'):
        png = _array_to_png_bytes(arr, cmap=cmap, title=title)
        self.sections.append({'type': 'image', 'title': title,
                              'src': f"data:image/png;base64,{_png_to_base64(png)}"})

    def add_metadata(self, metadata: Dict):
        self.sections.append({'type': 'metadata', 'data': metadata})

    def to_html(self) -> str:
        lines = [
            '<!DOCTYPE html>',
            '<html><head>',
            f'<meta charset="utf-8"><title>{self.title}</title>',
            '<style>',
            'body{font-family:PingFang SC,Microsoft YaHei,sans-serif;margin:40px;line-height:1.6;color:#333}',
            'h1{color:#2c6fb0} h2{border-bottom:1px solid #ccc;padding-bottom:6px}',
            'table{border-collapse:collapse;width:100%;margin:10px 0}',
            'th,td{border:1px solid #ddd;padding:6px;text-align:left}',
            'th{background:#f2f2f2}',
            'img{max-width:100%;box-shadow:0 2px 6px rgba(0,0,0,0.1);margin:10px 0}',
            '.caption{color:#666;font-size:0.9em;margin-bottom:20px}',
            '</style></head><body>',
            f'<h1>{self.title}</h1>',
        ]
        for sec in self.sections:
            t = sec['type']
            if t == 'heading':
                lines.append(f"<h{sec['level']}>{sec['text']}</h{sec['level']}>")
            elif t == 'text':
                lines.append(f"<p>{sec['text']}</p>")
            elif t == 'table':
                lines.append(f"<h3>{sec['title']}</h3>")
                lines.append(sec['data'].to_html(index=False, classes='data'))
            elif t == 'image':
                lines.append(f"<h3>{sec['title']}</h3>")
                lines.append(f"<img src='{sec['src']}' alt='{sec['title']}'>"
                             f"<div class='caption'>{sec['title']}</div>")
            elif t == 'metadata':
                lines.append('<h3>元数据</h3><ul>')
                for k, v in sec['data'].items():
                    lines.append(f'<li><strong>{k}:</strong> {v}</li>')
                lines.append('</ul>')
        lines.append('</body></html>')
        return '\n'.join(lines)

    def save_html(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_html(), encoding='utf-8')
        logger.info(f"HTML 报告已保存: {path}")

    def save_pdf(self, path: str):
        """尝试使用 weasyprint 生成 PDF，失败则保存 HTML。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from weasyprint import HTML, CSS
            html = self.to_html()
            HTML(string=html).write_pdf(str(path))
            logger.info(f"PDF 报告已保存: {path}")
        except Exception as e:
            logger.warning(f"PDF 生成失败（{e}），已回退为 HTML")
            html_path = path.with_suffix('.html')
            self.save_html(html_path)


def export_layer_to_geotiff(rs_data, data: np.ndarray, path: str,
                            band_name: str = 'result'):
    """导出图层为 GeoTIFF。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rs_data.export_band(data, path, band_name=band_name)
    return path


def export_layer_to_png(data: np.ndarray, path: str, cmap: str = 'jet',
                        title: str = ''):
    """导出图层为 PNG 图片。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    png = _array_to_png_bytes(data, cmap=cmap, title=title)
    path.write_bytes(png)
    return path


def export_stats_to_csv(stats: Dict[str, Any], path: str):
    """将统计字典导出为 CSV。支持嵌套字典展平。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    def _flatten(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                _flatten(f"{prefix}{k}.", v)
        elif isinstance(obj, np.ndarray):
            rows.append({'key': prefix.rstrip('.'), 'value': f"array{obj.shape}"})
        elif isinstance(obj, (list, tuple)):
            rows.append({'key': prefix.rstrip('.'), 'value': str(obj)})
        else:
            rows.append({'key': prefix.rstrip('.'), 'value': obj})

    _flatten('', stats)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    return path


def export_lineaments_to_shapefile(segments, path: str,
                                   transform=None, crs=None):
    """导出线性构造线段为 Shapefile 或 GeoJSON。"""
    from ..core.rs_algorithms.lineament import lineament_to_geodataframe
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf = lineament_to_geodataframe(segments, transform=transform, crs=crs)
    if path.suffix.lower() == '.shp':
        gdf.to_file(path, driver='ESRI Shapefile')
    else:
        gdf.to_file(path, driver='GeoJSON')
    return path


def build_alteration_report(rs_data, iron: np.ndarray, hydroxyl: np.ndarray,
                            combined: np.ndarray, output_dir: str) -> str:
    """生成综合蚀变分析报告，返回 HTML 路径。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _stats(arr):
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return {'count': 0, 'mean': np.nan, 'std': np.nan,
                    'min': np.nan, 'max': np.nan}
        return {
            'count': int(valid.size),
            'mean': float(valid.mean()),
            'std': float(valid.std()),
            'min': float(valid.min()),
            'max': float(valid.max()),
        }

    report = ReportBuilder(title='综合蚀变提取报告')
    report.add_heading('数据信息', level=2)
    report.add_metadata({
        '数据源': rs_data.source,
        '图像尺寸': f"{rs_data.shape[0]} x {rs_data.shape[1]}",
        '波段': ', '.join(rs_data.names),
    })

    report.add_heading('蚀变统计', level=2)
    stats_df = pd.DataFrame({
        '铁染指数': _stats(iron),
        '羟基指数': _stats(hydroxyl),
        '综合蚀变': _stats(combined),
    }).T
    report.add_table('统计摘要', stats_df)

    report.add_heading('结果图', level=2)
    report.add_image('铁染分级', iron, cmap='tab10')
    report.add_image('羟基分级', hydroxyl, cmap='tab10')
    report.add_image('综合蚀变分级', combined, cmap='tab10')

    html_path = out / 'alteration_report.html'
    report.save_html(html_path)
    return str(html_path)
