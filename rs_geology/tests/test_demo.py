# -*- coding: utf-8 -*-
"""批次③：一键演示全流程测试（含产物文件有效性校验）。"""

import numpy as np
import pytest

rasterio = pytest.importorskip('rasterio')


def test_run_demo_end_to_end(tmp_path):
    from rs_geology.core.demo import run_demo
    result = run_demo(str(tmp_path / 'demo'), size=64)

    # 关键产物文件必须真实存在
    for key in ('trinity_tif', 'alteration_png', 'prospectivity_png', 'report'):
        assert key in result
        p = __import__('pathlib').Path(result[key])
        assert p.exists(), f"产物缺失: {key} -> {p}"

    # trinity GeoTIFF 可被 rasterio 读回且形状正确
    with rasterio.open(result['trinity_tif']) as ds:
        arr = ds.read(1)
        assert arr.shape == (64, 64)
        assert arr.min() >= 0 and arr.max() <= 1.0001  # 归一化有利度

    # 报告 HTML 自包含
    html = __import__('pathlib').Path(result['report']).read_text(encoding='utf-8')
    assert '三位一体' in html
    assert 'data:image/png;base64,' in html  # 图件内嵌


def test_demo_cli(tmp_path):
    import subprocess, sys
    out = tmp_path / 'cli_demo'
    proc = subprocess.run(
        [sys.executable, '-m', 'rs_geology', 'demo', '--output', str(out), '--size', '48'],
        cwd=str(__import__('pathlib').Path(__file__).resolve().parents[2]),
        capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert (out / 'demo_report.html').exists()
