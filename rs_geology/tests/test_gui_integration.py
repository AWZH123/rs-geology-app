# -*- coding: utf-8 -*-
"""
GUI 全功能联调测试
用 pytest-qt 在 headless 环境下跑通 MainWindow 各控制器的主要路径。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 限制 OpenMP/BLAS 线程数，避免 macOS 下 Qt 后台线程与 sklearn 多线程冲突
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')

from PyQt5.QtWidgets import QApplication, QDialog
from PyQt5.QtCore import QTimer
from PyQt5.QtTest import QTest

from rs_geology.gui.main_window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def main_window(app):
    win = MainWindow()
    yield win
    win.close()


def _wait_for_worker(window, timeout_ms=3000):
    worker = getattr(window, '_worker', None)
    if worker is not None:
        worker.wait(timeout_ms)
    QTest.qWait(100)


def _auto_accept_dialogs(duration_ms=5000):
    """在指定时间内持续自动接受弹出的模态对话框。"""
    def accept_top_dialog():
        app = QApplication.instance()
        if app is None:
            return
        for widget in app.topLevelWidgets():
            if isinstance(widget, QDialog) and widget.isVisible():
                widget.accept()
                break

    timers = []
    t = QTimer()
    t.timeout.connect(accept_top_dialog)
    t.start(300)
    timers.append(t)

    def stop():
        for timer in timers:
            timer.stop()

    QTimer.singleShot(duration_ms, stop)


def _make_geochem_df():
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        'SiO2': rng.uniform(45, 75, 30),
        'MgO': rng.uniform(1, 6, 30),
        'Na2O': rng.uniform(2, 5, 30),
        'K2O': rng.uniform(1, 4, 30),
        'Al2O3': rng.uniform(12, 18, 30),
        'TiO2': rng.uniform(0.5, 2, 30),
        'Fe2O3': rng.uniform(2, 6, 30),
        'FeO': rng.uniform(1, 4, 30),
        'CaO': rng.uniform(2, 8, 30),
        'P2O5': rng.uniform(0.1, 0.5, 30),
        'Nb': rng.uniform(10, 40, 30),
        'Y': rng.uniform(20, 60, 30),
        'Rb': rng.uniform(50, 150, 30),
        'Yb': rng.uniform(2, 6, 30),
        'Ta': rng.uniform(1, 5, 30),
        'La': rng.uniform(10, 50, 30),
        'Ce': rng.uniform(20, 100, 30),
        'Eu': rng.uniform(0.5, 3, 30),
        'f1': rng.normal(0, 1, 30),
        'f2': rng.normal(0, 1, 30),
        'label': (rng.normal(0, 1, 30) > 0).astype(int),
    })


def _load_geochem_df(win, df):
    win.geochem_df = df
    cols = list(df.columns)
    win.combo_grade_col.clear(); win.combo_grade_col.addItems(cols)
    win.combo_ml_features.clear(); win.combo_ml_features.addItems(cols)
    win.combo_ml_label.clear(); win.combo_ml_label.addItems(cols)


def test_rs_full_workflow(main_window):
    win = main_window
    assert win.rs_data is not None

    win._show_rgb()
    assert any('RGB' in name for name in win.layer_tree._layers)
    win._show_false_color()
    assert any('假彩色' in name for name in win.layer_tree._layers)

    # 预处理
    h, w = win.rs_data.shape
    win.rs_controller.subset_by_window((10, h - 10, 10, w - 10))
    assert win.rs_data.shape == (h - 20, w - 20)

    win.rs_controller.apply_filter('gaussian_filter', sigma=1.0)
    assert win.rs_data is not None

    win.rs_controller.apply_dos()
    assert win.rs_data is not None

    # 指数
    if win.combo_index.count() > 0:
        win.combo_index.setCurrentIndex(0)
        win._compute_index()
        _wait_for_worker(win)
        assert any('指数' in name for name in win.layer_tree._layers)

    # PCA / MNF / Crosta / SAM / 蚀变 / 线性构造
    for run_btn, layer_keyword in [
        (win._run_pca, 'PC1'),
        (win._run_mnf, 'MNF'),
        (win._run_crosta, 'Crosta'),
        (win._run_sam, 'SAM'),
        (win._run_alteration, '综合蚀变'),
        (win._run_lineament, '线性构造'),
    ]:
        _auto_accept_dialogs()
        run_btn()
        _wait_for_worker(win)
        assert any(layer_keyword in name for name in win.layer_tree._layers), f"缺少图层: {layer_keyword}"

    # Band Math
    win.line_expr.setText("(B5 - B4) / (B5 + B4 + 1e-9)")
    win._run_expr()
    _wait_for_worker(win)
    assert any('BandMath' in name for name in win.layer_tree._layers)


def test_geochem_viz(main_window):
    win = main_window
    _load_geochem_df(win, _make_geochem_df())
    _auto_accept_dialogs()
    win.geochem_controller.plot_harker()
    win.geochem_controller.plot_ree()
    win.geochem_controller.plot_spider()


def test_geochem_stats(main_window):
    win = main_window
    df = _make_geochem_df()
    _load_geochem_df(win, df)
    win.combo_grade_col.setCurrentText('SiO2')
    _auto_accept_dialogs()
    win._grade_stats()
    win._run_anomaly_stats()
    win._run_correlation_matrix()
    win._run_enrichment_factor()


def test_geochem_petrology_tectonic(main_window):
    win = main_window
    _load_geochem_df(win, _make_geochem_df())
    _auto_accept_dialogs()
    win._run_cipw()
    win._run_nb_y()
    win._run_rb_yb_ta()
    win._run_ta_yb()


def test_ml_workflow(main_window):
    win = main_window
    df = _make_geochem_df()
    _load_geochem_df(win, df)

    win.combo_ml_features.clear()
    win.combo_ml_features.addItems(['f1', 'f2'])
    win.combo_ml_features.item(0).setSelected(True)
    win.combo_ml_features.item(1).setSelected(True)
    win.combo_ml_label.clear()
    win.combo_ml_label.addItems(['label'])
    win.combo_ml_label.setCurrentText('label')
    # 新 GUI 使用 ml_params_widget 选择模型，默认即为 RandomForest
    win.ml_params_widget.combo_model.setCurrentIndex(0)

    win._train_ml()
    _wait_for_worker(win)
    assert win.ml_result is not None
    assert win.ml_result['metrics']['accuracy'] >= 0

    win._refresh_raster_features()
    for i in range(min(2, win.combo_raster_features.count())):
        win.combo_raster_features.item(i).setSelected(True)
    win._predict_map()
    _wait_for_worker(win)
    assert any('成矿有利度' in name for name in win.layer_tree._layers)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
