# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pytest

from PyQt5.QtWidgets import QApplication, QDialog
from PyQt5.QtTest import QTest
from PyQt5.QtCore import QTimer
from rs_geology.gui.main_window import MainWindow


def _wait_for_worker(window, timeout_ms: int = 2000):
    """等待后台工作线程完成。"""
    worker = getattr(window, '_worker', None)
    if worker is None:
        return
    worker.wait(timeout_ms)
    # 让主线程处理结果信号
    QTest.qWait(100)


def _auto_accept_dialogs():
    """自动接受随后弹出的模态参数对话框，供无界面测试使用。"""
    def accept_top_dialog():
        app = QApplication.instance()
        if app is None:
            return
        for widget in app.topLevelWidgets():
            if isinstance(widget, QDialog) and widget.isVisible():
                widget.accept()
                break
    QTimer.singleShot(200, accept_top_dialog)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def main_window(app):
    win = MainWindow()
    yield win
    win.close()


def test_window_creation(main_window):
    assert main_window.windowTitle() == "遥感地质学专业软件 v2.0"
    assert main_window.left_tabs.count() == 3
    assert main_window.rs_data is not None


def test_rgb_button(main_window):
    main_window._show_rgb()
    assert any('RGB-B4-B3-B2' in name for name in main_window.layer_tree._layers)


def test_compute_index(main_window):
    main_window.combo_index.setCurrentIndex(0)
    main_window._compute_index()
    _wait_for_worker(main_window)
    # 应该添加一个图层
    assert len(main_window.layer_tree._layers) >= 3


def test_pca_button(main_window):
    _auto_accept_dialogs()
    main_window._run_pca()
    _wait_for_worker(main_window)
    assert any('PC1' in name for name in main_window.layer_tree._layers)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
