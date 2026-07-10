# -*- coding: utf-8 -*-
"""
对比度拉伸对话框：支持手动 min/max、百分比拉伸、直方图均衡化。
"""

import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QDoubleSpinBox, QPushButton, QComboBox,
    QDialogButtonBox, QGroupBox
)
from PyQt5.QtCore import Qt


class ContrastStretchDialog(QDialog):
    def __init__(self, data: np.ndarray, current_vmin=None, current_vmax=None,
                 current_cmap='jet', parent=None):
        super().__init__(parent)
        self.setWindowTitle("对比度拉伸")
        self.resize(360, 260)
        self.data = data
        self.current_cmap = current_cmap

        valid = data[np.isfinite(data)]
        if valid.size == 0:
            self.data_min, self.data_max = 0.0, 1.0
        else:
            self.data_min = float(np.nanmin(valid))
            self.data_max = float(np.nanmax(valid))

        self._setup_ui(current_vmin, current_vmax)

    def _setup_ui(self, current_vmin, current_vmax):
        layout = QVBoxLayout(self)

        info_group = QGroupBox("数据范围")
        info_layout = QGridLayout(info_group)
        info_layout.addWidget(QLabel(f"最小值: {self.data_min:.4f}"), 0, 0)
        info_layout.addWidget(QLabel(f"最大值: {self.data_max:.4f}"), 0, 1)
        layout.addWidget(info_group)

        method_group = QGroupBox("拉伸方法")
        method_layout = QGridLayout(method_group)

        self.combo_method = QComboBox()
        self.combo_method.addItems(['手动', '2%-98% 线性拉伸', '5%-95% 线性拉伸',
                                    '0.5%-99.5% 线性拉伸', '直方图均衡化'])
        method_layout.addWidget(QLabel("方法:"), 0, 0)
        method_layout.addWidget(self.combo_method, 0, 1)

        self.spin_min = QDoubleSpinBox()
        self.spin_min.setRange(-1e12, 1e12)
        self.spin_min.setDecimals(6)
        self.spin_min.setValue(current_vmin if current_vmin is not None else self.data_min)
        method_layout.addWidget(QLabel("最小值:"), 1, 0)
        method_layout.addWidget(self.spin_min, 1, 1)

        self.spin_max = QDoubleSpinBox()
        self.spin_max.setRange(-1e12, 1e12)
        self.spin_max.setDecimals(6)
        self.spin_max.setValue(current_vmax if current_vmax is not None else self.data_max)
        method_layout.addWidget(QLabel("最大值:"), 2, 0)
        method_layout.addWidget(self.spin_max, 2, 1)

        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(['jet', 'terrain', 'viridis', 'plasma', 'inferno',
                                   'RdYlBu', 'seismic', 'gray', 'hot', 'coolwarm'])
        self.combo_cmap.setCurrentText(self.current_cmap)
        method_layout.addWidget(QLabel("色标:"), 3, 0)
        method_layout.addWidget(self.combo_cmap, 3, 1)

        layout.addWidget(method_group)

        btn_apply = QPushButton("应用")
        btn_apply.clicked.connect(self._apply_method)
        layout.addWidget(btn_apply)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.combo_method.currentTextChanged.connect(self._on_method_changed)

    def _on_method_changed(self, text):
        valid = self.data[np.isfinite(self.data)]
        if valid.size == 0:
            return
        if text == '手动':
            return
        elif text == '2%-98% 线性拉伸':
            pmin, pmax = 2, 98
        elif text == '5%-95% 线性拉伸':
            pmin, pmax = 5, 95
        elif text == '0.5%-99.5% 线性拉伸':
            pmin, pmax = 0.5, 99.5
        elif text == '直方图均衡化':
            self.spin_min.setValue(self.data_min)
            self.spin_max.setValue(self.data_max)
            return
        else:
            return
        vmin, vmax = np.nanpercentile(valid, [pmin, pmax])
        self.spin_min.setValue(vmin)
        self.spin_max.setValue(vmax)

    def _apply_method(self):
        self._on_method_changed(self.combo_method.currentText())

    def get_params(self):
        return {
            'vmin': self.spin_min.value(),
            'vmax': self.spin_max.value(),
            'cmap': self.combo_cmap.currentText(),
            'equalize': self.combo_method.currentText() == '直方图均衡化',
        }
