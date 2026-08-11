# -*- coding: utf-8 -*-
"""
三维深部预测对话框：设置深度范围与层数，调用 MLController 用已训练模型做体素预测。
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QDoubleSpinBox, QSpinBox, QMessageBox,
)
from PyQt5.QtCore import Qt


class VolumeDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('三维深部预测（体素）')
        self.resize(420, 240)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('用已训练模型沿深度方向预测三维有利度体（深度作为附加特征）。'))

        form = QFormLayout()
        self.spin_top = QDoubleSpinBox()
        self.spin_top.setRange(-10000, 10000)
        self.spin_top.setSingleStep(100)
        self.spin_top.setValue(-2000)
        self.spin_top.setSuffix(' m')
        form.addRow('顶部深度', self.spin_top)

        self.spin_bottom = QDoubleSpinBox()
        self.spin_bottom.setRange(-10000, 10000)
        self.spin_bottom.setSingleStep(100)
        self.spin_bottom.setValue(-6000)
        self.spin_bottom.setSuffix(' m')
        form.addRow('底部深度', self.spin_bottom)

        self.spin_n = QSpinBox()
        self.spin_n.setRange(2, 50)
        self.spin_n.setValue(8)
        form.addRow('深度层数', self.spin_n)

        self.spin_res = QDoubleSpinBox()
        self.spin_res.setRange(10, 5000)
        self.spin_res.setSingleStep(10)
        self.spin_res.setValue(500)
        self.spin_res.setSuffix(' m/px')
        form.addRow('体素水平分辨率', self.spin_res)
        layout.addLayout(form)

        btn = QHBoxLayout()
        self.btn_run = QPushButton('运行深部预测')
        self.btn_close = QPushButton('关闭')
        self.btn_run.clicked.connect(self._run)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_run)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _run(self):
        mw = self.main_window
        if getattr(mw, 'ml_result', None) is None:
            QMessageBox.information(self, '提示', '请先训练成矿预测模型（ml_result 为空）')
            return
        top = self.spin_top.value()
        bottom = self.spin_bottom.value()
        if bottom >= top:
            QMessageBox.information(self, '提示', '底部深度应小于（更深的）顶部深度')
            return
        self.main_window.ml_controller.run_volume_prediction(
            depth_top=top, depth_bottom=bottom,
            n_layers=self.spin_n.value(),
            resolution=self.spin_res.value())
