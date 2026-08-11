# -*- coding: utf-8 -*-
"""不确定性量化对话框：选择方法并触发生成（阶段 2）。"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QComboBox, QPushButton, QHBoxLayout,
)


class UncertaintyDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('不确定性量化（阶段2）')
        self.resize(420, 220)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel('不确定性量化方法'))
        self.combo_method = QComboBox()
        self.combo_method.addItems([
            '集成方差（随机森林）',
            '分位数区间（随机森林）',
            '贝叶斯（高斯过程）',
        ])
        layout.addWidget(self.combo_method)
        layout.addWidget(QLabel(
            '提示：集成方差/分位数需随机森林模型；贝叶斯需训练数据（X_train/y_train）。'))

        btn = QHBoxLayout()
        self.btn_run = QPushButton('计算')
        self.btn_close = QPushButton('关闭')
        self.btn_run.clicked.connect(self._run)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_run)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _method_key(self) -> str:
        t = self.combo_method.currentText()
        if '集成方差' in t:
            return 'ensemble_variance'
        if '分位数' in t:
            return 'quantile'
        return 'gaussian_process'

    def _run(self):
        self.main_window.ml_controller.predict_uncertainty(self._method_key())
