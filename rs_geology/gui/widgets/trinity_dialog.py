# -*- coding: utf-8 -*-
"""
三位一体证据组织对话框：为证据层分配角色（成矿地质体/结构面/标志）与权重，
生成三位一体综合有利度图。
"""

import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QComboBox,
    QPushButton, QDoubleSpinBox, QMessageBox,
)
from PyQt5.QtCore import Qt

from ...core.ml.trinity import (
    ROLE_KEYS, ROLE_LABELS, trinity_roles_default,
    weighted_trinity_map, plot_trinity,
)


class TrinityDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('三位一体证据组织')
        self.resize(560, 540)
        self.role_combos = {}
        self.weight_spins = {}
        self.cat_spins = {}
        self._build_ui()
        self._load_roles()

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('为证据层分配三位一体角色与权重'))
        layout.addWidget(QLabel(
            '依据叶天竺「三位一体」勘查区找矿预测框架（GIS 综合信息预测）：'
            '成矿地质体 / 成矿结构面 / 成矿作用特征标志'))
        layout.addWidget(QLabel('证据层：'))

        self.grid = QGridLayout()
        self.grid.addWidget(QLabel('证据层'), 0, 0)
        self.grid.addWidget(QLabel('角色'), 0, 1)
        self.grid.addWidget(QLabel('层权重'), 0, 2)
        layout.addLayout(self.grid)

        # 类权重
        cw = QGridLayout()
        cw.addWidget(QLabel('类权重（综合时三类相对重要性）'), 0, 0)
        for i, role in enumerate(ROLE_KEYS):
            cw.addWidget(QLabel(ROLE_LABELS[role]), i + 1, 0)
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setSingleStep(0.05)
            sp.setValue(0.4 if role == ROLE_KEYS[0] else 0.3)
            self.cat_spins[role] = sp
            cw.addWidget(sp, i + 1, 1)
        layout.addLayout(cw)

        btn = QHBoxLayout()
        self.btn_preview = QPushButton('预览')
        self.btn_generate = QPushButton('生成三位一体图')
        self.btn_close = QPushButton('关闭')
        self.btn_preview.clicked.connect(self._preview)
        self.btn_generate.clicked.connect(self._generate)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_preview)
        btn.addWidget(self.btn_generate)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _layer_names(self):
        mw = self.main_window
        return list((getattr(mw, 'evidence_layers', None) or {}).keys())

    def _load_roles(self):
        names = self._layer_names()
        mw = self.main_window
        existing = getattr(mw, 'trinity_roles', None) or {}
        defaults = trinity_roles_default(names)
        for i, name in enumerate(names):
            r = i + 1
            self.grid.addWidget(QLabel(name), r, 0)
            combo = QComboBox()
            combo.addItems([ROLE_LABELS[k] for k in ROLE_KEYS])
            combo.setCurrentText(ROLE_LABELS[existing.get(name, defaults.get(name))])
            self.role_combos[name] = combo
            self.grid.addWidget(combo, r, 1)
            wsp = QDoubleSpinBox()
            wsp.setRange(0.1, 5.0)
            wsp.setSingleStep(0.1)
            wsp.setValue(1.0)
            self.weight_spins[name] = wsp
            self.grid.addWidget(wsp, r, 2)

    # ---------------------------------------------------------------- 收集
    def _collect(self):
        roles, weights = {}, {}
        for name, combo in self.role_combos.items():
            label = combo.currentText()
            role = next(k for k in ROLE_KEYS if ROLE_LABELS[k] == label)
            roles[name] = role
            weights[name] = self.weight_spins[name].value()
        catw = {k: self.cat_spins[k].value() for k in ROLE_KEYS}
        return roles, weights, catw

    # ---------------------------------------------------------------- 动作
    def _generate(self):
        mw = self.main_window
        layers = getattr(mw, 'evidence_layers', None) or {}
        if not layers:
            QMessageBox.information(self, '提示', '尚未生成证据层，无法组织三位一体')
            return
        roles, weights, catw = self._collect()
        mw.trinity_roles = roles
        mw.trinity_category_weights = catw
        self.main_window.ml_controller.build_trinity_map()

    def _preview(self):
        mw = self.main_window
        layers = getattr(mw, 'evidence_layers', None) or {}
        if not layers:
            QMessageBox.information(self, '提示', '尚未生成证据层')
            return
        roles, weights, catw = self._collect()
        res = weighted_trinity_map(layers, roles, layer_weights=weights, category_weights=catw)
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        fig = plot_trinity(res, grid=grid, deposit_points=getattr(mw, 'deposit_points', None))
        self.main_window.ml_controller._show_figure_dialog(fig, title='三位一体综合有利度图')
