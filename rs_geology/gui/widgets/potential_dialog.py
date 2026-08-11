# -*- coding: utf-8 -*-
"""
重磁位场变换对话框：选择栅格位场（重力/航磁）图层，应用化极/延拓/导数/TDR。
"""

import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QComboBox, QDoubleSpinBox, QMessageBox,
)
from PyQt5.QtCore import Qt


class PotentialFieldDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('重磁位场变换')
        self.resize(420, 280)
        self._build_ui()

    def _field_names(self):
        mw = self.main_window
        names = []
        lt = getattr(mw, 'layer_tree', None)
        if lt is not None:
            try:
                for item in getattr(lt, '_layers', []):
                    if getattr(item, 'data', None) is not None and np.asarray(item.data).ndim == 2:
                        names.append(item.name)
            except Exception:
                pass
        ev = getattr(mw, 'evidence_layers', None) or {}
        for k in ev.keys():
            if np.asarray(ev[k]).ndim == 2:
                names.append(k)
        # 去重保序
        seen, out = set(), []
        for n in names:
            if n not in seen:
                seen.add(n); out.append(n)
        return out

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('选择二维位场图层并应用变换，结果作为深部证据层。'))

        form = QFormLayout()
        self.combo_field = QComboBox()
        for n in self._field_names():
            self.combo_field.addItem(n)
        if self.combo_field.count() == 0:
            self.combo_field.addItem('（无可用二维图层）')
        form.addRow('位场图层', self.combo_field)

        self.combo_op = QComboBox()
        self.combo_op.addItems(['垂向导数(VDR)', '向上延拓', '向下延拓(阻尼)', '磁法化极(RTP)', '倾角导数(TDR)'])
        form.addRow('变换', self.combo_op)

        self.spin_h = QDoubleSpinBox()
        self.spin_h.setRange(-10000, 10000)
        self.spin_h.setSingleStep(100)
        self.spin_h.setValue(500)
        self.spin_h.setSuffix(' m')
        form.addRow('延拓/导数高度', self.spin_h)

        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.0, 1.0)
        self.spin_alpha.setSingleStep(0.002)
        self.spin_alpha.setValue(0.02)
        form.addRow('向下延拓阻尼', self.spin_alpha)

        self.spin_inc = QDoubleSpinBox()
        self.spin_inc.setRange(-90, 90)
        self.spin_inc.setValue(45)
        form.addRow('地磁倾角(°)', self.spin_inc)

        self.spin_dec = QDoubleSpinBox()
        self.spin_dec.setRange(-180, 180)
        self.spin_dec.setValue(0)
        form.addRow('地磁偏角(°)', self.spin_dec)
        layout.addLayout(form)

        btn = QHBoxLayout()
        self.btn_run = QPushButton('运行变换')
        self.btn_close = QPushButton('关闭')
        self.btn_run.clicked.connect(self._run)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_run)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _selected_array(self):
        mw = self.main_window
        name = self.combo_field.currentText()
        ev = getattr(mw, 'evidence_layers', None) or {}
        if name in ev:
            return np.asarray(ev[name], dtype=np.float64)
        lt = getattr(mw, 'layer_tree', None)
        if lt is not None:
            try:
                for item in getattr(lt, '_layers', []):
                    if item.name == name and getattr(item, 'data', None) is not None:
                        return np.asarray(item.data, dtype=np.float64)
            except Exception:
                pass
        return None

    def _op_key(self):
        return {
            '垂向导数(VDR)': 'vdr',
            '向上延拓': 'upward',
            '向下延拓(阻尼)': 'downward',
            '磁法化极(RTP)': 'rtp',
            '倾角导数(TDR)': 'tdr',
        }[self.combo_op.currentText()]

    def _run(self):
        arr = self._selected_array()
        if arr is None:
            QMessageBox.information(self, '提示', '请先加载二维位场图层')
            return
        self.main_window.ml_controller.run_potential_field(
            self._op_key(), arr,
            height=self.spin_h.value(),
            alpha=self.spin_alpha.value(),
            inc=self.spin_inc.value(),
            dec=self.spin_dec.value())
