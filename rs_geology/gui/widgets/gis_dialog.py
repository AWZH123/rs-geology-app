# -*- coding: utf-8 -*-
"""
GIS 叠置分析对话框：选择两个矢量层并应用 intersect/union/clip 或专属性分析。
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QComboBox, QLineEdit, QMessageBox,
)
from PyQt5.QtCore import Qt


class GisOverlayDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('GIS 叠置分析')
        self.resize(420, 240)
        self._build_ui()

    def _vector_names(self):
        mw = self.main_window
        names = list((getattr(mw, 'vector_layers', None) or {}).keys())
        if not names:  # 回退：从 layer_tree 找矢量图层
            lt = getattr(mw, 'layer_tree', None)
            try:
                for item in getattr(lt, '_layers', []):
                    if getattr(item, 'geometry', None) is not None:
                        names.append(item.name)
            except Exception:
                pass
        return names

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('选择两个矢量层（如地质单元面 + 矿点）进行叠置或专属性分析。'))
        form = QFormLayout()
        self.combo_a = QComboBox()
        self.combo_b = QComboBox()
        for n in self._vector_names():
            self.combo_a.addItem(n); self.combo_b.addItem(n)
        if self.combo_a.count() == 0:
            self.combo_a.addItem('（无矢量层）'); self.combo_b.addItem('（无矢量层）')
        form.addRow('图层 A', self.combo_a)
        form.addRow('图层 B', self.combo_b)
        self.combo_op = QComboBox()
        self.combo_op.addItems(['交集 intersect', '并集 union', '裁剪 clip',
                                '专属性分析（A=单元, B=矿点）'])
        form.addRow('操作', self.combo_op)
        self.edit_unit = QLineEdit('unit')
        form.addRow('单元名列', self.edit_unit)
        layout.addLayout(form)

        btn = QHBoxLayout()
        self.btn_run = QPushButton('运行')
        self.btn_close = QPushButton('关闭')
        self.btn_run.clicked.connect(self._run)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_run)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _get_gdf(self, name):
        mw = self.main_window
        vl = getattr(mw, 'vector_layers', None) or {}
        if name in vl:
            return vl[name]
        return None

    def _op_key(self):
        return {
            '交集 intersect': 'intersection',
            '并集 union': 'union',
            '裁剪 clip': 'clip',
            '专属性分析（A=单元, B=矿点）': 'exclusivity',
        }[self.combo_op.currentText()]

    def _run(self):
        gdf_a = self._get_gdf(self.combo_a.currentText())
        gdf_b = self._get_gdf(self.combo_b.currentText())
        if gdf_a is None or gdf_b is None:
            QMessageBox.information(self, '提示', '请先加载两个矢量层（建议 A=地质单元面, B=矿点）')
            return
        self.main_window.ml_controller.run_gis_overlay(
            self._op_key(), gdf_a, gdf_b, unit_col=self.edit_unit.text())
