# -*- coding: utf-8 -*-
"""
规范成图对话框：选择制图类型（成矿有利度图 / 综合蚀变图 / 证据层概览），
配置图层与装饰（矿点/比例尺/指北针/经纬网），预览并导出 PNG / GeoTIFF。
"""

import numpy as np
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QComboBox,
    QPushButton, QCheckBox, QListWidget, QFileDialog, QMessageBox,
    QStackedWidget, QWidget,
)
from PyQt5.QtCore import Qt

from ...core.mapping.cartography import (
    make_prospectivity_map,
    make_publication_prospectivity,
    make_alteration_composite,
    make_evidence_overview,
    save_figure_png,
)
from ...core.evidence import save_layer_as_geotiff


_CMAPS = ['jet', 'rainbow', 'viridis', 'terrain', 'hot', 'coolwarm', 'Spectral_r']


class CartographyDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self._last_fig = None
        self.setWindowTitle('规范成图（阶段 1 收尾）')
        self.resize(540, 500)
        self._build_ui()
        self._on_type_changed(0)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel('制图类型'))
        self.combo_type = QComboBox()
        self.combo_type.addItems(['成矿有利度图', '综合蚀变图', '证据层概览'])
        self.combo_type.currentIndexChanged.connect(self._on_type_changed)
        layout.addWidget(self.combo_type)

        self.stack = QStackedWidget()

        # ---- 有利度面板 ----
        self.panel_prosp = QWidget()
        ppl = QGridLayout(self.panel_prosp)
        self.lbl_prosp = QLabel('来源：尚未生成有利度图')
        ppl.addWidget(self.lbl_prosp, 0, 0, 1, 2)
        ppl.addWidget(QLabel('叠加层（可选）'), 1, 0)
        self.combo_overlay = QComboBox()
        ppl.addWidget(self.combo_overlay, 1, 1)
        ppl.addWidget(QLabel('配色'), 2, 0)
        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(_CMAPS)
        ppl.addWidget(self.combo_cmap, 2, 1)
        self.stack.addWidget(self.panel_prosp)

        # 论文级排版开关（含靶区编号 + 概率直方图）
        self.chk_publish = QCheckBox('论文级排版（靶区编号 + 概率直方图）')
        ppl.addWidget(self.chk_publish, 3, 0, 1, 2)

        # ---- 综合蚀变面板 ----
        self.panel_alt = QWidget()
        apl = QGridLayout(self.panel_alt)
        apl.addWidget(QLabel('红（如铁染）'), 0, 0)
        self.combo_red = QComboBox()
        apl.addWidget(self.combo_red, 0, 1)
        apl.addWidget(QLabel('绿（如羟基）'), 1, 0)
        self.combo_green = QComboBox()
        apl.addWidget(self.combo_green, 1, 1)
        apl.addWidget(QLabel('蓝（如粘土）'), 2, 0)
        self.combo_blue = QComboBox()
        apl.addWidget(self.combo_blue, 2, 1)
        apl.addWidget(QLabel('提示：从图层树选择已生成的蚀变指数'), 3, 0, 1, 2)
        self.stack.addWidget(self.panel_alt)

        # ---- 证据概览面板 ----
        self.panel_over = QWidget()
        opl = QVBoxLayout(self.panel_over)
        opl.addWidget(QLabel('选择证据层（可多选）'))
        self.list_over = QListWidget()
        self.list_over.setSelectionMode(QListWidget.MultiSelection)
        opl.addWidget(self.list_over)
        self.stack.addWidget(self.panel_over)

        layout.addWidget(self.stack)

        # ---- 通用选项 ----
        opt = QHBoxLayout()
        self.chk_deposits = QCheckBox('叠加已知矿点')
        self.chk_scale = QCheckBox('比例尺')
        self.chk_scale.setChecked(True)
        self.chk_north = QCheckBox('指北针')
        self.chk_north.setChecked(True)
        self.chk_grat = QCheckBox('经纬网')
        opt.addWidget(self.chk_deposits)
        opt.addWidget(self.chk_scale)
        opt.addWidget(self.chk_north)
        opt.addWidget(self.chk_grat)
        layout.addLayout(opt)

        # ---- 按钮 ----
        btn = QHBoxLayout()
        self.btn_preview = QPushButton('预览')
        self.btn_png = QPushButton('保存 PNG')
        self.btn_tif = QPushButton('保存 GeoTIFF')
        self.btn_close = QPushButton('关闭')
        self.btn_preview.clicked.connect(self._preview)
        self.btn_png.clicked.connect(self._save_png)
        self.btn_tif.clicked.connect(self._save_tif)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_preview)
        btn.addWidget(self.btn_png)
        btn.addWidget(self.btn_tif)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    # ---------------------------------------------------------------- 数据
    def _layer_names(self):
        mw = self.main_window
        names = []
        for name, (_, layer_item) in mw.layer_tree._layers.items():
            if (layer_item.data_type in ('index', 'gray')
                    and layer_item.data is not None
                    and np.ndim(layer_item.data) == 2):
                names.append(name)
        for name in (getattr(mw, 'evidence_layers', None) or {}):
            names.append(f"[证据] {name}")
        return names

    def _get_layer_array(self, name):
        mw = self.main_window
        if name.startswith('[证据] '):
            return (getattr(mw, 'evidence_layers', None) or {}).get(name[len('[证据] '):])
        item = mw.layer_tree.get_layer(name)
        return item.data if item is not None else None

    def _on_type_changed(self, idx):
        self.stack.setCurrentIndex(idx)
        typ = self.combo_type.currentText()
        if typ == '成矿有利度图':
            mw = self.main_window
            lp = getattr(mw, 'last_prospectivity', None)
            if lp is not None:
                self.lbl_prosp.setText(f"来源：{lp[1]}（{lp[2]}）")
            else:
                self.lbl_prosp.setText('来源：尚未生成有利度图（请先训练 ML 或运行知识驱动集成）')
            names = ['（无）'] + self._layer_names()
            self.combo_overlay.clear()
            self.combo_overlay.addItems(names)
        elif typ == '综合蚀变图':
            names = self._layer_names()
            for cb in (self.combo_red, self.combo_green, self.combo_blue):
                cb.clear()
                cb.addItems(names)
        else:
            self.list_over.clear()
            self.list_over.addItems(self._layer_names())

    # ---------------------------------------------------------------- 出图
    def _build_figure(self):
        mw = self.main_window
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        deposit_points = mw.deposit_points if self.chk_deposits.isChecked() else None
        sb, na, gr = self.chk_scale.isChecked(), self.chk_north.isChecked(), self.chk_grat.isChecked()
        typ = self.combo_type.currentText()

        if typ == '成矿有利度图':
            lp = getattr(mw, 'last_prospectivity', None)
            if lp is None:
                raise ValueError('尚未生成有利度图（请先训练 ML 预测图或运行知识驱动集成）')
            prob, name, method = lp
            overlay = None
            ov = self.combo_overlay.currentText()
            if ov and ov != '（无）':
                overlay = self._get_layer_array(ov)
            targets = self._targets()
            if self.chk_publish.isChecked() and targets:
                return make_publication_prospectivity(
                    prob, grid=grid, title=f'{name}（{method}）',
                    cmap=self.combo_cmap.currentText(),
                    deposit_points=deposit_points, scale_bar=sb,
                    north_arrow=na, graticule=gr, overlay=overlay,
                    targets=targets)
            return make_prospectivity_map(
                prob, grid=grid, title=f'{name}（{method}）',
                cmap=self.combo_cmap.currentText(),
                deposit_points=deposit_points, scale_bar=sb,
                north_arrow=na, graticule=gr, overlay=overlay,
                targets=targets)

        elif typ == '综合蚀变图':
            rn, gn, bn = (self.combo_red.currentText(),
                          self.combo_green.currentText(),
                          self.combo_blue.currentText())
            if not (rn and gn and bn):
                raise ValueError('请为综合蚀变图选择红/绿/蓝三个图层')
            r, g, b = (self._get_layer_array(rn),
                       self._get_layer_array(gn),
                       self._get_layer_array(bn))
            return make_alteration_composite(
                r, g, b, grid=grid, title='综合蚀变图',
                deposit_points=deposit_points, scale_bar=sb,
                north_arrow=na, graticule=gr)
        else:
            names = [self.list_over.item(i).text()
                     for i in range(self.list_over.count())
                     if self.list_over.item(i).isSelected()]
            if not names:
                raise ValueError('请至少选择一个证据层')
            layers = {n: self._get_layer_array(n) for n in names}
            return make_evidence_overview(
                layers, grid=grid, title='证据层概览',
                scale_bar=sb, north_arrow=na, graticule=gr)

    def _targets(self):
        """取当前会话的找矿靶区（来自批处理②靶区圈定与排序）。"""
        return getattr(self.main_window, 'last_targets', None)

    def _single_map_array(self):
        """返回可导出单张 GeoTIFF 的 2D 数组（仅有利度图支持）。"""
        typ = self.combo_type.currentText()
        if typ == '成矿有利度图':
            lp = getattr(self.main_window, 'last_prospectivity', None)
            return lp[0] if lp is not None else None
        return None

    def _preview(self):
        try:
            fig = self._build_figure()
        except Exception as e:
            QMessageBox.critical(self, '出图失败', str(e))
            return
        self._last_fig = fig
        # 复用 MLController 的弹窗渲染（其 main_window 已持有）
        self.main_window.ml_controller._show_figure_dialog(fig, title=self.combo_type.currentText())

    def _save_png(self):
        if self._last_fig is None:
            QMessageBox.information(self, '提示', '请先点击「预览」生成图件')
            return
        path, _ = QFileDialog.getSaveFileName(
            self, '保存 PNG', 'map.png', 'PNG (*.png)')
        if path:
            save_figure_png(self._last_fig, path)
            QMessageBox.information(self, '已保存', f'已保存:\n{path}')

    def _save_tif(self):
        arr = self._single_map_array()
        if arr is None:
            QMessageBox.information(self, '提示',
                                    '仅「成矿有利度图」支持导出单张 GeoTIFF；'
                                    '综合蚀变图/证据概览请导出 PNG。')
            return
        mw = self.main_window
        grid = getattr(mw, 'evidence_grid', None)
        if grid is None:
            QMessageBox.warning(self, '无统一网格', '缺少统一网格，无法导出带坐标的 GeoTIFF。')
            return
        path, _ = QFileDialog.getSaveFileName(
            self, '保存 GeoTIFF', 'prospectivity.tif', 'GeoTIFF (*.tif *.TIF)')
        if path:
            save_layer_as_geotiff(np.asarray(arr, dtype=np.float32), grid, path)
            QMessageBox.information(self, '已保存', f'已保存:\n{path}')
