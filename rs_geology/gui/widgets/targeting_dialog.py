# -*- coding: utf-8 -*-
"""
找矿靶区圈定与排序对话框：设置阈值/最小面积/排序方式，预览靶区图与排名表，
导出靶区 CSV 与 PNG。
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QDoubleSpinBox, QSpinBox, QComboBox, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox,
)

from ...core.ml.targeting import targets_to_csv, plot_targets


class TargetingDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('找矿靶区圈定与排序')
        self.resize(620, 560)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        opt = QGridLayout()
        opt.addWidget(QLabel('概率阈值'), 0, 0)
        self.spin_thr = QDoubleSpinBox()
        self.spin_thr.setRange(0.5, 0.98)
        self.spin_thr.setSingleStep(0.01)
        self.spin_thr.setValue(0.70)
        opt.addWidget(self.spin_thr, 0, 1)
        opt.addWidget(QLabel('最小面积(像元)'), 1, 0)
        self.spin_area = QSpinBox()
        self.spin_area.setRange(1, 5000)
        self.spin_area.setValue(10)
        opt.addWidget(self.spin_area, 1, 1)
        opt.addWidget(QLabel('排序方式'), 2, 0)
        self.combo_method = QComboBox()
        self.combo_method.addItems(['均值概率', '最大概率', '面积', '综合得分'])
        opt.addWidget(self.combo_method, 2, 1)
        layout.addLayout(opt)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['排名', '编号', '中心X', '中心Y', '面积(km²)'])
        layout.addWidget(self.table)

        btn = QHBoxLayout()
        self.btn_preview = QPushButton('预览/生成')
        self.btn_csv = QPushButton('保存 CSV')
        self.btn_png = QPushButton('保存 PNG')
        self.btn_close = QPushButton('关闭')
        self.btn_preview.clicked.connect(self._preview)
        self.btn_csv.clicked.connect(self._save_csv)
        self.btn_png.clicked.connect(self._save_png)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_preview)
        btn.addWidget(self.btn_csv)
        btn.addWidget(self.btn_png)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _method_key(self):
        return {0: 'mean_prob', 1: 'max_prob', 2: 'area', 3: 'score'}[
            self.combo_method.currentIndex()]

    def _preview(self):
        mw = self.main_window
        try:
            targets = mw.ml_controller.run_targeting(
                threshold=self.spin_thr.value(),
                min_area_px=self.spin_area.value(),
                method=self._method_key())
        except Exception as e:
            QMessageBox.critical(self, '靶区提取失败', str(e))
            return
        self._fill_table(targets)
        fig = getattr(mw, 'last_targets_fig', None)
        if fig is not None:
            mw.ml_controller._show_figure_dialog(fig, title='找矿靶区圈定与排序')

    def _fill_table(self, targets):
        self.table.setRowCount(len(targets))
        for i, t in enumerate(targets):
            self.table.setItem(i, 0, QTableWidgetItem(str(t.get('rank', i + 1))))
            self.table.setItem(i, 1, QTableWidgetItem(str(t['id'])))
            self.table.setItem(i, 2, QTableWidgetItem(f"{t['cx']:.5f}"))
            self.table.setItem(i, 3, QTableWidgetItem(f"{t['cy']:.5f}"))
            self.table.setItem(i, 4, QTableWidgetItem(
                f"{t['area_km2']:.4f}" if t.get('area_km2') is not None else '—'))

    def _save_csv(self):
        mw = self.main_window
        targets = getattr(mw, 'last_targets', None)
        if not targets:
            QMessageBox.information(self, '提示', '请先预览/生成靶区')
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存靶区表', 'targets.csv', 'CSV (*.csv)')
        if path:
            targets_to_csv(targets, path)
            QMessageBox.information(self, '已保存', f'已保存:\n{path}')

    def _save_png(self):
        mw = self.main_window
        fig = getattr(mw, 'last_targets_fig', None)
        if fig is None:
            QMessageBox.information(self, '提示', '请先预览/生成靶区')
            return
        from ...core.mapping.cartography import save_figure_png
        path, _ = QFileDialog.getSaveFileName(self, '保存 PNG', 'targets.png', 'PNG (*.png)')
        if path:
            save_figure_png(fig, path)
            QMessageBox.information(self, '已保存', f'已保存:\n{path}')
