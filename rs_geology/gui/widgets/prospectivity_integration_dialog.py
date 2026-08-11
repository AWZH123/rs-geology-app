# -*- coding: utf-8 -*-
"""
知识驱动成矿预测集成对话框（阶段 1）。

支持三种证据集成方法：
  - WofE（证据权重法）：需要二值化证据层 + 已知矿点掩膜
  - AHP（层次分析法）：连续证据层加权综合，可等权或自定义判断矩阵
  - Fuzzy（模糊逻辑）：逐层隶属度 + 模糊算子聚合

计算在后台线程执行，结果作为有利度图加入图层，并缓存供已知矿点验证使用。
"""
from typing import Dict, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QComboBox, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QPushButton, QLabel, QTableWidget,
    QTableWidgetItem, QCheckBox, QPlainTextEdit, QMessageBox, QStackedWidget,
    QHeaderView,
)

from ...core.ml.integration import (
    run_wofe, run_ahp, run_fuzzy, build_fuzzy_configs,
)


class ProspectivityIntegrationDialog(QDialog):
    METHODS = ['WofE', 'AHP', 'Fuzzy']
    BIN_MODES = ['nonzero', 'le', 'ge', 'equal']
    BIN_MODE_CN = {'nonzero': '非零即证据', 'le': '≤ 阈值', 'ge': '≥ 阈值', 'equal': '等于值'}

    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.setWindowTitle("知识驱动成矿预测集成（WofE / AHP / Fuzzy）")
        self.resize(720, 560)
        self.main_window = main_window
        self.evidence_layers = getattr(main_window, 'evidence_layers', {}) or {}
        if not self.evidence_layers:
            QMessageBox.information(self, "提示",
                "尚未生成证据层。请先在「地球化学」页生成矢量→栅格证据层，"
                "或在 DEM 地形分析中生成地形证据层。")
        self._build_ui()
        self._refresh_wofe_table()
        self._on_method_changed(self.combo_method.currentText())

    # --------------------------------------------------------------- UI
    def _build_ui(self):
        root = QVBoxLayout(self)

        # 方法选择
        method_box = QHBoxLayout()
        method_box.addWidget(QLabel("集成方法："))
        self.combo_method = QComboBox()
        self.combo_method.addItems(self.METHODS)
        self.combo_method.currentTextChanged.connect(self._on_method_changed)
        method_box.addWidget(self.combo_method)
        method_box.addStretch(1)
        root.addLayout(method_box)

        # 中部：证据层 | 参数
        mid = QHBoxLayout()

        # 证据层多选
        ev_box = QGroupBox("证据层（多选）")
        ev_layout = QVBoxLayout(ev_box)
        self.list_evidence = QListWidget()
        self.list_evidence.setSelectionMode(QListWidget.MultiSelection)
        for name in self.evidence_layers:
            item = QListWidgetItem(name)
            self.list_evidence.addItem(item)
        self.list_evidence.itemSelectionChanged.connect(self._on_evidence_selection_changed)
        ev_layout.addWidget(self.list_evidence)
        mid.addWidget(ev_box, 1)

        # 参数区（按方法切换）
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_wofe_panel())   # index 0
        self.stack.addWidget(self._build_ahp_panel())    # index 1
        self.stack.addWidget(self._build_fuzzy_panel())  # index 2
        mid.addWidget(self.stack, 2)
        root.addLayout(mid)

        # 底部按钮
        btn_box = QHBoxLayout()
        self.btn_run = QPushButton("运行并生成有利度图")
        self.btn_run.clicked.connect(self._on_run)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.accept)
        btn_box.addWidget(self.btn_run)
        btn_box.addStretch(1)
        btn_box.addWidget(self.btn_close)
        root.addLayout(btn_box)

        # 状态提示
        self.label_status = QLabel("")
        self.label_status.setWordWrap(True)
        root.addWidget(self.label_status)

    def _build_wofe_panel(self) -> QGroupBox:
        box = QGroupBox("WofE 参数")
        v = QVBoxLayout(box)
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("先验概率:"))
        self.spin_prior = QDoubleSpinBox(); self.spin_prior.setRange(0.001, 0.999)
        self.spin_prior.setSingleStep(0.01); self.spin_prior.setValue(0.05)
        h1.addWidget(self.spin_prior)
        h1.addWidget(QLabel("最小 Contrast(0=不过滤):"))
        self.spin_min_contrast = QDoubleSpinBox(); self.spin_min_contrast.setRange(0.0, 10.0)
        self.spin_min_contrast.setSingleStep(0.1); self.spin_min_contrast.setValue(0.0)
        h1.addWidget(self.spin_min_contrast)
        v.addLayout(h1)

        v.addWidget(QLabel("逐层二值化规则（证据存在条件）："))
        self.table_wofe = QTableWidget(0, 3)
        self.table_wofe.setHorizontalHeaderLabels(["证据层", "证据存在条件", "阈值/值"])
        self.table_wofe.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table_wofe)
        v.addWidget(QLabel("提示：距断裂/距岩体等距离层用「≤ 阈值」(近=证据)；"
                           "岩性代码用「等于值」；接触带/分区用「非零即证据」。需先加载已知矿点。"))
        return box

    def _build_ahp_panel(self) -> QGroupBox:
        box = QGroupBox("AHP 参数")
        v = QVBoxLayout(box)
        self.check_ahp_norm = QCheckBox("综合前将各层归一化到 [0,1]")
        self.check_ahp_norm.setChecked(True)
        v.addWidget(self.check_ahp_norm)
        v.addWidget(QLabel("两两比较（可选，每行 'a/b: 重要倍数'，留空=等权）："))
        self.edit_ahp_cmp = QPlainTextEdit()
        self.edit_ahp_cmp.setPlainText("")
        self.edit_ahp_cmp.setMaximumHeight(120)
        v.addWidget(self.edit_ahp_cmp)
        v.addWidget(QLabel("例如：fault_dist/litho: 3  表示 断裂距离比岩性重要 3 倍。"))
        v.addStretch(1)
        return box

    def _build_fuzzy_panel(self) -> QGroupBox:
        box = QGroupBox("Fuzzy 参数")
        v = QVBoxLayout(box)
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("模糊算子:"))
        self.combo_fuzzy_op = QComboBox()
        self.combo_fuzzy_op.addItems(['gamma', 'min', 'max', 'product', 'sum', 'weighted'])
        h1.addWidget(self.combo_fuzzy_op)
        h1.addWidget(QLabel("gamma:"))
        self.spin_gamma = QDoubleSpinBox(); self.spin_gamma.setRange(0.0, 1.0)
        self.spin_gamma.setSingleStep(0.05); self.spin_gamma.setValue(0.5)
        h1.addWidget(self.spin_gamma)
        v.addLayout(h1)

        v.addWidget(QLabel("逐层隶属函数（自动从数据估计参数；「反转」= 高值表示不利）："))
        self.table_fuzzy = QTableWidget(0, 3)
        self.table_fuzzy.setHorizontalHeaderLabels(["证据层", "隶属函数", "反转(高值不利)"])
        self.table_fuzzy.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table_fuzzy)
        v.addStretch(1)
        return box

    # --------------------------------------------------------------- events
    def _selected_evidence(self) -> List[str]:
        return [item.text() for item in self.list_evidence.selectedItems()]

    def _on_method_changed(self, method: str):
        idx = {'WofE': 0, 'AHP': 1, 'Fuzzy': 2}.get(method, 0)
        self.stack.setCurrentIndex(idx)
        if method == 'WofE':
            self._refresh_wofe_table()

    def _on_evidence_selection_changed(self):
        if self.combo_method.currentText() == 'WofE':
            self._refresh_wofe_table()
        elif self.combo_method.currentText() == 'Fuzzy':
            self._refresh_fuzzy_table()

    def _refresh_wofe_table(self):
        names = self._selected_evidence()
        self.table_wofe.setRowCount(len(names))
        for i, name in enumerate(names):
            self.table_wofe.setItem(i, 0, QTableWidgetItem(name))
            combo = QComboBox()
            for m in self.BIN_MODES:
                combo.addItem(self.BIN_MODE_CN[m], m)
            # 默认：连续层用 le，离散层用 nonzero
            arr = self.evidence_layers.get(name)
            default = 'nonzero'
            if arr is not None:
                uniq = np_unique_finite(arr)
                if len(uniq) > 5:
                    default = 'le'
            combo.setCurrentIndex(self.BIN_MODES.index(default))
            self.table_wofe.setCellWidget(i, 1, combo)
            th = QDoubleSpinBox(); th.setRange(-1e9, 1e9); th.setDecimals(4)
            th.setValue(0.0)
            self.table_wofe.setCellWidget(i, 2, th)

    def _refresh_fuzzy_table(self):
        names = self._selected_evidence()
        self.table_fuzzy.setRowCount(len(names))
        for i, name in enumerate(names):
            self.table_fuzzy.setItem(i, 0, QTableWidgetItem(name))
            combo = QComboBox()
            combo.addItems(['linear', 'gaussian', 'sigmoid'])
            self.table_fuzzy.setCellWidget(i, 1, combo)
            inv = QCheckBox(); inv.setChecked(False)
            self.table_fuzzy.setCellWidget(i, 2, inv)

    # --------------------------------------------------------------- run
    def _on_run(self):
        method = self.combo_method.currentText()
        names = self._selected_evidence()
        if not names:
            QMessageBox.warning(self, "未选择证据层", "请在左侧至少选择一个证据层。")
            return
        layers = {n: self.evidence_layers[n] for n in names}
        mw = self.main_window

        if method == 'WofE':
            if getattr(mw, 'deposit_mask', None) is None:
                QMessageBox.warning(self, "缺少已知矿点",
                    "WofE 需要已知矿点。请先在成矿预测页点击「加载已知矿点」。")
                return
            specs = {}
            for i in range(self.table_wofe.rowCount()):
                n = self.table_wofe.item(i, 0).text()
                mode = self.table_wofe.cellWidget(i, 1).currentData()
                thr = self.table_wofe.cellWidget(i, 2).value()
                specs[n] = {'mode': mode, 'threshold': float(thr)}
            func = run_wofe
            args = (layers, mw.deposit_mask, specs, self.spin_prior.value(),
                    self.spin_min_contrast.value() or None)
            msg = "WofE 证据权重计算与后验概率合成中..."

        elif method == 'AHP':
            comp = self._parse_ahp_comparisons()
            func = run_ahp
            args = (layers, names, comp, self.check_ahp_norm.isChecked())
            msg = "AHP 加权综合中..."

        else:  # Fuzzy
            func_types, inverts = [], []
            for i in range(self.table_fuzzy.rowCount()):
                func_types.append(self.table_fuzzy.cellWidget(i, 1).currentText())
                inverts.append(self.table_fuzzy.cellWidget(i, 2).isChecked())
            configs = build_fuzzy_configs(layers, names, func_types, inverts)
            func = run_fuzzy
            args = (layers, configs, self.combo_fuzzy_op.currentText(), None,
                    self.spin_gamma.value())
            msg = "模糊逻辑隶属度与聚合中..."

        self.btn_run.setEnabled(False)
        self.label_status.setText("正在计算…")
        mw._run_in_worker(func, self._on_done, msg, *args)

    def _parse_ahp_comparisons(self) -> Optional[Dict[str, float]]:
        text = self.edit_ahp_cmp.toPlainText().strip()
        if not text:
            return None
        comp = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            sep = ':' if ':' in line else ('=' if '=' in line else None)
            if sep is None:
                continue
            pair, val = line.split(sep, 1)
            pair = pair.strip(); val = val.strip()
            try:
                comp[pair] = float(val)
            except ValueError:
                QMessageBox.warning(self, "格式错误",
                    f"无法解析比较项：{line}（应为 a/b: 3 形式）")
                return None
        return comp

    def _on_done(self, result: Dict):
        self.btn_run.setEnabled(True)
        mw = self.main_window
        pred = result.get('prediction')
        if pred is None:
            pred = result.get('favorability')
        method = result.get('method', '集成')
        if pred is None:
            self.label_status.setText("计算完成，但未返回有利度图。")
            return
        name = f"有利度图-{method}"
        mw._add_layer(name, 'index', pred)
        mw.canvas.display_index(pred, title=name)
        mw.last_prospectivity = (pred, name, method)
        # 文本报告
        lines = [f"方法: {method}", f"有利度图: {name}",
                 f"范围: [{float(np_min(pred)):.4f}, {float(np_max(pred)):.4f}]"]
        if method == 'WofE':
            from ...core.ml.weights_of_evidence import wofe_table
            tbl = wofe_table(result.get('weights', {}))
            lines.append("证据权重(Contrast / Studentized C):")
            for _, row in tbl.iterrows():
                lines.append(f"  {row['evidence']}: C={row['contrast']:.3f}, "
                             f"SC={row['std_contrast']:.2f}")
        elif method == 'AHP':
            crit = result.get('criteria', [])
            wts = result.get('weights', [])
            wdict = {c: round(float(w), 3) for c, w in zip(crit, wts)}
            lines.append(f"权重: {wdict}")
            lines.append(f"一致性 CR={result.get('cr', float('nan')):.3f} "
                         f"({'通过' if result.get('consistent') else '未通过'})")
        mw.ml_text.setText('\n'.join(lines))
        self.label_status.setText(f"已生成「{name}」，可在「已知矿点验证」中评估。")
        QMessageBox.information(self, "完成", f"已生成{name}并加入图层。")


def np_unique_finite(arr):
    import numpy as np
    a = np.asarray(arr, dtype=np.float32)
    return np.unique(a[np.isfinite(a)])


def np_min(arr):
    import numpy as np
    return np.nanmin(arr)


def np_max(arr):
    import numpy as np
    return np.nanmax(arr)
