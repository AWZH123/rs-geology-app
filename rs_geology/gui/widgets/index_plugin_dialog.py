# -*- coding: utf-8 -*-
"""
自定义矿物指数插件对话框。

把研究区 ASTER/WorldView/Landsat 等的矿物指数公式固化进 IndexLibrary，
落盘到 ~/.rs_geology/plugins/indices/*.json，并支持热加载到主界面指数下拉框。
"""
from typing import Callable, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout, QLineEdit,
    QPlainTextEdit, QLabel, QPushButton, QListWidget, QListWidgetItem,
    QCheckBox, QDialogButtonBox, QMessageBox, QFrame,
)

from ...core.rs_algorithms.indices import IndexLibrary
from ...core.rs_algorithms.band_math import safe_eval_expr


class CustomIndexPluginDialog(QDialog):
    """自定义矿物指数插件：浏览 / 编辑 / 删除 / 预览。"""

    SOURCES = [
        'Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM',
        'Sentinel-2 MSI', 'ASTER', 'WorldView',
    ]

    def __init__(self, parent=None, main_window=None,
                 on_saved: Optional[Callable[[], None]] = None):
        super().__init__(parent)
        self.setWindowTitle("自定义矿物指数插件")
        self.resize(760, 540)
        self.main_window = main_window
        self.on_saved = on_saved

        self._plugin_dir = IndexLibrary.get_user_plugin_dir()
        self._build_ui()
        self._populate_lists()
        self._validate()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        outer = QVBoxLayout(self)

        # 上下结构：上为左右分栏，下为按钮
        root = QHBoxLayout()

        # ---- 左：已加载插件 + 内置（只读）----
        left = QVBoxLayout()
        plugin_box = QGroupBox("已加载的自定义指数（可删除）")
        pv = QVBoxLayout(plugin_box)
        self.list_plugins = QListWidget()
        self.list_plugins.currentItemChanged.connect(self._on_plugin_selected)
        pv.addWidget(self.list_plugins)

        builtin_box = QGroupBox("内置指数（只读参考）")
        bv = QVBoxLayout(builtin_box)
        self.list_builtin = QListWidget()
        self.list_builtin.setDisabled(True)
        for key, cn, _ in IndexLibrary.list_indices(None):
            self.list_builtin.addItem(f"{cn} ({key})")
        bv.addWidget(self.list_builtin)

        left.addWidget(plugin_box, 3)
        left.addWidget(builtin_box, 2)
        root.addLayout(left, 1)

        # ---- 右：编辑表单 ----
        right = QVBoxLayout()
        form_box = QGroupBox("新建 / 编辑自定义矿物指数")
        form = QFormLayout(form_box)

        self.edit_key = QLineEdit()
        self.edit_key.setPlaceholderText("例如 study_alunite（唯一标识，勿与内置重复）")
        form.addRow("指数 key：", self.edit_key)

        self.edit_expr = QLineEdit()
        self.edit_expr.setPlaceholderText("例如 B6 / B4  或  (B5 + B7) / B6")
        self.edit_expr.textChanged.connect(self._validate)
        self.edit_key.textChanged.connect(self._validate)
        form.addRow("公式 expr：", self.edit_expr)

        self.label_validation = QLabel("")
        self.label_validation.setWordWrap(True)
        form.addRow("校验：", self.label_validation)

        self.edit_name_cn = QLineEdit()
        self.edit_name_cn.setPlaceholderText("例如 研究区明矾石指数")
        form.addRow("中文名：", self.edit_name_cn)

        self.edit_desc = QPlainTextEdit()
        self.edit_desc.setMaximumHeight(52)
        self.edit_desc.setPlaceholderText("公式地质含义说明，如：ASTER 明矾石 Al-OH 2165/1650 nm")
        form.addRow("说明：", self.edit_desc)

        # 适用数据源
        src_box = QGroupBox("适用数据源（决定波段词表与界面归属）")
        src_layout = QHBoxLayout(src_box)
        self.src_checks = {}
        for s in self.SOURCES:
            cb = QCheckBox(s)
            cb.toggled.connect(self._on_source_toggled)
            self.src_checks[s] = cb
            src_layout.addWidget(cb)
        form.addRow(src_box)

        self.label_bands = QLabel("")
        self.label_bands.setWordWrap(True)
        self.label_bands.setStyleSheet("color: #666;")
        form.addRow("可用波段：", self.label_bands)

        self.check_overwrite = QCheckBox("覆盖同名 key")
        form.addRow(self.check_overwrite)

        right.addWidget(form_box)
        right.addStretch(1)
        root.addLayout(right, 1)

        outer.addLayout(root)

        # ---- 底部按钮 ----
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        outer.addWidget(sep)

        btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("保存并热加载")
        self.btn_delete = QPushButton("删除选中")
        self.btn_preview = QPushButton("预览计算")
        self.btn_close = QPushButton("关闭")
        btn_layout.addWidget(self.btn_save)
        btn_layout.addWidget(self.btn_delete)
        btn_layout.addWidget(self.btn_preview)
        btn_layout.addStretch(1)
        btn_layout.addWidget(self.btn_close)

        self.btn_save.clicked.connect(self._on_save)
        self.btn_delete.clicked.connect(self._on_delete)
        self.btn_preview.clicked.connect(self._on_preview)
        self.btn_close.clicked.connect(self.accept)

        outer.addLayout(btn_layout)

    # --------------------------------------------------------------- helpers
    def _selected_source(self) -> Optional[str]:
        checked = [s for s, cb in self.src_checks.items() if cb.isChecked()]
        return checked[0] if checked else None

    def _on_source_toggled(self, _=None):
        src = self._selected_source()
        if src and src in IndexLibrary.BAND_VOCAB:
            self.label_bands.setText("，".join(IndexLibrary.BAND_VOCAB[src]))
        else:
            self.label_bands.setText("（勾选数据源后显示可用波段）")
        self._validate()

    def _populate_lists(self):
        self.list_plugins.clear()
        for key, defn, _file in IndexLibrary.list_plugin_indices(self._plugin_dir):
            cn = defn.get('name_cn', key)
            item = QListWidgetItem(f"{cn} ({key})")
            item.setData(Qt.UserRole, key)
            self.list_plugins.addItem(item)

    def _on_plugin_selected(self, current, _prev):
        if current is None:
            return
        key = current.data(Qt.UserRole)
        defn = IndexLibrary.get_def(key)
        if not defn:
            return
        self.edit_key.setText(key)
        self.edit_expr.setText(defn.get('expr', ''))
        self.edit_name_cn.setText(defn.get('name_cn', key))
        self.edit_desc.setPlainText(defn.get('desc', ''))
        for s, cb in self.src_checks.items():
            cb.setChecked(s in defn.get('applicable', []))
        self.check_overwrite.setChecked(True)

    # --------------------------------------------------------------- validate
    def _validate(self):
        expr = self.edit_expr.text().strip()
        key = self.edit_key.text().strip()
        source = self._selected_source()
        ok = True
        if not key:
            ok = False
        diag = {'ok': False, 'error': '', 'referenced_bands': []}
        if expr:
            diag = IndexLibrary.validate_index_expr(expr, source=source)
        else:
            diag = {'ok': False, 'error': '公式不能为空', 'referenced_bands': []}

        if diag['ok'] and key:
            self.label_validation.setStyleSheet("color: #1a7f37;")
            bands = "、".join(diag['referenced_bands'])
            self.label_validation.setText(f"✓ 公式合法（引用波段：{bands}）")
            self.btn_save.setEnabled(True)
        else:
            self.label_validation.setStyleSheet("color: #b00020;")
            msg = diag['error'] or '请填写公式'
            self.label_validation.setText(f"✗ {msg}")
            # 仅当无公式/无 key 时禁用保存；有错误提示但不误伤
            self.btn_save.setEnabled(bool(key) and diag['ok'])

    # --------------------------------------------------------------- actions
    def _on_save(self):
        key = self.edit_key.text().strip()
        expr = self.edit_expr.text().strip()
        name_cn = self.edit_name_cn.text().strip()
        desc = self.edit_desc.toPlainText().strip()
        applicable = [s for s, cb in self.src_checks.items() if cb.isChecked()]
        overwrite = self.check_overwrite.isChecked()

        if not key:
            QMessageBox.warning(self, "缺少 key", "请填写指数 key。")
            return
        if not expr:
            QMessageBox.warning(self, "缺少公式", "请填写公式 expr。")
            return
        if not applicable:
            QMessageBox.warning(self, "缺少数据源", "请至少勾选一个适用数据源。")
            return

        try:
            path = IndexLibrary.write_plugin_index(
                key, expr, name_cn, desc, applicable,
                plugin_file=self._plugin_dir / 'custom_indices.json',
                overwrite=overwrite)
            IndexLibrary.reload_plugins(reset=True)
        except ValueError as e:
            QMessageBox.warning(self, "保存失败", str(e))
            return

        self._populate_lists()
        if self.on_saved:
            try:
                self.on_saved()
            except Exception as e:  # 刷新界面失败不应吞掉保存结果
                QMessageBox.information(self, "已保存",
                    f"已固化到 {path.name}，但界面刷新失败：{e}")
                return
        QMessageBox.information(self, "已保存",
            f"自定义指数「{key}」已固化并热加载，可在主界面指数下拉框选择计算。\n文件：{path}")

    def _on_delete(self):
        item = self.list_plugins.currentItem()
        if item is None:
            QMessageBox.information(self, "未选择", "请在左侧选择要删除的自定义指数。")
            return
        key = item.data(Qt.UserRole)
        ok = QMessageBox.question(self, "确认删除",
            f"确定删除自定义指数「{key}」？该操作会同步更新磁盘插件文件。",
            QMessageBox.Yes | QMessageBox.No)
        if ok != QMessageBox.Yes:
            return
        removed = IndexLibrary.remove_plugin_index(key)
        if removed:
            IndexLibrary.reload_plugins(reset=True)
            self._populate_lists()
            if self.on_saved:
                try:
                    self.on_saved()
                except Exception:
                    pass
            QMessageBox.information(self, "已删除", f"已删除「{key}」。")
        else:
            QMessageBox.warning(self, "删除失败", f"未找到「{key}」。")

    def _on_preview(self):
        if self.main_window is None or getattr(self.main_window, 'rs_data', None) is None:
            QMessageBox.information(self, "无法预览",
                "请先在遥感页加载一幅多波段影像，再点预览计算。")
            return
        rs_data = self.main_window.rs_data
        expr = self.edit_expr.text().strip()
        if not expr:
            QMessageBox.warning(self, "缺少公式", "请先填写公式 expr。")
            return
        diag = IndexLibrary.validate_index_expr(expr, source=rs_data.source)
        if not diag['ok']:
            QMessageBox.warning(self, "公式不合法", diag['error'])
            return
        missing = [b for b in diag['referenced_bands'] if b not in rs_data.names]
        if missing:
            ans = QMessageBox.question(
                self, "波段缺失",
                f"当前影像缺少波段 {', '.join(missing)}。仍以现有波段计算（缺失波段按 0 处理）？",
                QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        try:
            arr = safe_eval_expr(rs_data, expr)
        except Exception as e:
            QMessageBox.critical(self, "计算失败", f"表达式计算失败：{e}")
            return
        name = f"自定义指数-{self.edit_key.text().strip() or 'preview'}"
        self.main_window._add_layer(name, 'index', arr)
        self.main_window.canvas.display_index(arr, title=name)
        QMessageBox.information(self, "预览完成", f"已在画布显示「{name}」。")
