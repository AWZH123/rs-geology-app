# -*- coding: utf-8 -*-
"""设置对话框：持久化用户偏好。"""

from pathlib import Path
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QSpinBox,
    QDialogButtonBox, QFileDialog, QGroupBox,
)
from ...config.config import APP_CONFIG, save_config, reload_config


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.resize(450, 300)
        self._build_ui()
        self._load_values()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        path_group = QGroupBox("目录")
        path_layout = QGridLayout(path_group)
        self.line_data_dir = QLineEdit()
        self.btn_data_dir = QPushButton("浏览...")
        self.line_export_dir = QLineEdit()
        self.btn_export_dir = QPushButton("浏览...")
        path_layout.addWidget(QLabel("默认数据目录:"), 0, 0)
        path_layout.addWidget(self.line_data_dir, 0, 1)
        path_layout.addWidget(self.btn_data_dir, 0, 2)
        path_layout.addWidget(QLabel("默认导出目录:"), 1, 0)
        path_layout.addWidget(self.line_export_dir, 1, 1)
        path_layout.addWidget(self.btn_export_dir, 1, 2)
        layout.addWidget(path_group)

        ui_group = QGroupBox("界面")
        ui_layout = QGridLayout(ui_group)
        self.combo_theme = QComboBox()
        self.combo_theme.addItems(['light', 'dark'])
        self.combo_log_level = QComboBox()
        self.combo_log_level.addItems(['DEBUG', 'INFO', 'WARNING', 'ERROR'])
        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(72, 300)
        ui_layout.addWidget(QLabel("主题:"), 0, 0)
        ui_layout.addWidget(self.combo_theme, 0, 1)
        ui_layout.addWidget(QLabel("日志级别:"), 1, 0)
        ui_layout.addWidget(self.combo_log_level, 1, 1)
        ui_layout.addWidget(QLabel("默认图 DPI:"), 2, 0)
        ui_layout.addWidget(self.spin_dpi, 2, 1)
        layout.addWidget(ui_group)

        self.btn_data_dir.clicked.connect(self._choose_data_dir)
        self.btn_export_dir.clicked.connect(self._choose_export_dir)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        layout.addStretch()

    def _load_values(self):
        self.line_data_dir.setText(str(APP_CONFIG.get('default_data_dir', Path.home())))
        self.line_export_dir.setText(str(APP_CONFIG.get('default_export_dir', Path.home())))
        theme = APP_CONFIG.get('theme', 'light')
        self.combo_theme.setCurrentText(theme)
        self.combo_log_level.setCurrentText(APP_CONFIG.get('log_level', 'INFO'))
        self.spin_dpi.setValue(APP_CONFIG.get('default_figure_dpi', 150))

    def _choose_data_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "选择默认数据目录", self.line_data_dir.text())
        if folder:
            self.line_data_dir.setText(folder)

    def _choose_export_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "选择默认导出目录", self.line_export_dir.text())
        if folder:
            self.line_export_dir.setText(folder)

    def _on_ok(self):
        APP_CONFIG['default_data_dir'] = self.line_data_dir.text()
        APP_CONFIG['default_export_dir'] = self.line_export_dir.text()
        APP_CONFIG['theme'] = self.combo_theme.currentText()
        APP_CONFIG['log_level'] = self.combo_log_level.currentText()
        APP_CONFIG['default_figure_dpi'] = self.spin_dpi.value()
        save_config()
        reload_config()
        self.accept()
