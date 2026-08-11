# -*- coding: utf-8 -*-
"""
工作流复现 / 项目配置对话框：保存当前会话配置为 JSON，或加载已有配置复现。
"""

import os
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog, QMessageBox,
)
from PyQt5.QtCore import Qt


class ProjectDialog(QDialog):
    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('工作流复现（项目配置）')
        self.resize(380, 160)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('保存当前证据层角色 / 模型参数 / 采样与阈值配置，'
                               '或加载配置以复现工作流。'))

        btn = QHBoxLayout()
        self.btn_save = QPushButton('保存项目')
        self.btn_load = QPushButton('加载项目')
        self.btn_close = QPushButton('关闭')
        self.btn_save.clicked.connect(self._save)
        self.btn_load.clicked.connect(self._load)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_save)
        btn.addWidget(self.btn_load)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, '保存项目配置', '',
                                              'JSON 文件 (*.json)')
        if path:
            self._do_save(path)

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, '加载项目配置', '',
                                             'JSON 文件 (*.json)')
        if path:
            self._do_load(path)

    def _do_save(self, path: str):
        try:
            self.main_window.ml_controller.save_project_config(path)
            QMessageBox.information(self, '已保存', f'项目配置已写入：\n{path}')
        except Exception as e:
            QMessageBox.critical(self, '保存失败', str(e))

    def _do_load(self, path: str):
        if not os.path.exists(path):
            QMessageBox.information(self, '提示', '文件不存在')
            return
        try:
            self.main_window.ml_controller.load_project_config(path)
            QMessageBox.information(self, '已加载', f'已加载项目配置：\n{path}')
        except Exception as e:
            QMessageBox.critical(self, '加载失败', str(e))
