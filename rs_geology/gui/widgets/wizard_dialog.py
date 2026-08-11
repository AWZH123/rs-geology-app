# -*- coding: utf-8 -*-
"""课题任务向导对话框：选择模板 -> 填输入 -> 一键运行 -> 查看产物。"""

import traceback
from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QComboBox, QLineEdit, QPushButton, QRadioButton,
                             QButtonGroup, QTextEdit, QMessageBox, QFileDialog)
from PyQt5.QtCore import Qt

from rs_geology.core.workflow_templates import TEMPLATES, build_workflow


class WizardDialog(QDialog):
    """引导式课题任务向导。"""

    def __init__(self, main_window=None, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.setWindowTitle('课题任务向导')
        self.resize(680, 560)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('① 选择课题任务模板：'))
        self.combo_template = QComboBox()
        for key, tpl in TEMPLATES.items():
            self.combo_template.addItem(tpl['name'], key)
        self.combo_template.currentIndexChanged.connect(self._on_template_changed)
        layout.addWidget(self.combo_template)

        self.label_desc = QLabel()
        self.label_desc.setWordWrap(True)
        self.label_desc.setStyleSheet('color:#555;')
        layout.addWidget(self.label_desc)

        self.radio_sample = QRadioButton('使用内置示例数据（自动生成，无需自备）')
        self.radio_folder = QRadioButton('使用本地文件夹（需含 Landsat/多波段影像）')
        self.radio_sample.setChecked(True)
        self.bg = QButtonGroup(self)
        self.bg.addButton(self.radio_sample)
        self.bg.addButton(self.radio_folder)
        layout.addWidget(self.radio_sample)
        layout.addWidget(self.radio_folder)

        h_folder = QHBoxLayout()
        self.edit_folder = QLineEdit()
        self.btn_folder = QPushButton('浏览...')
        self.btn_folder.clicked.connect(self._browse_folder)
        h_folder.addWidget(self.edit_folder)
        h_folder.addWidget(self.btn_folder)
        layout.addLayout(h_folder)

        h_out = QHBoxLayout()
        self.edit_out = QLineEdit('outputs/wizard')
        self.btn_out = QPushButton('输出目录')
        self.btn_out.clicked.connect(self._browse_out)
        h_out.addWidget(self.edit_out)
        h_out.addWidget(self.btn_out)
        layout.addLayout(h_out)

        self.btn_run = QPushButton('② 运行任务')
        self.btn_run.clicked.connect(self._run)
        layout.addWidget(self.btn_run)

        self.text_log = QTextEdit()
        self.text_log.setReadOnly(True)
        layout.addWidget(self.text_log)

        self._on_template_changed(0)

    def _on_template_changed(self, idx):
        key = self.combo_template.currentData()
        tpl = TEMPLATES.get(key, {})
        self.label_desc.setText(tpl.get('description', ''))

    def _browse_folder(self):
        d = QFileDialog.getExistingDirectory(self, '选择数据文件夹')
        if d:
            self.edit_folder.setText(d)

    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, '选择输出目录')
        if d:
            self.edit_out.setText(d)

    def _collect_inputs(self):
        key = self.combo_template.currentData()
        out_dir = self.edit_out.text().strip() or 'outputs/wizard'
        use_sample = self.radio_sample.isChecked()
        folder = self.edit_folder.text().strip()
        return key, out_dir, use_sample, folder

    def _run(self):
        try:
            key, out_dir, use_sample, folder = self._collect_inputs()
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            wf = build_workflow(key, {'output_dir': str(out_path)})
            if use_sample and key != 'comprehensive_prediction_trinity':
                from rs_geology.core.sample_data import generate_sample_data_package
                pkg = generate_sample_data_package(out_path / 'sample_input')
                wf.inputs['folder'] = str(pkg['raster'].parent)
            self.text_log.append(f'开始运行：{TEMPLATES[key]["name"]}')
            ctx = wf.run(progress_callback=lambda i, n, s: self.text_log.append(f'[{i}/{n}] {s}'))
            self._show_results(ctx, out_path)
        except Exception as e:
            self.text_log.append(f'运行失败：{e}')
            self.text_log.append(traceback.format_exc())
            QMessageBox.critical(self, '运行失败', str(e))

    def _show_results(self, ctx, out_path):
        self.text_log.append('运行完成。产物目录：' + str(out_path))
        files = sorted([str(p) for p in out_path.rglob('*') if p.is_file()])
        for f in files:
            self.text_log.append('  • ' + f)
        if self.main_window is not None and hasattr(self.main_window, 'refresh_layers'):
            try:
                self.main_window.refresh_layers()
            except Exception:
                pass
