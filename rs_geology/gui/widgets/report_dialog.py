# -*- coding: utf-8 -*-
"""综合预测报告预览对话框：显示自包含 HTML 并支持保存为 .html。"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QMessageBox,
    QTextBrowser,
)

from ...core.reporting.report import export_report_html


class ReportPreviewDialog(QDialog):
    def __init__(self, html: str, parent=None):
        super().__init__(parent)
        self._html = html
        self.setWindowTitle('综合预测报告（阶段1收尾）')
        self.resize(860, 660)
        layout = QVBoxLayout(self)

        self.browser = QTextBrowser()
        self.browser.setHtml(html)
        self.browser.setOpenExternalLinks(False)
        layout.addWidget(self.browser)

        btn = QHBoxLayout()
        self.btn_save = QPushButton('保存 HTML')
        self.btn_close = QPushButton('关闭')
        self.btn_save.clicked.connect(self._save)
        self.btn_close.clicked.connect(self.reject)
        btn.addWidget(self.btn_save)
        btn.addWidget(self.btn_close)
        layout.addLayout(btn)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, '保存报告', 'prospectivity_report.html', 'HTML (*.html)')
        if path:
            export_report_html(self._html, path)
            QMessageBox.information(self, '已保存', f'已保存:\n{path}')
