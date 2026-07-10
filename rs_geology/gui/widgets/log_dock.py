# -*- coding: utf-8 -*-
"""日志/输出 Dock 窗口。"""

from PyQt5.QtWidgets import QDockWidget, QTextEdit, QWidget, QVBoxLayout
from PyQt5.QtCore import Qt
import logging


class QLogHandler(logging.Handler):
    def __init__(self, text_edit):
        super().__init__()
        self.text_edit = text_edit

    def emit(self, record):
        try:
            msg = self.format(record)
            # 防止 QTextEdit 已被销毁（测试环境常见）
            if self.text_edit and self.text_edit.isVisible():
                self.text_edit.append(msg)
        except RuntimeError:
            pass


class LogDockWidget(QDockWidget):
    def __init__(self, parent=None):
        super().__init__("日志", parent)
        self.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.setWidget(self.text_edit)

        self.log_handler = QLogHandler(self.text_edit)
        self.log_handler.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(name)s: %(message)s'))

        root_logger = logging.getLogger('rs_geology')
        root_logger.addHandler(self.log_handler)

    def append(self, message: str):
        self.text_edit.append(message)

    def clear(self):
        self.text_edit.clear()
