# -*- coding: utf-8 -*-
"""程序入口。"""

import sys
import logging
from PyQt5.QtWidgets import QApplication

from rs_geology.config.config import setup_logging
from rs_geology.gui.main_window import MainWindow


def main():
    setup_logging()
    logging.getLogger('rs_geology').info("启动遥感地质学专业软件 v2.0")
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
