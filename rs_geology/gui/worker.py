# -*- coding: utf-8 -*-
"""
后台工作线程
工作线程只返回 numpy 数组和元数据，Figure 在主线程创建。
"""

from PyQt5.QtCore import QThread, pyqtSignal, QMutex, QWaitCondition
import traceback
import logging

logger = logging.getLogger('rs_geology')


class WorkerThread(QThread):
    started = pyqtSignal(str)
    progress = pyqtSignal(int)
    info = pyqtSignal(str)
    result = pyqtSignal(object)
    error = pyqtSignal(str)
    finished_work = pyqtSignal()

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self._mutex = QMutex()
        self._wait_condition = QWaitCondition()
        self._is_running = True
        self._is_finished = False

    def is_running(self):
        self._mutex.lock()
        try:
            return self._is_running
        finally:
            self._mutex.unlock()

    def run(self):
        try:
            self.started.emit("开始处理...")
            result = self.func(*self.args, **self.kwargs)
            if self.is_running():
                self.result.emit(result)
        except Exception as e:
            err = traceback.format_exc()
            logger.error(err)
            if self.is_running():
                self.error.emit(str(e))
        finally:
            self._mutex.lock()
            self._is_finished = True
            self._mutex.unlock()
            self.finished_work.emit()

    def stop(self):
        """协作式取消：设置标志并等待线程自然结束，不使用 terminate()。"""
        self._mutex.lock()
        self._is_running = False
        is_finished = self._is_finished
        self._mutex.unlock()
        self._wait_condition.wakeAll()
        if not is_finished:
            self.wait(3000)
