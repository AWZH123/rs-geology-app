# -*- coding: utf-8 -*-
"""
直方图面板：实时显示当前图层的像素分布。
"""

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QSizePolicy
from PyQt5.QtCore import pyqtSignal
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import logging

logger = logging.getLogger('rs_geology')


class HistogramWidget(QWidget):
    stretchChanged = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("直方图")
        self.figure = Figure(figsize=(4, 3), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.canvas)

        self._current_data = None
        self._current_type = None

    def update_from_layer(self, layer_item):
        """根据图层项更新直方图。"""
        self.axes.clear()
        self._current_data = layer_item.data
        self._current_type = layer_item.data_type

        if self._current_data is None:
            self.axes.set_title("无数据")
            self.canvas.draw_idle()
            return

        data = np.asarray(self._current_data)
        title = layer_item.name

        if self._current_type == 'rgb':
            self._plot_rgb_histogram(data, title)
        elif self._current_type in ('gray', 'index'):
            self._plot_single_histogram(data, title)
        elif self._current_type == 'classification':
            self._plot_classification_histogram(data, title)
        else:
            self.axes.set_title(f"{title} (不支持)")

        self.canvas.draw_idle()

    def _plot_single_histogram(self, data, title):
        valid = data[np.isfinite(data)]
        if valid.size == 0:
            self.axes.set_title(f"{title}: 无有效数据")
            return
        vmin, vmax = np.nanpercentile(data, [2, 98])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = float(valid.min()), float(valid.max())
        bins = min(256, max(20, int(valid.size ** 0.5 / 10)))
        self.axes.hist(valid.ravel(), bins=bins, color='steelblue', edgecolor='white', alpha=0.8)
        self.axes.axvline(vmin, color='red', linestyle='--', label='2%')
        self.axes.axvline(vmax, color='red', linestyle='--', label='98%')
        self.axes.set_title(title)
        self.axes.set_xlabel("像元值")
        self.axes.set_ylabel("频数")
        self.axes.legend()

    def _plot_rgb_histogram(self, rgb, title):
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            self.axes.set_title(f"{title}: 非 RGB 数据")
            return
        colors = ['red', 'green', 'blue']
        labels = ['R', 'G', 'B']
        for i, (color, label) in enumerate(zip(colors, labels)):
            band = rgb[:, :, i]
            valid = band[np.isfinite(band)]
            if valid.size == 0:
                continue
            bins = min(128, max(20, int(valid.size ** 0.5 / 10)))
            self.axes.hist(valid.ravel(), bins=bins, color=color, alpha=0.5, label=label)
        self.axes.set_title(title)
        self.axes.set_xlabel("像元值")
        self.axes.set_ylabel("频数")
        self.axes.legend()

    def _plot_classification_histogram(self, data, title):
        values = data[np.isfinite(data)].ravel().astype(int)
        if values.size == 0:
            self.axes.set_title(f"{title}: 无有效数据")
            return
        unique, counts = np.unique(values, return_counts=True)
        colors = [plt.cm.tab10(i % 10) for i in range(len(unique))]
        self.axes.bar(unique, counts, color=colors)
        self.axes.set_title(title)
        self.axes.set_xlabel("类别")
        self.axes.set_ylabel("像元数")

    def current_data(self):
        return self._current_data, self._current_type
