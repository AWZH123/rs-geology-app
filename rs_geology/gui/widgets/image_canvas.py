# -*- coding: utf-8 -*-
"""
遥感图像显示画布（基于 matplotlib）
- 支持 RGB 合成、单波段灰度、分类图叠加
- 集成 Matplotlib 导航工具栏，支持缩放/漫游/复位
- 鼠标移动显示像元值/坐标（含地理坐标）
- 支持矢量线段叠加显示
"""

from PyQt5.QtWidgets import QSizePolicy, QWidget, QVBoxLayout
from PyQt5.QtCore import pyqtSignal
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
import logging

logger = logging.getLogger('rs_geology')


class ImageCanvas(QWidget):
    pixelHovered = pyqtSignal(int, int, float)

    def __init__(self, parent=None, title=""):
        super().__init__(parent)
        self.title = title
        self.figure = Figure(figsize=(6, 6), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # 导航工具栏（缩放、漫游、home、保存）
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self._im = None
        self._overlay = None
        self._colorbar = None
        self._vector_collection = None
        self._transform = None
        self._crs = None
        self._last_vmin = None
        self._last_vmax = None
        self._last_cmap = None

        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)

    def set_geo_transform(self, transform, crs):
        """设置地理仿射变换与坐标参考系，用于状态栏显示地理坐标。"""
        self._transform = transform
        self._crs = crs

    def get_geo_coords(self, x, y):
        """将像素坐标 (x, y) 转为地理坐标字符串；无变换时返回空字符串。"""
        if self._transform is None:
            return ""
        try:
            x_geo, y_geo = self._transform * (x, y)
            crs_name = str(self._crs).split(':')[-1] if self._crs else 'geo'
            return f"X={x_geo:.3f}, Y={y_geo:.3f} ({crs_name})"
        except Exception:
            return ""

    def set_title(self, title: str):
        self.title = title
        self.axes.set_title(title)
        self.canvas.draw_idle()

    def _clear_colorbar(self):
        if self._colorbar is not None:
            try:
                self._colorbar.remove()
            except Exception:
                pass
            self._colorbar = None

    def _clear_vector(self):
        if self._vector_collection is not None:
            try:
                self._vector_collection.remove()
            except Exception:
                pass
            self._vector_collection = None

    def display_rgb(self, rgb: np.ndarray, title: str = None, vmin: float = None, vmax: float = None):
        self._clear_colorbar()
        self._clear_vector()
        self.axes.clear()
        self.axes.set_title(title or self.title)
        if vmin is not None and vmax is not None:
            rgb = np.clip((rgb - vmin) / max(vmax - vmin, 1e-9), 0, 1)
        self._im = self.axes.imshow(np.clip(rgb, 0, 1))
        self.axes.axis('off')
        self.canvas.draw_idle()

    def display_grayscale(self, band: np.ndarray, title: str = None, cmap='gray',
                          vmin: float = None, vmax: float = None):
        self._clear_colorbar()
        self._clear_vector()
        self.axes.clear()
        self.axes.set_title(title or self.title)
        self._im = self.axes.imshow(band, cmap=cmap, vmin=vmin, vmax=vmax)
        self._colorbar = self.figure.colorbar(self._im, ax=self.axes, fraction=0.046, pad=0.04)
        self.axes.axis('off')
        self.canvas.draw_idle()

    def display_index(self, data: np.ndarray, title: str = None, cmap='jet',
                      vmin: float = None, vmax: float = None):
        self._clear_colorbar()
        self._clear_vector()
        self.axes.clear()
        self.axes.set_title(title or self.title)
        if vmin is None or vmax is None:
            valid = data[np.isfinite(data)]
            if valid.size == 0:
                vmin, vmax = 0, 1
            else:
                vmin, vmax = np.nanpercentile(data, [2, 98])
                if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                    vmin, vmax = float(valid.min()), float(valid.max())
                    if vmin == vmax:
                        vmin, vmax = vmin - 1, vmax + 1
        self._last_vmin = vmin
        self._last_vmax = vmax
        self._last_cmap = cmap
        self._im = self.axes.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        self._colorbar = self.figure.colorbar(self._im, ax=self.axes, fraction=0.046, pad=0.04)
        self.axes.axis('off')
        self.canvas.draw_idle()

    def display_classification(self, labels: np.ndarray, title: str = None, colors=None, alpha: float = 0.6):
        self._clear_colorbar()
        self._clear_vector()
        self.axes.clear()
        self.axes.set_title(title or self.title)
        n_classes = int(labels.max()) + 1
        if colors is None:
            import matplotlib as mpl
            colors = mpl.colormaps.get_cmap('tab10').resampled(n_classes)
        self._im = self.axes.imshow(labels, cmap=colors, alpha=alpha, interpolation='nearest')
        self.axes.axis('off')
        self.canvas.draw_idle()

    def set_overlay(self, overlay: np.ndarray, alpha: float = 0.4, cmap='jet'):
        if self._overlay is not None:
            self._overlay.remove()
            self._overlay = None
        if overlay is not None:
            self._overlay = self.axes.imshow(overlay, alpha=alpha, cmap=cmap, interpolation='nearest')
        self.canvas.draw_idle()

    def display_vector(self, lines, color='red', linewidth=1.5, alpha=0.8):
        """
        在图像上叠加绘制矢量线段。
        lines: [((r1, c1), (r2, c2)), ...] 像素坐标，(r, c) 对应 (y, x)
        """
        self._clear_vector()
        if not lines:
            self.canvas.draw_idle()
            return
        segments = [((p1[1], p1[0]), (p2[1], p2[0])) for p1, p2 in lines]
        self._vector_collection = LineCollection(segments, colors=color, linewidths=linewidth, alpha=alpha)
        self.axes.add_collection(self._vector_collection)
        self.canvas.draw_idle()

    def get_display_limits(self):
        """返回当前视图范围 (xmin, xmax, ymin, ymax)。"""
        return self.axes.get_xlim() + self.axes.get_ylim()

    def home_view(self):
        """复位到原始视图。"""
        self.toolbar.home()

    def clear(self):
        self._clear_colorbar()
        self._clear_vector()
        self.axes.clear()
        self._im = None
        self._overlay = None
        self.canvas.draw_idle()

    def current_image_array(self):
        """返回当前显示图像的 numpy 数组。"""
        return self._im.get_array() if self._im is not None else None

    def current_stretch(self):
        """返回当前指数/灰度图的 (vmin, vmax, cmap)。"""
        return self._last_vmin, self._last_vmax, self._last_cmap

    def _on_mouse_move(self, event):
        if event.inaxes != self.axes or self._im is None:
            return
        x, y = int(event.xdata + 0.5), int(event.ydata + 0.5)
        arr = self._im.get_array()
        h, w = arr.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            val = arr[y, x]
            if isinstance(val, np.ndarray):
                val = float(np.mean(val))
            self.pixelHovered.emit(x, y, float(val))
