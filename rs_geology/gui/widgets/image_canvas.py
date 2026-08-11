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
from typing import List
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle, Polygon
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger('rs_geology')


class ROI:
    """感兴趣区对象，支持矩形和多边形。"""

    ROI_RECT = 'rectangle'
    ROI_POLY = 'polygon'

    def __init__(self, roi_type: str, coords, name: str = 'ROI'):
        self.roi_type = roi_type
        self.coords = coords
        self.name = name

    def create_mask(self, shape: tuple) -> np.ndarray:
        """返回与 shape 一致的 bool 掩膜。"""
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        if self.roi_type == self.ROI_RECT:
            x0, y0, x1, y1 = self.coords
            x0, x1 = sorted((max(0, int(x0)), min(w, int(x1))))
            y0, y1 = sorted((max(0, int(y0)), min(h, int(y1))))
            mask[y0:y1, x0:x1] = True
        elif self.roi_type == self.ROI_POLY:
            from matplotlib.path import Path
            path = Path(np.array(self.coords))
            yy, xx = np.mgrid[:h, :w]
            points = np.vstack((xx.ravel(), yy.ravel())).T
            mask = path.contains_points(points).reshape(h, w)
        return mask

    def bounds(self):
        """返回 (xmin, ymin, xmax, ymax)。"""
        if self.roi_type == self.ROI_RECT:
            return tuple(self.coords)
        pts = np.array(self.coords)
        return (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())


class ImageCanvas(QWidget):
    pixelHovered = pyqtSignal(int, int, float)
    roiCreated = pyqtSignal(object)
    profileLineCreated = pyqtSignal(object)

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

        # ROI / 剖面线交互状态
        self._mode = 'navigate'  # navigate, roi_rect, roi_poly, profile
        self._roi_list = []
        self._roi_patch = None
        self._poly_points = []
        self._poly_line = None
        self._vertex_markers = []
        self._roi_text = None
        self._roi_start = None
        self._roi_dragging = False
        self._profile_line = None
        self._profile_points = []

        # 卷帘对比状态
        self._swipe_active = False
        self._swipe_bottom = None
        self._swipe_line = None
        self._swipe_orientation = 'vertical'
        self._swipe_dragging = False

        self._mouse_move_cid = self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self._mouse_click_cid = self.canvas.mpl_connect('button_press_event', self._on_mouse_click)
        self._mouse_release_cid = self.canvas.mpl_connect('button_release_event', self._on_mouse_release)
        self._key_cid = self.canvas.mpl_connect('key_press_event', self._on_key_press)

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
        self.stop_swipe()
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
        self.stop_swipe()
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
        self.stop_swipe()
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
        self.stop_swipe()
        self._clear_colorbar()
        self._clear_vector()
        self.axes.clear()
        self.axes.set_title(title or self.title)
        n_classes = int(np.nanmax(labels)) + 1 if labels.size > 0 else 1
        if colors is None:
            colors = matplotlib.colormaps['tab10'].resampled(max(n_classes, 1))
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

    def set_image_alpha(self, alpha: float):
        """设置当前主图像的透明度。"""
        if self._im is not None:
            self._im.set_alpha(alpha)
            self.canvas.draw_idle()

    def set_image_cmap(self, cmap: str):
        """设置当前主图像的 colormap。"""
        if self._im is not None:
            self._im.set_cmap(cmap)
            self.canvas.draw_idle()

    def set_image_clim(self, vmin: float, vmax: float):
        """设置当前主图像的值域范围。"""
        if self._im is not None:
            self._im.set_clim(vmin, vmax)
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
        self.stop_swipe()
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

    # ---- 卷帘对比 ----
    def start_swipe(self, bottom_array: np.ndarray, orientation: str = 'vertical',
                    cmap: str = None, vmin: float = None, vmax: float = None):
        """启动卷帘对比，bottom_array 为底层图像，当前主图像为顶层。"""
        if self._im is None:
            raise ValueError("当前画布没有主图像，无法启动卷帘对比")
        top_arr = self._im.get_array()
        if top_arr.ndim != 2:
            raise ValueError("卷帘对比暂时只支持单波段（灰度/指数）主图像")
        if bottom_array.shape[:2] != top_arr.shape[:2]:
            raise ValueError("底层图像与主图像形状不一致")

        self.stop_swipe()
        extent = self._im.get_extent()
        if cmap is None:
            cmap = self._last_cmap or 'gray'
        if vmin is None or vmax is None:
            norm = self._im.norm
            vmin = norm.vmin if vmin is None else vmin
            vmax = norm.vmax if vmax is None else vmax

        self._swipe_bottom = self.axes.imshow(
            bottom_array, extent=extent, cmap=cmap,
            vmin=vmin, vmax=vmax, zorder=0)
        self._im.set_zorder(1)
        self._swipe_orientation = orientation
        self._swipe_active = True

        # 初始化分割线位置为视图中心
        xlim = self.axes.get_xlim()
        ylim = self.axes.get_ylim()
        if orientation == 'vertical':
            split = (xlim[0] + xlim[1]) / 2.0
            self._swipe_line, = self.axes.plot(
                [split, split], [ylim[0], ylim[1]], 'w-', linewidth=2, zorder=2)
        else:
            split = (ylim[0] + ylim[1]) / 2.0
            self._swipe_line, = self.axes.plot(
                [xlim[0], xlim[1]], [split, split], 'w-', linewidth=2, zorder=2)
        self._update_swipe(split)
        self.canvas.draw_idle()
        logger.info(f"启动卷帘对比: orientation={orientation}")

    def stop_swipe(self):
        """停止卷帘对比并恢复主图像显示。"""
        if self._swipe_bottom is not None:
            try:
                self._swipe_bottom.remove()
            except Exception:
                pass
            self._swipe_bottom = None
        if self._swipe_line is not None:
            try:
                self._swipe_line.remove()
            except Exception:
                pass
            self._swipe_line = None
        if self._im is not None:
            try:
                self._im.set_alpha(1.0)
            except Exception:
                pass
        self._swipe_active = False
        self._swipe_dragging = False
        self.canvas.draw_idle()

    def _update_swipe(self, split_pos: float):
        """根据分割线位置更新主图像透明掩膜。"""
        if not self._swipe_active or self._im is None:
            return
        arr = self._im.get_array()
        h, w = arr.shape[:2]
        if self._swipe_orientation == 'vertical':
            cols = np.arange(w)
            mask = (cols < split_pos)[None, :]
            mask = np.broadcast_to(mask, (h, w))
            if self._swipe_line is not None:
                self._swipe_line.set_xdata([split_pos, split_pos])
        else:
            rows = np.arange(h)
            mask = (rows < split_pos)[:, None]
            mask = np.broadcast_to(mask, (h, w))
            if self._swipe_line is not None:
                self._swipe_line.set_ydata([split_pos, split_pos])
        # 将主图像显示在 mask 为 True 的区域，其余区域显示底层图像
        self._im.set_alpha(mask.astype(np.float32))
        self.canvas.draw_idle()

    # ---- ROI / 剖面线交互 ----
    def set_mode(self, mode: str):
        """
        设置交互模式：'navigate', 'roi_rect', 'roi_poly', 'profile'。
        """
        self._clear_roi_draft()
        self._clear_profile_draft()
        self._mode = mode
        if mode == 'navigate':
            self.toolbar.pan()
        logger.info(f"画布模式切换为: {mode}")

    def _clear_roi_draft(self):
        if self._roi_patch is not None:
            try:
                self._roi_patch.remove()
            except Exception:
                pass
            self._roi_patch = None
        if self._poly_line is not None:
            try:
                self._poly_line.remove()
            except Exception:
                pass
            self._poly_line = None
        for marker in self._vertex_markers:
            try:
                marker.remove()
            except Exception:
                pass
        self._vertex_markers.clear()
        if self._roi_text is not None:
            try:
                self._roi_text.remove()
            except Exception:
                pass
            self._roi_text = None
        self._poly_points = []
        self._roi_start = None
        self._roi_dragging = False
        self.canvas.draw_idle()

    def _clear_profile_draft(self):
        if self._profile_line is not None:
            try:
                self._profile_line.remove()
            except Exception:
                pass
            self._profile_line = None
        self._profile_points = []
        self.canvas.draw_idle()

    def _on_mouse_click(self, event):
        if event.inaxes != self.axes or self._im is None:
            return
        if event.button != 1:
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        if self._swipe_active:
            self._swipe_dragging = True
            split = x if self._swipe_orientation == 'vertical' else y
            self._update_swipe(split)
            return

        if self._mode == 'roi_rect':
            self._roi_start = (x, y)
            self._roi_dragging = True
            self._poly_points = [self._roi_start]
        elif self._mode == 'roi_poly':
            if event.dblclick and len(self._poly_points) >= 3:
                self._finalize_polygon()
            else:
                self._poly_points.append((x, y))
                self._update_poly_line()
        elif self._mode == 'profile':
            self._handle_profile_click(x, y)

    def _on_mouse_release(self, event):
        if self._swipe_active:
            self._swipe_dragging = False
            return
        if self._mode != 'roi_rect' or not self._roi_dragging:
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None or self._roi_start is None:
            self._roi_dragging = False
            return
        x0, y0 = self._roi_start
        roi = ROI(ROI.ROI_RECT, (x0, y0, x, y), name=f"矩形ROI_{len(self._roi_list)+1}")
        self._roi_list.append(roi)
        self._draw_roi(roi)
        self._clear_roi_draft()
        self.roiCreated.emit(roi)

    def _handle_profile_click(self, x, y):
        self._profile_points.append((x, y))
        if len(self._profile_points) == 1:
            if self._profile_line is not None:
                self._profile_line.remove()
                self._profile_line = None
            return
        if len(self._profile_points) == 2:
            p1, p2 = self._profile_points
            self._draw_profile_line(p1, p2)
            self.profileLineCreated.emit((p1, p2))
            self._profile_points = []

    def _update_poly_line(self):
        if self._poly_line is not None:
            try:
                self._poly_line.remove()
            except Exception:
                pass
            self._poly_line = None
        pts = np.array(self._poly_points)
        if len(pts) > 1:
            self._poly_line, = self.axes.plot(pts[:, 0], pts[:, 1], 'r.-', markersize=8)
        elif len(pts) == 1:
            self._poly_line, = self.axes.plot(pts[0, 0], pts[0, 1], 'r.', markersize=8)
        self._update_vertex_markers()
        self.canvas.draw_idle()

    def _update_vertex_markers(self):
        for marker in self._vertex_markers:
            try:
                marker.remove()
            except Exception:
                pass
        self._vertex_markers.clear()
        for pt in self._poly_points:
            marker, = self.axes.plot(pt[0], pt[1], 'ro', markersize=5)
            self._vertex_markers.append(marker)

    def _update_roi_preview(self, x, y):
        if self._roi_patch is not None:
            try:
                self._roi_patch.remove()
            except Exception:
                pass
        if self._roi_start is None:
            return
        x0, y0 = self._roi_start
        self._roi_patch = Rectangle(
            (min(x0, x), min(y0, y)), abs(x - x0), abs(y - y0),
            linewidth=2, edgecolor='yellow', facecolor='yellow', alpha=0.15,
            linestyle='--')
        self.axes.add_patch(self._roi_patch)
        self.canvas.draw_idle()

    def _update_polygon_preview(self, x, y):
        if not self._poly_points:
            return
        pts = np.array(self._poly_points + [(x, y)])
        if self._poly_line is not None:
            try:
                self._poly_line.remove()
            except Exception:
                pass
        if len(pts) > 1:
            self._poly_line, = self.axes.plot(pts[:, 0], pts[:, 1], 'r.-', markersize=8)
        self.canvas.draw_idle()

    def _finalize_polygon(self):
        if len(self._poly_points) < 3:
            return
        roi = ROI(ROI.ROI_POLY, self._poly_points.copy(), name=f"多边形ROI_{len(self._roi_list)+1}")
        self._roi_list.append(roi)
        self._draw_roi(roi)
        self._clear_roi_draft()
        self.roiCreated.emit(roi)

    def _remove_last_vertex(self):
        if not self._poly_points:
            return
        self._poly_points.pop()
        self._update_poly_line()

    def _draw_roi(self, roi: ROI):
        if roi.roi_type == ROI.ROI_RECT:
            x0, y0, x1, y1 = roi.bounds()
            patch = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2,
                              edgecolor='yellow', facecolor='none')
        else:
            patch = Polygon(roi.coords, closed=True, linewidth=2,
                            edgecolor='yellow', facecolor='none')
        self.axes.add_patch(patch)
        self._roi_text = self.axes.text(
            roi.bounds()[0], roi.bounds()[1], roi.name,
            color='yellow', fontsize=9, ha='left', va='bottom')
        self.canvas.draw_idle()

    def _draw_profile_line(self, p1, p2):
        if self._profile_line is not None:
            self._profile_line.remove()
        self._profile_line, = self.axes.plot([p1[0], p2[0]], [p1[1], p2[1]], 'r-', linewidth=2)
        self.canvas.draw_idle()

    def _on_key_press(self, event):
        if self._mode == 'roi_poly' and event.key == 'enter' and len(self._poly_points) >= 3:
            self._finalize_polygon()
        elif self._mode == 'roi_poly' and event.key == 'backspace':
            self._remove_last_vertex()
        elif event.key == 'escape':
            if self._swipe_active:
                self.stop_swipe()
            else:
                self._clear_roi_draft()
                self._clear_profile_draft()

    def get_rois(self) -> List[ROI]:
        return self._roi_list.copy()

    def clear_rois(self):
        self._roi_list.clear()
        self._clear_roi_draft()
        # 移除已绘制的 ROI patch（黄色边框）和标签
        for patch in list(self.axes.patches):
            if isinstance(patch, (Rectangle, Polygon)):
                try:
                    patch.remove()
                except Exception:
                    pass
        for text in list(self.axes.texts):
            try:
                text.remove()
            except Exception:
                pass
        self._roi_text = None
        self.canvas.draw_idle()

    def _on_mouse_move(self, event):
        if event.inaxes != self.axes or self._im is None:
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        if self._swipe_active and self._swipe_dragging:
            split = x if self._swipe_orientation == 'vertical' else y
            self._update_swipe(split)
            return

        if self._mode == 'roi_rect' and self._roi_dragging:
            self._update_roi_preview(x, y)
            return
        if self._mode == 'roi_poly' and self._poly_points:
            self._update_polygon_preview(x, y)
            return

        ix, iy = int(x + 0.5), int(y + 0.5)
        arr = self._im.get_array()
        h, w = arr.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            val = arr[iy, ix]
            if isinstance(val, np.ndarray):
                val = float(np.mean(val))
            self.pixelHovered.emit(ix, iy, float(val))
