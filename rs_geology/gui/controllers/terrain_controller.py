# -*- coding: utf-8 -*-
"""
地形分析控制器：DEM 加载与衍生要素生成

DEM 与多光谱影像来源通常不同（SRTM/ASTER GDEM vs Landsat/Sentinel），
因此单独提供加载入口，并在加载时校验与当前影像的网格一致性。
"""

import logging
import os

import numpy as np
from PyQt5.QtWidgets import (
    QFileDialog, QMessageBox, QInputDialog, QDialog, QVBoxLayout,
    QCheckBox, QDialogButtonBox, QLabel, QDoubleSpinBox, QFormLayout,
)

from ...core.terrain import dem_derivatives, degrees_to_meters

logger = logging.getLogger('rs_geology')

# 图层名 → (中文标签, 默认勾选)
_DERIVATIVES = [
    ('slope',        '坡度 (°)',            True),
    ('aspect',       '坡向 (°)',            False),
    ('hillshade',    '晕渲',                 True),
    ('profile_curv', '剖面曲率',             False),
    ('plan_curv',    '平面曲率',             False),
    ('roughness',    '地形粗糙度',           False),
    ('flow_acc',     '汇水累积量',           True),
    ('stream',       '水系',                 True),
    ('dist_stream',  '距水系距离',           True),
    ('twi',          '地形湿度指数 TWI',     False),
]


class DEMDerivativeDialog(QDialog):
    """DEM 衍生要素参数对话框。"""

    def __init__(self, default_cellsize=30.0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DEM 衍生要素")
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.spin_cellsize = QDoubleSpinBox()
        self.spin_cellsize.setRange(0.0001, 100000.0)
        self.spin_cellsize.setDecimals(4)
        self.spin_cellsize.setValue(default_cellsize)
        self.spin_cellsize.setToolTip("像元边长，须与高程同单位（通常为米）")
        form.addRow("像元边长:", self.spin_cellsize)

        self.spin_stream_pct = QDoubleSpinBox()
        self.spin_stream_pct.setRange(50.0, 99.99)
        self.spin_stream_pct.setDecimals(2)
        self.spin_stream_pct.setValue(99.0)
        self.spin_stream_pct.setToolTip("汇水累积量分位数阈值，越小水系越密")
        form.addRow("水系阈值分位:", self.spin_stream_pct)
        layout.addLayout(form)

        layout.addWidget(QLabel("选择要生成的图层："))
        self.checks = {}
        for key, label, default in _DERIVATIVES:
            cb = QCheckBox(label)
            cb.setChecked(default)
            layout.addWidget(cb)
            self.checks[key] = cb

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_params(self):
        return {
            'cellsize': self.spin_cellsize.value(),
            'stream_percentile': self.spin_stream_pct.value(),
            'include': [k for k, cb in self.checks.items() if cb.isChecked()],
        }


class TerrainController:
    def __init__(self, main_window):
        self.main_window = main_window

    # ------------------------------------------------------------------
    def load_dem(self):
        """从 GeoTIFF 加载 DEM，并推断像元边长。"""
        path, _ = QFileDialog.getOpenFileName(
            self.main_window, "选择 DEM 文件", "", "GeoTIFF (*.tif *.tiff)")
        if not path:
            return
        try:
            import rasterio
        except ImportError:
            QMessageBox.critical(self.main_window, "缺少依赖", "读取 DEM 需要 rasterio")
            return
        try:
            with rasterio.open(path) as ds:
                dem = ds.read(1).astype(np.float64)
                if ds.nodata is not None:
                    dem[dem == ds.nodata] = np.nan
                res = abs(ds.transform.a)
                crs = ds.crs.to_string() if ds.crs else None
                # 地理坐标系下像元边长是"度"，坡度会毫无意义，此处折算为米
                if crs and ('4326' in crs or (ds.crs and ds.crs.is_geographic)):
                    lat = ds.bounds.bottom + (ds.bounds.top - ds.bounds.bottom) / 2
                    res_m = degrees_to_meters(res, lat)
                    QMessageBox.information(
                        self.main_window, "坐标系提示",
                        f"DEM 为地理坐标系（{crs}），像元边长 {res:.6f}°。\n"
                        f"已按中心纬度 {lat:.2f}° 折算为约 {res_m:.1f} m 用于坡度计算。\n"
                        f"严谨做法是先投影到 UTM。")
                    res = res_m
            self.main_window.dem_data = dem
            self.main_window.dem_cellsize = float(res)
            self.main_window.dem_path = path
            self._warn_if_grid_mismatch(dem)
            QMessageBox.information(
                self.main_window, "DEM 已加载",
                f"{os.path.basename(path)}\n"
                f"尺寸: {dem.shape}   像元: {res:.4f}\n"
                f"高程范围: {np.nanmin(dem):.1f} ~ {np.nanmax(dem):.1f}\n"
                f"无数据像元: {int(np.isnan(dem).sum())}")
            logger.info(f"DEM 已加载: {path} {dem.shape}")
        except Exception as e:
            logger.exception("DEM 加载失败")
            QMessageBox.critical(self.main_window, "加载失败", str(e))

    def load_dem_from_bands(self):
        """把当前影像的某个波段当作 DEM（用于模拟数据/无独立 DEM 的演示）。"""
        rs = getattr(self.main_window, 'rs_data', None)
        if rs is None:
            QMessageBox.information(self.main_window, "提示", "请先加载遥感数据")
            return
        name, ok = QInputDialog.getItem(
            self.main_window, "选择高程波段",
            "把哪个波段当作 DEM（仅用于演示）:", list(rs.names), 0, False)
        if not ok:
            return
        dem = np.asarray(rs.require_band(name), dtype=np.float64)
        res, ok2 = QInputDialog.getDouble(
            self.main_window, "像元边长", "像元边长（米）:",
            value=30.0, decimals=4, min=0.0001, max=100000.0)
        if not ok2:
            return
        self.main_window.dem_data = dem
        self.main_window.dem_cellsize = float(res)
        self.main_window.dem_path = f"<band:{name}>"
        QMessageBox.information(
            self.main_window, "DEM 已设置",
            f"使用波段 {name} 作为 DEM（演示用途）\n尺寸: {dem.shape}   像元: {res} m")

    # ------------------------------------------------------------------
    def compute_derivatives(self):
        dem = getattr(self.main_window, 'dem_data', None)
        if dem is None:
            QMessageBox.information(
                self.main_window, "提示", "请先加载 DEM（或指定某个波段作为 DEM）")
            return
        dialog = DEMDerivativeDialog(
            default_cellsize=getattr(self.main_window, 'dem_cellsize', 30.0),
            parent=self.main_window)
        if dialog.exec_() != QDialog.Accepted:
            return
        params = dialog.get_params()
        if not params['include']:
            QMessageBox.information(self.main_window, "提示", "请至少选择一个图层")
            return
        self.main_window.dem_cellsize = params['cellsize']
        # 汇流分析在大 DEM 上耗时，走后台线程避免界面冻结
        self.main_window._run_in_worker(
            dem_derivatives, self._on_derivatives_done,
            "正在计算 DEM 衍生要素（含洼地填平与汇流）...",
            dem, cellsize=params['cellsize'],
            stream_percentile=params['stream_percentile'],
            include=params['include'])

    def _on_derivatives_done(self, result):
        labels = {k: lab for k, lab, _ in _DERIVATIVES}
        if not getattr(self.main_window, 'terrain_layers', None):
            self.main_window.terrain_layers = {}
        for key, arr in result.items():
            name = f"地形-{labels.get(key, key)}"
            self.main_window.terrain_layers[key] = arr
            self.main_window._add_layer(name, 'index', arr)
        # 地形要素同样是成矿证据，直接并入证据层与 ML 特征
        self._merge_into_evidence(result)
        first = next(iter(result.values()))
        self.main_window.canvas.display_index(
            first, title=f"地形-{labels.get(next(iter(result)), '')}")
        QMessageBox.information(
            self.main_window, "完成",
            "已生成 " + "、".join(labels.get(k, k) for k in result) +
            "\n图层已加入图层树，并可在成矿预测的栅格特征中选用。")
        logger.info(f"DEM 衍生要素完成: {list(result.keys())}")

    def _merge_into_evidence(self, result):
        """把地形要素并入证据层字典，供 WofE/AHP/ML 统一调用。"""
        if not getattr(self.main_window, 'evidence_layers', None):
            self.main_window.evidence_layers = {}
        for key, arr in result.items():
            self.main_window.evidence_layers[f"dem_{key}"] = arr
        if hasattr(self.main_window, 'ml_controller'):
            try:
                self.main_window.ml_controller.refresh_raster_features()
            except Exception:
                logger.debug("刷新栅格特征列表失败（可忽略）")

    # ------------------------------------------------------------------
    def _warn_if_grid_mismatch(self, dem):
        rs = getattr(self.main_window, 'rs_data', None)
        if rs is None:
            return
        try:
            if tuple(dem.shape) != tuple(rs.shape):
                QMessageBox.warning(
                    self.main_window, "网格不一致",
                    f"DEM 尺寸 {dem.shape} 与当前影像 {rs.shape} 不同。\n"
                    f"衍生要素仍可计算，但若要与影像一起进入成矿预测，"
                    f"需先做重采样对齐（遥感页「分辨率统一」）。")
        except Exception:
            pass
