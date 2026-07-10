# -*- coding: utf-8 -*-
"""
遥感业务控制器
"""

import logging

import numpy as np

from PyQt5.QtWidgets import QFileDialog

from ...config.config import APP_CONFIG
from ...core.io.rs_data import RemoteSensingData, SATELLITE_PRESETS
from ...core.rs_algorithms.composites import rgb_composite, false_color_composite
from ...core.rs_algorithms.indices import IndexLibrary, compute_index
from ...core.rs_algorithms.pca_crosta import pca_transform, mnf_transform, crosta_pca
from ...core.rs_algorithms.sam import (
    spectral_angle_mapper,
    spectral_angle_mapper_multi,
    ppi_endmembers,
)
from ...core.rs_algorithms.alteration import comprehensive_alteration
from ...core.rs_algorithms.lineament import lineament_extraction, extract_line_segments
from ..widgets.algorithm_dialogs import PCADialog, SAMDialog, AlterationDialog, LineamentDialog

logger = logging.getLogger('rs_geology')


class RSController:
    def __init__(self, main_window):
        self.main_window = main_window

    # ---- 数据加载 ----
    def load_simulated_data(self):
        self.main_window.rs_data = RemoteSensingData.from_simulated(size=256)
        self._on_data_loaded("模拟数据")

    def _on_data_loaded(self, source_name: str):
        """数据加载完成后的统一 UI 更新（在主线程调用）。"""
        self._set_canvas_transform()
        self._update_band_combos()
        self.main_window._add_layer(f"{source_name}-RGB", 'rgb', None)
        self.show_rgb()
        logger.info(f"已加载 {source_name}")
        self.main_window.statusBar().showMessage(f"已加载 {source_name}")

    def _set_canvas_transform(self):
        """将当前遥感数据的地理变换传给画布。"""
        if self.main_window.rs_data is None:
            return
        transform = self.main_window.rs_data.profile.get('transform')
        crs = self.main_window.rs_data.profile.get('crs')
        self.main_window.canvas.set_geo_transform(transform, crs)

    def load_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self.main_window, "选择遥感数据文件夹", APP_CONFIG['default_data_dir'])
        if not folder:
            return
        preset = self.main_window.combo_satellite.currentText()
        preset = None if preset == '自动识别' else preset
        self._folder_path = folder
        self.main_window._run_in_worker(
            RemoteSensingData.from_folder,
            self._on_folder_loaded,
            f"正在加载文件夹: {folder} ...",
            folder, satellite_preset=preset)

    def _on_folder_loaded(self, rs_data):
        self.main_window.rs_data = rs_data
        self._on_data_loaded("遥感数据")
        logger.info(f"已加载文件夹: {self._folder_path}")

    def _update_band_combos(self):
        names = self.main_window.rs_data.names if self.main_window.rs_data else []
        for combo in [self.main_window.combo_r, self.main_window.combo_g, self.main_window.combo_b]:
            combo.clear()
            combo.addItems(names)
        # 默认 RGB
        if 'B4' in names:
            self.main_window.combo_r.setCurrentText('B4')
        if 'B3' in names:
            self.main_window.combo_g.setCurrentText('B3')
        if 'B2' in names:
            self.main_window.combo_b.setCurrentText('B2')

        self.main_window.combo_index.clear()
        source = self.main_window.rs_data.source if self.main_window.rs_data else None
        indices = IndexLibrary.list_indices(source)
        for key, cn, desc in indices:
            self.main_window.combo_index.addItem(f"{cn} ({key})", key)

    # ---- 显示 ----
    def show_rgb(self):
        if self.main_window.rs_data is None:
            return
        r = self.main_window.combo_r.currentText()
        g = self.main_window.combo_g.currentText()
        b = self.main_window.combo_b.currentText()
        rgb = rgb_composite(self.main_window.rs_data, r, g, b)
        name = f"RGB-{r}-{g}-{b}"
        self.main_window._add_layer(name, 'rgb', rgb)
        self.main_window.canvas.display_rgb(rgb, title=name)

    def show_false_color(self):
        if self.main_window.rs_data is None:
            return
        rgb = false_color_composite(self.main_window.rs_data)
        name = "假彩色 B6-B5-B4"
        self.main_window._add_layer(name, 'rgb', rgb)
        self.main_window.canvas.display_rgb(rgb, title=name)

    # ---- 遥感分析 ----
    def compute_index(self):
        if self.main_window.rs_data is None:
            return
        key = self.main_window.combo_index.currentData()
        index_name = self.main_window.combo_index.currentText().split('(')[0].strip()
        self._pending_index_name = index_name
        self.main_window._run_in_worker(
            compute_index, self._on_index_done, f"正在计算指数 {index_name} ...",
            self.main_window.rs_data, key)

    def _on_index_done(self, idx_data):
        name = f"指数-{self._pending_index_name}"
        self.main_window._add_layer(name, 'index', idx_data)
        self.main_window.canvas.display_index(idx_data, title=name)
        logger.info(f"指数计算完成: {name}")

    def run_pca(self):
        if self.main_window.rs_data is None:
            return
        dialog = PCADialog(self.main_window.rs_data.names, method='PCA', parent=self.main_window)
        if dialog.exec_() != PCADialog.Accepted:
            return
        params = dialog.get_params()
        self.main_window._run_in_worker(
            pca_transform, self._on_pca_done, "PCA 变换中...",
            self.main_window.rs_data, band_names=params['band_names'],
            n_components=params['n_components'],
            max_pixels=params['max_pixels'],
            standardize=params['standardize'])

    def _on_pca_done(self, result):
        pc_image, info = result
        for i in range(pc_image.shape[0]):
            name = f"PC{i+1} ({info['explained_variance_ratio'][i]*100:.1f}%)"
            self.main_window._add_layer(name, 'index', pc_image[i])
        self.main_window.canvas.display_index(pc_image[0], title="PC1")
        logger.info(f"PCA 完成，贡献率: {info['explained_variance_ratio']}")

    def run_mnf(self):
        if self.main_window.rs_data is None:
            return
        dialog = PCADialog(self.main_window.rs_data.names, method='MNF', parent=self.main_window)
        if dialog.exec_() != PCADialog.Accepted:
            return
        params = dialog.get_params()
        self.main_window._run_in_worker(
            mnf_transform, self._on_mnf_done, "MNF 变换中...",
            self.main_window.rs_data, band_names=params['band_names'],
            n_components=params['n_components'],
            max_pixels=params['max_pixels'])

    def _on_mnf_done(self, result):
        pc_image, info = result
        for i in range(pc_image.shape[0]):
            name = f"MNF{i+1} ({info['explained_variance_ratio'][i]*100:.1f}%)"
            self.main_window._add_layer(name, 'index', pc_image[i])
        self.main_window.canvas.display_index(pc_image[0], title="MNF-1")
        logger.info(f"MNF 完成，贡献率: {info['explained_variance_ratio']}")

    def run_crosta(self):
        if self.main_window.rs_data is None:
            return
        dialog = PCADialog(self.main_window.rs_data.names, method='Crosta', parent=self.main_window)
        if dialog.exec_() != PCADialog.Accepted:
            return
        params = dialog.get_params()
        self.main_window._run_in_worker(
            crosta_pca, self._on_crosta_done, "Crosta 综合蚀变计算中...",
            self.main_window.rs_data, target_band_names=params['band_names'],
            n_components=params['n_components'],
            max_pixels=params['max_pixels'],
            iron_sign=params['iron_sign'],
            hydroxyl_sign=params['hydroxyl_sign'])

    def _on_crosta_done(self, result):
        score, info = result
        self.main_window._add_layer("Crosta 综合蚀变", 'index', score)
        self.main_window.canvas.display_index(score, title="Crosta 综合蚀变")
        logger.info("Crosta 综合蚀变完成")

    def run_sam(self):
        if self.main_window.rs_data is None:
            return
        dialog = SAMDialog(self.main_window.rs_data.names, parent=self.main_window)
        if dialog.exec_() != SAMDialog.Accepted:
            return
        params = dialog.get_params()
        self._sam_params = params
        self.main_window._run_in_worker(
            self._sam_worker, self._on_sam_done, "SAM 端元提取中...",
            self.main_window.rs_data, params)

    @staticmethod
    def _sam_worker(rs_data, params):
        endmembers, _ = ppi_endmembers(
            rs_data, n_endmembers=params['n_endmembers'],
            n_iterations=params['n_iterations'],
            band_names=params['band_names'],
            max_pixels=params['max_pixels'])
        if params['multi']:
            endmember_dict = {f"端元{i+1}": em for i, em in enumerate(endmembers)}
            labels, angle_maps = spectral_angle_mapper_multi(
                rs_data, endmember_dict, band_names=params['band_names'])
            return {'multi': True, 'angle_maps': angle_maps, 'labels': labels,
                    'endmembers': endmembers, 'threshold': params['angle_threshold']}
        else:
            angle = spectral_angle_mapper(
                rs_data, endmembers[0], band_names=params['band_names'])
            return {'multi': False, 'angle': angle, 'endmember': endmembers[0],
                    'threshold': params['angle_threshold']}

    def _on_sam_done(self, result):
        if result['multi']:
            for name, angle in result['angle_maps'].items():
                binary = (angle <= result['threshold']).astype(np.uint8)
                self.main_window._add_layer(f"SAM-{name}-角度", 'index', angle)
                self.main_window._add_layer(f"SAM-{name}-二值", 'classification', binary)
            self.main_window.canvas.display_index(next(iter(result['angle_maps'].values())),
                                                  title="SAM 多端元角度图")
        else:
            angle = result['angle']
            binary = (angle <= result['threshold']).astype(np.uint8)
            self.main_window._add_layer("SAM-端元1-角度", 'index', angle)
            self.main_window._add_layer("SAM-端元1-二值", 'classification', binary)
            self.main_window.canvas.display_index(angle, title="SAM-端元1")
        logger.info("SAM 完成")

    def run_alteration(self):
        if self.main_window.rs_data is None:
            return
        index_keys = [k for k, _, _ in IndexLibrary.list_indices(
            self.main_window.rs_data.source if self.main_window.rs_data else None)]
        dialog = AlterationDialog(self.main_window.rs_data.names, index_keys, parent=self.main_window)
        if dialog.exec_() != AlterationDialog.Accepted:
            return
        params = dialog.get_params()
        self._alteration_params = params
        self.main_window._run_in_worker(
            self._alteration_worker, self._on_alteration_done, "综合蚀变分级中...",
            self.main_window.rs_data, params)

    @staticmethod
    def _alteration_worker(rs_data, params):
        return comprehensive_alteration(
            rs_data,
            iron_index=params['iron_index'],
            hydroxyl_index=params['hydroxyl_index'],
            veg_mask=params['veg_mask'],
            water_mask=params['water_mask'],
            method=params['method'],
            n_std=params['n_std'])

    def _on_alteration_done(self, result):
        iron, hydroxyl, combined = result
        self.main_window._add_layer("铁染分级", 'classification', iron)
        self.main_window._add_layer("羟基分级", 'classification', hydroxyl)
        self.main_window._add_layer("综合蚀变分级", 'classification', combined)
        self.main_window.canvas.display_classification(combined, title="综合蚀变分级")
        logger.info("综合蚀变分级完成")

    def run_lineament(self):
        if self.main_window.rs_data is None:
            return
        dialog = LineamentDialog(self.main_window.rs_data.names, parent=self.main_window)
        if dialog.exec_() != LineamentDialog.Accepted:
            return
        params = dialog.get_params()
        self._lineament_params = params
        self.main_window._run_in_worker(
            self._lineament_worker, self._on_lineament_done, "线性构造提取中...",
            self.main_window.rs_data, params)

    @staticmethod
    def _lineament_worker(rs_data, params):
        skeleton = lineament_extraction(
            rs_data, band=params['band'], method=params['method'],
            low_threshold=params['low_threshold'],
            high_threshold=params['high_threshold'],
            sigma=params['sigma'])
        segments = None
        if params['extract_segments']:
            segments = extract_line_segments(
                skeleton, min_length=params['min_length'],
                line_gap=params['line_gap'])
        return {'skeleton': skeleton, 'segments': segments, 'params': params}

    def _on_lineament_done(self, result):
        skeleton = result['skeleton']
        self.main_window._add_layer("线性构造骨架", 'classification', skeleton)
        if result['segments']:
            self.main_window._lineament_segments = result['segments']
            self.main_window._add_layer("线性构造线段", 'vector', result['segments'])
        self.main_window.canvas.display_classification(skeleton, title="线性构造骨架")
        logger.info(f"线性构造提取完成，线段数: {len(result['segments']) if result['segments'] else 0}")

    def run_expr(self):
        if self.main_window.rs_data is None:
            return
        expr = self.main_window.line_expr.text().strip()
        if not expr:
            return
        self._pending_expr = expr
        from ...core.rs_algorithms.band_math import safe_eval_expr
        self.main_window._run_in_worker(
            safe_eval_expr, self._on_expr_done, f"正在计算 Band Math: {expr[:30]} ...",
            self.main_window.rs_data, expr)

    def _on_expr_done(self, result):
        expr = self._pending_expr
        name = f"BandMath-{expr[:20]}"
        self.main_window._add_layer(name, 'index', result)
        self.main_window.canvas.display_index(result, title=name)
        logger.info(f"Band Math 计算完成: {expr[:30]}")

    # ---- 预处理 ----
    def subset_by_window(self, window):
        from ...core.preprocessing.clip import subset_by_window
        if self.main_window.rs_data is None:
            return
        new_rs = subset_by_window(self.main_window.rs_data, window)
        self.main_window.rs_data = new_rs
        self._on_data_loaded("裁剪后数据")
        logger.info(f"按窗口裁剪完成: {window}")

    def subset_by_shapefile(self, path):
        from ...core.preprocessing.clip import subset_by_shapefile
        if self.main_window.rs_data is None:
            return
        new_rs = subset_by_shapefile(self.main_window.rs_data, path)
        self.main_window.rs_data = new_rs
        self._on_data_loaded("矢量裁剪后数据")

    def apply_filter(self, filter_name: str, **kwargs):
        from ...core.preprocessing import filters
        if self.main_window.rs_data is None:
            return
        func = getattr(filters, filter_name, None)
        if func is None:
            raise ValueError(f"不支持的滤波器: {filter_name}")
        new_rs = filters.apply_to_all_bands(self.main_window.rs_data, func, **kwargs)
        self.main_window.rs_data = new_rs
        self._on_data_loaded(f"{filter_name}-滤波后数据")

    def apply_toa(self):
        from ...core.preprocessing.radiometric import apply_landsat_toa
        if self.main_window.rs_data is None:
            return
        new_rs = apply_landsat_toa(self.main_window.rs_data)
        self.main_window.rs_data = new_rs
        self._on_data_loaded("TOA 反射率数据")

    def apply_dos(self):
        from ...core.preprocessing.radiometric import dos_atmospheric_correction
        if self.main_window.rs_data is None:
            return
        new_rs = dos_atmospheric_correction(self.main_window.rs_data)
        self.main_window.rs_data = new_rs
        self._on_data_loaded("DOS 校正后数据")
