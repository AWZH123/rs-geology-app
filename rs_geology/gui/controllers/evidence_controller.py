# -*- coding: utf-8 -*-
"""
证据层业务控制器：矢量/点 → 栅格统一证据层

提供四类找矿证据的构建入口：
1. 存在性/属性证据（岩性代码、矿点有无）
2. 距离证据 + 缓冲环带（距断裂 / 距侵入体距离）
3. 密度证据（断裂密度、矿点密度）
4. 接触带证据（侵入体—围岩接触面，矽卡岩型关键控矿要素）
"""

import logging
import os

import numpy as np
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QInputDialog

from ...core.evidence import (
    UnifiedGrid, read_vector, rasterize_vector, save_layer_as_geotiff,
    proximity_layer, buffer_zones, density_layer, contact_zone,
)

logger = logging.getLogger('rs_geology')


class EvidenceController:
    def __init__(self, main_window):
        self.main_window = main_window

    # ------------------------------------------------------------------
    # 统一网格
    # ------------------------------------------------------------------
    def grid_from_raster(self):
        """若已加载遥感影像，取其对齐网格作为统一网格。"""
        rs = getattr(self.main_window, 'rs_data', None)
        if rs is None or getattr(rs, 'bandset', None) is None:
            return None
        try:
            return UnifiedGrid.from_raster_profile(rs.bandset.profile)
        except Exception as e:
            logger.warning(f"无法从影像构造网格: {e}")
            return None

    def _ensure_grid(self, layer):
        """
        取得统一网格：已有 → 复用；否则优先对齐已加载影像；再否则按矢量范围询问分辨率。
        返回 None 表示用户取消。
        """
        grid = getattr(self.main_window, 'evidence_grid', None)
        if grid is not None:
            return grid
        grid = self.grid_from_raster()
        if grid is None:
            res, ok = QInputDialog.getDouble(
                self.main_window, "网格分辨率",
                "像元大小（与 CRS 单位一致，如经纬度=0.01 / 米=30）:",
                value=0.01, decimals=5, min=1e-5, max=1e6)
            if not ok:
                return None
            grid = UnifiedGrid.from_vectors([layer], resolution=res, crs=layer.crs)
        self.main_window.evidence_grid = grid
        return grid

    def _pick_vector(self, title="选择矢量文件（GeoJSON）"):
        """选择矢量文件并读取；返回 (layer, 默认名)，取消返回 (None, None)。"""
        path, _ = QFileDialog.getOpenFileName(
            self.main_window, title, "", "GeoJSON (*.geojson *.json)")
        if not path:
            return None, None
        path = str(path)
        layer = read_vector(path)
        default_name = os.path.splitext(os.path.basename(path))[0]
        return layer, default_name

    def _store(self, name, arr, grid, extra=""):
        if not getattr(self.main_window, 'evidence_layers', None):
            self.main_window.evidence_layers = {}
        self.main_window.evidence_layers[name] = arr
        n_nonzero = int((arr != 0).sum())
        QMessageBox.information(
            self.main_window, "证据层已生成",
            f"证据层 '{name}'\n"
            f"网格: {grid.shape}  CRS: {grid.crs}  分辨率: {grid.resolution}\n"
            f"取值范围: [{float(np.nanmin(arr)):.4g}, {float(np.nanmax(arr)):.4g}]\n"
            f"非零像元: {n_nonzero} ({100.0 * n_nonzero / arr.size:.2f}%)" +
            (f"\n{extra}" if extra else ""))
        logger.info(f"证据层 '{name}' 已生成: {arr.shape}")
        # 同步到成矿预测模块的栅格特征列表
        if hasattr(self.main_window, 'ml_controller'):
            try:
                self.main_window.ml_controller.refresh_raster_features()
            except Exception:
                logger.debug("刷新栅格特征列表失败（可忽略）")

    # ------------------------------------------------------------------
    # 1. 存在性 / 属性证据
    # ------------------------------------------------------------------
    def add_vector_layer(self):
        try:
            layer, default_name = self._pick_vector()
            if layer is None:
                return
            name, ok = QInputDialog.getText(
                self.main_window, "证据层名称", "请输入证据层名称:", text=default_name)
            if not ok or not name:
                return
            attr, ok2 = QInputDialog.getText(
                self.main_window, "属性字段（可选）",
                "按属性赋值（如岩性代码 code）；留空则按存在性=1烧录:")
            value_field = attr.strip() if ok2 and attr.strip() else None

            grid = self._ensure_grid(layer)
            if grid is None:
                return
            arr = rasterize_vector(
                layer, grid,
                value_field=value_field,
                burn_value=1.0,
                dtype=np.int32 if value_field else np.uint8,
                all_touched=True,
            )
            self._store(name, arr, grid,
                        extra=f"赋值方式: {'属性字段 ' + value_field if value_field else '存在性=1'}")
        except Exception as e:
            logger.exception("矢量栅格化失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    # ------------------------------------------------------------------
    # 2. 距离证据 + 缓冲环带
    # ------------------------------------------------------------------
    def add_proximity_layer(self):
        """距断裂 / 距侵入体距离证据层，可同时生成缓冲环带分级。"""
        try:
            layer, default_name = self._pick_vector("选择线/点矢量（断裂、岩体边界、矿点）")
            if layer is None:
                return
            name, ok = QInputDialog.getText(
                self.main_window, "证据层名称", "距离证据层名称:", text=f"dist_{default_name}")
            if not ok or not name:
                return
            grid = self._ensure_grid(layer)
            if grid is None:
                return
            # 默认截断距离取网格短边的 1/4，是个中庸的起点
            span = min(grid.bounds[2] - grid.bounds[0], grid.bounds[3] - grid.bounds[1])
            maxd, ok2 = QInputDialog.getDouble(
                self.main_window, "距离截断",
                "最大统计距离（CRS 单位，0=不截断）:",
                value=round(span / 4.0, 6), decimals=6, min=0.0, max=1e9)
            if not ok2:
                return
            dist = proximity_layer(layer, grid,
                                   max_distance=maxd if maxd > 0 else None,
                                   all_touched=True)
            self.main_window.evidence_layers = getattr(self.main_window, 'evidence_layers', None) or {}
            self.main_window.evidence_layers[name] = dist

            brk, ok3 = QInputDialog.getText(
                self.main_window, "缓冲环带（可选）",
                "输入距离断点，逗号分隔（如 0.02,0.05,0.1）；留空跳过:")
            extra = ""
            if ok3 and brk.strip():
                breaks = [float(b) for b in brk.replace('，', ',').split(',') if b.strip()]
                zones = buffer_zones(dist, breaks)
                zname = f"{name}_zone"
                self.main_window.evidence_layers[zname] = zones
                counts = np.bincount(zones.ravel())
                extra = (f"已附加环带层 '{zname}'：\n  " +
                         "  ".join(f"带{i}:{c}" for i, c in enumerate(counts)))
            self._store(name, dist, grid, extra=extra)
        except Exception as e:
            logger.exception("距离证据层生成失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    # ------------------------------------------------------------------
    # 3. 密度证据
    # ------------------------------------------------------------------
    def add_density_layer(self):
        """断裂密度 / 矿点密度证据层。"""
        try:
            layer, default_name = self._pick_vector("选择矢量（断裂、矿点）")
            if layer is None:
                return
            name, ok = QInputDialog.getText(
                self.main_window, "证据层名称", "密度证据层名称:", text=f"dens_{default_name}")
            if not ok or not name:
                return
            grid = self._ensure_grid(layer)
            if grid is None:
                return
            span = min(grid.bounds[2] - grid.bounds[0], grid.bounds[3] - grid.bounds[1])
            radius, ok2 = QInputDialog.getDouble(
                self.main_window, "统计半径", "圆窗半径（CRS 单位）:",
                value=round(span / 10.0, 6), decimals=6, min=grid.resolution, max=1e9)
            if not ok2:
                return
            dens = density_layer(layer, grid, radius=radius, all_touched=True)
            self._store(name, dens, grid, extra=f"统计半径: {radius}")
        except Exception as e:
            logger.exception("密度证据层生成失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    # ------------------------------------------------------------------
    # 4. 接触带证据
    # ------------------------------------------------------------------
    def add_contact_zone(self):
        """从已有岩性/侵入体证据层提取接触带。"""
        try:
            layers = getattr(self.main_window, 'evidence_layers', None)
            grid = getattr(self.main_window, 'evidence_grid', None)
            if not layers or grid is None:
                QMessageBox.information(
                    self.main_window, "提示",
                    "请先用「矢量 → 栅格证据层」按属性字段生成岩性/侵入体代码层")
                return
            src, ok = QInputDialog.getItem(
                self.main_window, "接触带提取", "选择岩性/侵入体代码层:",
                list(layers.keys()), 0, False)
            if not ok:
                return
            arr = layers[src]
            codes = sorted(set(np.unique(arr).tolist()) - {0})
            code_txt, ok2 = QInputDialog.getText(
                self.main_window, "侵入体代码（可选）",
                f"该层现有代码: {codes}\n输入侵入体代码（逗号分隔）；留空=提取全部岩性界线:")
            target = None
            if ok2 and code_txt.strip():
                target = [float(c) for c in code_txt.replace('，', ',').split(',') if c.strip()]
            width, ok3 = QInputDialog.getDouble(
                self.main_window, "接触带宽度", "向两侧扩展宽度（CRS 单位，0=仅界线）:",
                value=round(grid.resolution * 2, 6), decimals=6, min=0.0, max=1e9)
            if not ok3:
                return
            cz = contact_zone(arr, grid, target_codes=target,
                              width=width if width > 0 else None)
            name = f"contact_{src}"
            self._store(name, cz, grid,
                        extra=f"来源: {src}  侵入体代码: {target or '全部界线'}  宽度: {width}")
        except Exception as e:
            logger.exception("接触带提取失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    # ------------------------------------------------------------------
    # 汇总 / 导出
    # ------------------------------------------------------------------
    def show_evidence_summary(self):
        layers = getattr(self.main_window, 'evidence_layers', None)
        if not layers:
            QMessageBox.information(self.main_window, "提示", "尚无证据层，请先加载矢量→栅格")
            return
        grid = getattr(self.main_window, 'evidence_grid', None)
        text = (f"统一网格: {grid.shape if grid else '未定义'}   "
                f"CRS={grid.crs if grid else '-'}   "
                f"分辨率={grid.resolution if grid else '-'}\n"
                f"共 {len(layers)} 个证据层：\n\n")
        for name, arr in layers.items():
            text += (f"  {name}: shape={arr.shape}, dtype={arr.dtype}, "
                     f"范围=[{float(np.nanmin(arr)):.4g}, {float(np.nanmax(arr)):.4g}], "
                     f"非零={int((arr != 0).sum())}\n")
        QMessageBox.information(self.main_window, "证据层汇总", text)

    def reset_evidence(self):
        """清空全部证据层并重置统一网格（改用其他参考影像/分辨率时使用）。"""
        n = len(getattr(self.main_window, 'evidence_layers', None) or {})
        if n == 0 and getattr(self.main_window, 'evidence_grid', None) is None:
            QMessageBox.information(self.main_window, "提示", "当前没有证据层")
            return
        ret = QMessageBox.question(
            self.main_window, "确认重置",
            f"将清空 {n} 个证据层并重置统一网格，是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ret != QMessageBox.Yes:
            return
        self.main_window.evidence_layers = {}
        self.main_window.evidence_grid = None
        if hasattr(self.main_window, 'ml_controller'):
            try:
                self.main_window.ml_controller.refresh_raster_features()
            except Exception:
                pass
        QMessageBox.information(self.main_window, "已重置", "证据层与统一网格已清空")
        logger.info("证据层已清空，统一网格已重置")

    def export_evidence(self):
        layers = getattr(self.main_window, 'evidence_layers', None)
        grid = getattr(self.main_window, 'evidence_grid', None)
        if not layers or grid is None:
            QMessageBox.information(self.main_window, "提示", "请先生成证据层与统一网格")
            return
        options = ['【全部导出到文件夹】'] + list(layers.keys())
        name, ok = QInputDialog.getItem(
            self.main_window, "导出证据层", "选择要导出的证据层:", options, 0, False)
        if not ok:
            return
        try:
            if name == options[0]:
                d = QFileDialog.getExistingDirectory(self.main_window, "选择导出文件夹")
                if not d:
                    return
                for k, arr in layers.items():
                    save_layer_as_geotiff(arr, grid, os.path.join(d, f"{k}.tif"),
                                          dtype=arr.dtype)
                QMessageBox.information(self.main_window, "导出成功",
                                        f"已导出 {len(layers)} 个证据层到:\n{d}")
            else:
                path, _ = QFileDialog.getSaveFileName(
                    self.main_window, "导出为 GeoTIFF", f"{name}.tif", "GeoTIFF (*.tif)")
                if not path:
                    return
                save_layer_as_geotiff(layers[name], grid, path, dtype=layers[name].dtype)
                QMessageBox.information(self.main_window, "导出成功", f"已保存: {path}")
        except Exception as e:
            logger.exception("证据层导出失败")
            QMessageBox.critical(self.main_window, "失败", str(e))
