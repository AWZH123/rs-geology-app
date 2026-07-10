# -*- coding: utf-8 -*-
"""
批处理/工作流引擎
支持 JSON 工作流定义，可在 GUI 中保存，也可命令行复现。

示例 workflow.json:
{
  "name": "热液蚀变提取工作流",
  "inputs": {"folder": "data/LC08_L1TP_...", "satellite": "Landsat 8/9 OLI"},
  "steps": [
    {"name": "加载数据", "op": "load_folder", "params": {"satellite_preset": "Landsat 8/9 OLI"}},
    {"name": "TOA反射率", "op": "toa_correction", "params": {}},
    {"name": "假彩色", "op": "false_color", "params": {"export": "rgb.tif"}},
    {"name": "铁染指数", "op": "index", "params": {"index": "iron_oxide_1", "export": "iron.tif"}},
    {"name": "羟基指数", "op": "index", "params": {"index": "hydroxyl_clay", "export": "hydroxyl.tif"}},
    {"name": "Crosta", "op": "crosta", "params": {"export": "crosta.tif"}},
    {"name": "综合蚀变", "op": "alteration", "params": {"export_prefix": "alteration"}}
  ],
  "output_dir": "outputs/"
}
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger('rs_geology')


class WorkflowError(Exception):
    """工作流执行错误。"""


class WorkflowContext:
    """保存工作流运行时的数据和中间结果。"""

    def __init__(self, inputs: Dict[str, Any]):
        self.inputs = inputs
        self.variables: Dict[str, Any] = {}
        self.outputs: Dict[str, Any] = {}
        self.rs_data = None

    def set(self, key: str, value: Any):
        self.variables[key] = value

    def get(self, key: str, default=None):
        return self.variables.get(key, default)

    def resolve_path(self, path: str) -> Path:
        """解析路径，支持相对 output_dir 和绝对路径。"""
        p = Path(path)
        if p.is_absolute():
            return p
        out_dir = self.inputs.get('output_dir', '.')
        return Path(out_dir) / p


class WorkflowStep:
    """单个工作流步骤。"""

    def __init__(self, name: str, op: str, params: Optional[Dict] = None,
                 enabled: bool = True):
        self.name = name
        self.op = op
        self.params = params or {}
        self.enabled = enabled

    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'op': self.op,
            'params': self.params,
            'enabled': self.enabled,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'WorkflowStep':
        return cls(
            name=data.get('name', '未命名步骤'),
            op=data['op'],
            params=data.get('params', {}),
            enabled=data.get('enabled', True),
        )


class Workflow:
    """工作流对象：包含步骤列表和执行逻辑。"""

    def __init__(self, name: str = '', inputs: Optional[Dict] = None,
                 steps: Optional[List[WorkflowStep]] = None,
                 output_dir: str = '.'):
        self.name = name or '未命名工作流'
        self.inputs = inputs or {}
        self.output_dir = Path(output_dir)
        self.steps = steps or []

    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'inputs': self.inputs,
            'output_dir': str(self.output_dir),
            'steps': [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'Workflow':
        return cls(
            name=data.get('name', '未命名工作流'),
            inputs=data.get('inputs', {}),
            steps=[WorkflowStep.from_dict(s) for s in data.get('steps', [])],
            output_dir=data.get('output_dir', '.'),
        )

    def save(self, path: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"工作流已保存: {path}")

    @classmethod
    def load(cls, path: str) -> 'Workflow':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)

    def run(self, progress_callback=None) -> WorkflowContext:
        """执行工作流，返回运行上下文。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ctx = WorkflowContext({**self.inputs, 'output_dir': str(self.output_dir)})

        for i, step in enumerate(self.steps):
            if not step.enabled:
                logger.info(f"跳过步骤 [{i+1}/{len(self.steps)}]: {step.name}")
                continue
            logger.info(f"执行步骤 [{i+1}/{len(self.steps)}]: {step.name} ({step.op})")
            if progress_callback:
                progress_callback(i + 1, len(self.steps), step.name)
            self._execute_step(ctx, step)

        return ctx

    def _execute_step(self, ctx: WorkflowContext, step: WorkflowStep):
        op = step.op
        params = dict(step.params)

        if op == 'load_folder':
            from ..core.io.rs_data import RemoteSensingData
            folder = ctx.inputs.get('folder')
            if not folder:
                raise WorkflowError("inputs 中缺少 folder 路径")
            preset = params.get('satellite_preset') or ctx.inputs.get('satellite')
            ctx.rs_data = RemoteSensingData.from_folder(folder, satellite_preset=preset)
            logger.info(f"加载数据: {folder}, 波段: {ctx.rs_data.names}")

        elif op == 'load_simulated':
            from ..core.io.rs_data import RemoteSensingData
            size = params.get('size', 256)
            ctx.rs_data = RemoteSensingData.from_simulated(size=size)

        elif op == 'toa_correction':
            if ctx.rs_data is None:
                raise WorkflowError("TOA 校正前必须先加载数据")
            from ..core.preprocessing.radiometric import apply_landsat_toa
            ctx.rs_data = apply_landsat_toa(ctx.rs_data)

        elif op == 'rgb_composite':
            if ctx.rs_data is None:
                raise WorkflowError("RGB 合成前必须先加载数据")
            from ..core.rs_algorithms.composites import rgb_composite
            r, g, b = params.get('r', 'B4'), params.get('g', 'B3'), params.get('b', 'B2')
            rgb = rgb_composite(ctx.rs_data, r, g, b)
            ctx.set('rgb', rgb)
            self._maybe_export(ctx, params, 'rgb', rgb)

        elif op == 'false_color':
            if ctx.rs_data is None:
                raise WorkflowError("假彩色合成前必须先加载数据")
            from ..core.rs_algorithms.composites import false_color_composite
            rgb = false_color_composite(ctx.rs_data)
            ctx.set('false_color', rgb)
            self._maybe_export(ctx, params, 'false_color', rgb)

        elif op == 'index':
            if ctx.rs_data is None:
                raise WorkflowError("指数计算前必须先加载数据")
            from ..core.rs_algorithms.indices import compute_index
            index_key = params.get('index')
            if not index_key:
                raise WorkflowError("index 步骤缺少 index 参数")
            result = compute_index(ctx.rs_data, index_key)
            ctx.set(f"index_{index_key}", result)
            self._maybe_export(ctx, params, index_key, result)

        elif op == 'pca':
            if ctx.rs_data is None:
                raise WorkflowError("PCA 前必须先加载数据")
            from ..core.rs_algorithms.pca_crosta import pca_transform
            band_names = params.get('band_names', ctx.rs_data.names)
            pc_image, info = pca_transform(
                ctx.rs_data, band_names=band_names,
                n_components=params.get('n_components'),
                max_pixels=params.get('max_pixels', 50000),
                standardize=params.get('standardize', False))
            ctx.set('pca_image', pc_image)
            ctx.set('pca_info', info)
            self._maybe_export(ctx, params, 'pca', pc_image)

        elif op == 'mnf':
            if ctx.rs_data is None:
                raise WorkflowError("MNF 前必须先加载数据")
            from ..core.rs_algorithms.pca_crosta import mnf_transform
            band_names = params.get('band_names', ctx.rs_data.names)
            pc_image, info = mnf_transform(
                ctx.rs_data, band_names=band_names,
                n_components=params.get('n_components'),
                max_pixels=params.get('max_pixels', 50000))
            ctx.set('mnf_image', pc_image)
            ctx.set('mnf_info', info)
            self._maybe_export(ctx, params, 'mnf', pc_image)

        elif op == 'crosta':
            if ctx.rs_data is None:
                raise WorkflowError("Crosta 前必须先加载数据")
            from ..core.rs_algorithms.pca_crosta import crosta_pca
            band_names = params.get('band_names', ctx.rs_data.names)
            score, info = crosta_pca(
                ctx.rs_data, target_band_names=band_names,
                n_components=params.get('n_components'),
                max_pixels=params.get('max_pixels', 50000),
                iron_sign=params.get('iron_sign', 'positive'),
                hydroxyl_sign=params.get('hydroxyl_sign', 'negative'))
            ctx.set('crosta_score', score)
            ctx.set('crosta_info', info)
            self._maybe_export(ctx, params, 'crosta', score)

        elif op == 'alteration':
            if ctx.rs_data is None:
                raise WorkflowError("综合蚀变前必须先加载数据")
            from ..core.rs_algorithms.alteration import comprehensive_alteration
            prefix = params.get('export_prefix', 'alteration')
            iron, hydroxyl, combined = comprehensive_alteration(
                ctx.rs_data,
                iron_index=params.get('iron_index', 'iron_oxide_1'),
                hydroxyl_index=params.get('hydroxyl_index', 'hydroxyl_clay'),
                veg_mask=params.get('veg_mask', True),
                water_mask=params.get('water_mask', True),
                method=params.get('method', 'mean_std'),
                n_std=tuple(params.get('n_std', [1.0, 2.0])))
            ctx.set('alteration_iron', iron)
            ctx.set('alteration_hydroxyl', hydroxyl)
            ctx.set('alteration_combined', combined)
            self._maybe_export(ctx, {'export': params.get('export_iron', f'{prefix}_iron.tif')}, 'iron', iron)
            self._maybe_export(ctx, {'export': params.get('export_hydroxyl', f'{prefix}_hydroxyl.tif')}, 'hydroxyl', hydroxyl)
            self._maybe_export(ctx, {'export': params.get('export_combined', f'{prefix}_combined.tif')}, 'combined', combined)

        elif op == 'lineament':
            if ctx.rs_data is None:
                raise WorkflowError("线性构造前必须先加载数据")
            from ..core.rs_algorithms.lineament import lineament_extraction, extract_line_segments
            skeleton = lineament_extraction(
                ctx.rs_data, band=params.get('band', 'B6'),
                method=params.get('method', 'canny'),
                low_threshold=params.get('low_threshold', 0.05),
                high_threshold=params.get('high_threshold', 0.15),
                sigma=params.get('sigma', 1.0))
            ctx.set('lineament_skeleton', skeleton)
            if params.get('extract_segments', True):
                segments = extract_line_segments(
                    skeleton,
                    min_length=params.get('min_length', 20),
                    line_gap=params.get('line_gap', 10))
                ctx.set('lineament_segments', segments)
                self._maybe_export_vector(ctx, params, 'lineaments', segments)
            self._maybe_export(ctx, params, 'lineament', skeleton)

        elif op == 'sam':
            if ctx.rs_data is None:
                raise WorkflowError("SAM 前必须先加载数据")
            from ..core.rs_algorithms.sam import ppi_endmembers, spectral_angle_mapper
            band_names = params.get('band_names', ctx.rs_data.names)
            endmembers, _ = ppi_endmembers(
                ctx.rs_data,
                n_endmembers=params.get('n_endmembers', 3),
                n_iterations=params.get('n_iterations', 1000),
                band_names=band_names,
                max_pixels=params.get('max_pixels', 50000))
            threshold = params.get('angle_threshold', 0.15)
            for i, em in enumerate(endmembers):
                angle = spectral_angle_mapper(ctx.rs_data, em, band_names=band_names)
                ctx.set(f'sam_angle_{i}', angle)
                binary = (angle <= threshold).astype(np.uint8)
                self._maybe_export(ctx, {'export': params.get(f'export_{i}', f'sam_endmember_{i}.tif')}, f'sam_{i}', angle)
                self._maybe_export(ctx, {'export': params.get(f'export_binary_{i}', f'sam_endmember_{i}_binary.tif')}, f'sam_binary_{i}', binary)

        elif op == 'custom':
            # 自定义 Python 表达式，高级用户可用
            from ..core.rs_algorithms.band_math import safe_eval_expr
            if ctx.rs_data is None:
                raise WorkflowError("custom 步骤前必须先加载数据")
            expr = params.get('expr')
            if not expr:
                raise WorkflowError("custom 步骤缺少 expr 参数")
            result = safe_eval_expr(ctx.rs_data, expr)
            ctx.set('custom_result', result)
            self._maybe_export(ctx, params, 'custom', result)

        else:
            raise WorkflowError(f"未知操作: {op}")

    def _maybe_export(self, ctx: WorkflowContext, params: Dict, key: str, data: np.ndarray):
        """如果 params 中包含 export 路径，则导出为 GeoTIFF。"""
        export_path = params.get('export')
        if not export_path:
            return
        path = ctx.resolve_path(export_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if ctx.rs_data is None:
            logger.warning(f"无法导出 {key}：缺少地理参考信息")
            return
        ctx.rs_data.export_band(data, path, band_name=key)
        logger.info(f"已导出: {path}")

    def _maybe_export_vector(self, ctx: WorkflowContext, params: Dict, key: str, segments):
        export_path = params.get('export_vector')
        if not export_path or not segments:
            return
        from ..core.rs_algorithms.lineament import lineament_to_geodataframe
        path = ctx.resolve_path(export_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        gdf = lineament_to_geodataframe(
            segments,
            transform=ctx.rs_data.profile.get('transform') if ctx.rs_data else None,
            crs=ctx.rs_data.profile.get('crs') if ctx.rs_data else None)
        if path.suffix.lower() == '.shp':
            gdf.to_file(path, driver='ESRI Shapefile')
        else:
            gdf.to_file(path, driver='GeoJSON')
        logger.info(f"已导出矢量: {path}")


def list_available_ops() -> List[str]:
    """返回支持的操作列表。"""
    return [
        'load_folder', 'load_simulated', 'toa_correction',
        'rgb_composite', 'false_color', 'index',
        'pca', 'mnf', 'crosta', 'alteration', 'lineament', 'sam',
        'custom',
    ]


def validate_workflow(data: Dict) -> List[str]:
    """简单验证工作流 JSON，返回错误列表。"""
    errors = []
    if 'steps' not in data:
        errors.append("缺少 steps 字段")
        return errors
    ops = set(list_available_ops())
    for i, step in enumerate(data['steps']):
        if 'op' not in step:
            errors.append(f"第 {i+1} 步缺少 op 字段")
        elif step['op'] not in ops:
            errors.append(f"第 {i+1} 步未知操作: {step['op']}")
    return errors
