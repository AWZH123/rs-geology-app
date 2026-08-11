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
from typing import Any, Dict, List, Optional, Union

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
                 steps: Optional[List[Union[WorkflowStep, Dict]]] = None,
                 output_dir: str = '.'):
        self.name = name or '未命名工作流'
        self.inputs = inputs or {}
        self.output_dir = Path(output_dir)
        self.steps = [
            WorkflowStep.from_dict(s) if isinstance(s, dict) else s
            for s in (steps or [])
        ]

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

        elif op == 'load_multiband_file':
            from ..core.io.rs_data import RemoteSensingData
            file_path = params.get('file') or ctx.inputs.get('file')
            if not file_path:
                raise WorkflowError("inputs 或 params 中缺少 file 路径")
            preset = params.get('satellite_preset') or ctx.inputs.get('satellite')
            band_order = params.get('band_order')
            band_names = params.get('band_names')
            ctx.rs_data = RemoteSensingData.from_multiband_file(
                file_path,
                satellite_preset=preset,
                band_order=band_order,
                band_names=band_names)
            logger.info(f"加载多波段文件: {file_path}, 波段: {ctx.rs_data.names}")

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

        elif op == 'cloud_mask':
            if ctx.rs_data is None:
                raise WorkflowError("云掩膜前必须先加载数据")
            from ..core.preprocessing.cloud_mask import cloud_mask_summary
            mask_kwargs = {}
            for k in ['mask_cloud', 'mask_cloud_shadow', 'mask_snow',
                      'mask_dilated_cloud', 'mask_cirrus', 'classes_to_mask']:
                if k in params:
                    mask_kwargs[k] = params[k]
            new_rs = ctx.rs_data.apply_cloud_mask(**mask_kwargs)
            ctx.rs_data = new_rs
            summary = cloud_mask_summary(new_rs.get_cloud_mask())
            ctx.set('cloud_mask_summary', summary)
            logger.info(f"云掩膜完成: {summary}")

        elif op == 'unify_resolution':
            if ctx.rs_data is None:
                raise WorkflowError("统一分辨率前必须先加载数据")
            from ..core.preprocessing.registration import unify_bands_resolution
            resolution = params.get('resolution')
            if resolution is not None:
                resolution = tuple(resolution)
            ctx.rs_data = unify_bands_resolution(ctx.rs_data, resolution=resolution)

        elif op == 'coregister':
            if ctx.rs_data is None:
                raise WorkflowError("自动配准前必须先加载数据")
            from ..core.preprocessing.registration import auto_coregister
            ref_band = params.get('ref_band')
            band_names = params.get('band_names', ctx.rs_data.names)
            ctx.rs_data = auto_coregister(
                ctx.rs_data, ref_band_name=ref_band, band_names=band_names,
                n_features=params.get('n_features', 500),
                min_matches=params.get('min_matches', 10))

        elif op == 'continuum_removal':
            if ctx.rs_data is None:
                raise WorkflowError("连续统去除前必须先加载数据")
            from ..core.rs_algorithms.hyperspectral import continuum_removal, get_spectral_cube
            band_names = params.get('band_names', ctx.rs_data.names)
            cube, wavelengths, sorted_names = get_spectral_cube(ctx.rs_data, band_names)
            cr = continuum_removal(cube, wavelengths)
            ctx.set('continuum_removed', cr)
            ctx.set('continuum_wavelengths', wavelengths)
            ctx.set('continuum_band_names', sorted_names)
            logger.info("连续统去除完成")

        elif op == 'sff':
            if ctx.rs_data is None:
                raise WorkflowError("SFF 前必须先加载数据")
            from ..core.rs_algorithms.hyperspectral import sff_from_rs
            references = params.get('references', {})
            if not references:
                raise WorkflowError("SFF 步骤缺少 references 参数")
            references = {k: np.array(v, dtype=np.float32) for k, v in references.items()}
            band_names = params.get('band_names', ctx.rs_data.names)
            results = sff_from_rs(ctx.rs_data, references, band_names=band_names,
                                  continuum_remove=params.get('continuum_remove', True))
            ctx.set('sff_results', results)
            for ref_name, ref_res in results.items():
                self._maybe_export(ctx, {'export': params.get(f'export_fit_{ref_name}')},
                                   f'sff_fit_{ref_name}', ref_res['fit'])
                self._maybe_export(ctx, {'export': params.get(f'export_rms_{ref_name}')},
                                   f'sff_rms_{ref_name}', ref_res['rms'])

        elif op == 'glcm_texture':
            if ctx.rs_data is None:
                raise WorkflowError("GLCM 纹理分析前必须先加载数据")
            from ..core.rs_algorithms.texture import texture_features_for_rs
            band_name = params.get('band_name') or ctx.rs_data.find_band_by_role('nir') or ctx.rs_data.names[0]
            tex = texture_features_for_rs(
                ctx.rs_data, band_name=band_name,
                window_size=params.get('window_size', 7),
                feature=params.get('feature', 'contrast'))
            ctx.set(f"texture_{params.get('feature', 'contrast')}", tex)
            self._maybe_export(ctx, params, 'texture', tex)

        elif op == 'change_detection':
            from ..core.rs_algorithms.change_detection import (
                difference_change, ratio_change, cva_change, temporal_trend,
                change_detection_summary)
            method = params.get('method', 'difference')
            images = params.get('images')
            if images is None:
                raise WorkflowError("change_detection 需要 images 参数")
            if method == 'trend':
                imgs = [np.array(img, dtype=np.float32) for img in images]
                trend = temporal_trend(imgs)
                ctx.set('change_trend', trend)
            else:
                before = np.array(images[0], dtype=np.float32)
                after = np.array(images[1], dtype=np.float32)
                threshold = params.get('threshold')
                if method == 'difference':
                    result = difference_change(before, after, threshold)
                elif method == 'ratio':
                    result = ratio_change(before, after, threshold)
                elif method == 'cva':
                    result = cva_change(before, after, threshold)
                else:
                    raise WorkflowError(f"未知变化检测方法: {method}")
                ctx.set('change_map', result)
                ctx.set('change_summary', change_detection_summary(result))
                self._maybe_export(ctx, params, 'change', result)

        elif op == 'wofe':
            from ..core.ml.weights_of_evidence import wofe_pipeline
            evidence_layers = params.get('evidence_layers')
            deposits = params.get('deposits')
            if evidence_layers is None or deposits is None:
                raise WorkflowError("wofe 步骤需要 evidence_layers 和 deposits 参数")
            evidence_layers = {k: np.array(v, dtype=np.float32) for k, v in evidence_layers.items()}
            deposits = np.array(deposits, dtype=np.float32)
            res = wofe_pipeline(evidence_layers, deposits,
                                prior_prob=params.get('prior_prob', 0.5),
                                min_contrast=params.get('min_contrast'))
            ctx.set('wofe_result', res)
            self._maybe_export(ctx, params, 'wofe_prediction', res['prediction'])

        elif op == 'fuzzy':
            from ..core.ml.fuzzy_logic import fuzzy_pipeline
            evidence_layers = params.get('evidence_layers')
            fuzzy_configs = params.get('fuzzy_configs')
            if evidence_layers is None or fuzzy_configs is None:
                raise WorkflowError("fuzzy 步骤需要 evidence_layers 和 fuzzy_configs 参数")
            evidence_layers = {k: np.array(v, dtype=np.float32) for k, v in evidence_layers.items()}
            res = fuzzy_pipeline(evidence_layers, fuzzy_configs,
                                 operator=params.get('operator', 'gamma'),
                                 weights=params.get('weights'),
                                 gamma=params.get('gamma', 0.5))
            ctx.set('fuzzy_result', res)
            self._maybe_export(ctx, params, 'fuzzy_aggregated', res['aggregated'])

        elif op == 'ahp':
            from ..core.ml.ahp import ahp_pipeline
            criteria = params.get('criteria')
            comparisons = params.get('comparisons')
            evidence_layers = params.get('evidence_layers')
            if criteria is None or evidence_layers is None:
                raise WorkflowError("ahp 步骤需要 criteria 和 evidence_layers 参数")
            evidence_layers = {k: np.array(v, dtype=np.float32) for k, v in evidence_layers.items()}
            res = ahp_pipeline(criteria, comparisons, evidence_layers,
                               normalize_layers=params.get('normalize_layers', True))
            ctx.set('ahp_result', res)
            self._maybe_export(ctx, params, 'ahp_favorability', res['favorability'])

        elif op == 'spatial_features':
            from ..core.ml.spatial_features import build_spatial_feature_stack
            shape = tuple(params.get('shape'))
            features = params.get('features', [])
            transform = None
            if ctx.rs_data is not None:
                transform = ctx.rs_data.profile.get('transform')
            stack = build_spatial_feature_stack(shape, transform=transform, features=features)
            ctx.set('spatial_features', stack)
            for name, arr in stack.items():
                self._maybe_export(ctx, {'export': params.get(f'export_{name}')}, name, arr)

        elif op == 'trinity_composite':
            from .ml.trinity import weighted_trinity_map, trinity_roles_default
            evidence = {}
            if params.get('evidence_layers'):
                evidence.update({k: np.asarray(v, dtype=np.float32)
                                 for k, v in params['evidence_layers'].items()})
            if ctx.variables.get('evidence_layers'):
                evidence.update({k: np.asarray(v, dtype=np.float32)
                                 for k, v in ctx.variables['evidence_layers'].items()})
            # 自动从中间结果收集 2D 数组作为证据层
            prefixes = ('index_', 'alteration_', 'crosta_', 'wofe_', 'fuzzy_',
                        'ahp_', 'texture_', 'pca_', 'sam_')
            for k, v in ctx.variables.items():
                if k in evidence or not isinstance(v, np.ndarray) or v.ndim != 2:
                    continue
                if k.startswith(prefixes):
                    evidence[k] = v
            if not evidence:
                raise WorkflowError(
                    "trinity_composite 未找到任何证据层（请先生成 index/alteration/crosta 等）")
            roles = params.get('roles') or trinity_roles_default(list(evidence.keys()))
            result = weighted_trinity_map(
                evidence, roles,
                layer_weights=params.get('layer_weights'),
                category_weights=params.get('category_weights'))
            ctx.set('trinity_map', result['trinity_map'])
            ctx.set('trinity_category_maps', result['category_maps'])
            ctx.set('trinity_categorized', result['categorized'])
            ctx.set('trinity_info', result['info'])
            if params.get('export'):
                self._maybe_export(ctx, params, 'trinity_map', result['trinity_map'])
            info = result['info']
            logger.info(f"三位一体综合完成: 地质体{info['n_body']} "
                        f"结构面{info['n_plane']} 标志{info['n_marker']}")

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
        'load_folder', 'load_multiband_file', 'load_simulated', 'toa_correction',
        'rgb_composite', 'false_color', 'index',
        'pca', 'mnf', 'crosta', 'alteration', 'lineament', 'sam',
        'cloud_mask', 'unify_resolution', 'coregister',
        'continuum_removal', 'sff', 'glcm_texture', 'change_detection',
        'wofe', 'fuzzy', 'ahp', 'spatial_features',
        'trinity_composite',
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
