# -*- coding: utf-8 -*-
"""
遥感地质指数库
支持按名称索引、按波长自动匹配、以及自定义表达式。
"""

import numpy as np
import logging
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


class IndexLibrary:
    """地质指数库。"""

    # 名称 -> (λ1, λ2, 描述)
    _LANDSAT8_INDEX_DEFS = {
        'iron_oxide_1': ({
            'expr': 'B4 / B3',
            'name_cn': '铁染指数1',
            'desc': '铁氧化物增强，Landsat B4/B3',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM'],
        }),
        'iron_oxide_2': ({
            'expr': 'B2 / B1',
            'name_cn': '铁染指数2',
            'desc': '铁氧化物，B2/B1（TM/ETM+）',
            'applicable': ['Landsat 7 ETM+', 'Landsat 5 TM'],
        }),
        'hydroxyl_clay': ({
            'expr': 'B6 / B7',
            'name_cn': '羟基/粘土指数',
            'desc': '羟基和粘土矿物，Landsat B6/B7',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM'],
        }),
        'clay': ({
            'expr': '(B5 + B7) / B6',
            'name_cn': '粘土指数',
            'desc': '粘土矿物指数',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM'],
        }),
        'ndvi': ({
            'expr': '(B5 - B4) / (B5 + B4 + 1e-9)',
            'name_cn': '归一化植被指数',
            'desc': 'NDVI',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'evi': ({
            'expr': '2.5 * (B5 - B4) / (B5 + 6.0 * B4 - 7.5 * B2 + 1.0 + 1e-9)',
            'name_cn': '增强型植被指数',
            'desc': 'EVI',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'ndwi': ({
            'expr': '(B3 - B5) / (B3 + B5 + 1e-9)',
            'name_cn': '归一化水体指数',
            'desc': 'NDWI (McFeeters)',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'mndwi': ({
            'expr': '(B3 - B6) / (B3 + B6 + 1e-9)',
            'name_cn': '改进型归一化水体指数',
            'desc': 'MNDWI (Xu 2006)',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'ferrous': ({
            'expr': 'B6 / B5',
            'name_cn': '铁镁质指数',
            'desc': '含铁矿化，B6/B5',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM'],
        }),
    }

    # ASTER 矿物指数（基于波长中心 nm 的 SWIR 比值）
    _ASTER_INDEX_DEFS = {
        'aster_alunite': ({
            'expr': 'B6 / B4',
            'name_cn': '明矾石指数',
            'desc': 'ASTER 明矾石 Al-OH 2165/1650 nm',
            'applicable': ['ASTER'],
        }),
        'aster_kaolinite': ({
            'expr': 'B6 / B5',
            'name_cn': '高岭石指数',
            'desc': 'ASTER 高岭石 Al-OH 2165/2205 nm',
            'applicable': ['ASTER'],
        }),
        'aster_muscovite': ({
            'expr': 'B7 / B6',
            'name_cn': '白云母/绢云母指数',
            'desc': 'ASTER 白云母 Al-OH 2260/2165 nm',
            'applicable': ['ASTER'],
        }),
        'aster_chlorite': ({
            'expr': '(B8 + B9) / B6',
            'name_cn': '绿泥石指数',
            'desc': 'ASTER 绿泥石 Mg-OH (2330+2395)/2165 nm',
            'applicable': ['ASTER'],
        }),
        'aster_epidote': ({
            'expr': '(B6 + B9) / B8',
            'name_cn': '绿帘石指数',
            'desc': 'ASTER 绿帘石 (2165+2395)/2330 nm',
            'applicable': ['ASTER'],
        }),
        'aster_amphibole': ({
            'expr': '(B6 + B8) / B7',
            'name_cn': '角闪石指数',
            'desc': 'ASTER 角闪石 (2165+2330)/2260 nm',
            'applicable': ['ASTER'],
        }),
        'aster_dolomite': ({
            'expr': '(B6 + B9) / (B7 + B8)',
            'name_cn': '白云石指数',
            'desc': 'ASTER 白云石 (2165+2395)/(2260+2330) nm',
            'applicable': ['ASTER'],
        }),
        'aster_calcite': ({
            'expr': 'B8 / B6',
            'name_cn': '方解石指数',
            'desc': 'ASTER 方解石 2330/2165 nm',
            'applicable': ['ASTER'],
        }),
        'aster_alunite_kaolinite': ({
            'expr': 'B7 / B6',
            'name_cn': '明矾石-高岭石指数',
            'desc': 'ASTER 区分明矾石与高岭石 2260/2165 nm',
            'applicable': ['ASTER'],
        }),
        'aster_propylitic': ({
            'expr': '(B6 + B8) / (B5 + B9)',
            'name_cn': '青磐岩化指数',
            'desc': 'ASTER 青磐岩化 (绿泥石+绿帘石)/(2205+2395)',
            'applicable': ['ASTER'],
        }),
        'aster_argillic': ({
            'expr': '(B4 + B6) / B5',
            'name_cn': '泥化/粘土化指数',
            'desc': 'ASTER 泥化 (1650+2165)/2205 nm',
            'applicable': ['ASTER'],
        }),
        'aster_phyllic': ({
            'expr': '(B6 + B7) / B5',
            'name_cn': '绢英岩化指数',
            'desc': 'ASTER 绢英岩化 (2165+2260)/2205 nm',
            'applicable': ['ASTER'],
        }),
        'aster_advanced_argillic': ({
            'expr': 'B7 / B6',
            'name_cn': '高级泥化指数',
            'desc': 'ASTER 高级泥化（明矾石/高岭石）2260/2165 nm',
            'applicable': ['ASTER'],
        }),
        'aster_silica': ({
            'expr': 'B13 / B12',
            'name_cn': '硅化指数',
            'desc': 'ASTER TIR 硅化 10.59/9.07 μm',
            'applicable': ['ASTER'],
        }),
        'aster_quartz': ({
            'expr': 'B14 / B12',
            'name_cn': '石英指数',
            'desc': 'ASTER TIR 石英 11.32/9.07 μm',
            'applicable': ['ASTER'],
        }),
    }

    # Sentinel-2 MSI 矿物/蚀变指数
    _SENTINEL2_INDEX_DEFS = {
        's2_iron_oxide': ({
            'expr': 'B4 / B2',
            'name_cn': 'Sentinel-2 铁染指数',
            'desc': 'S2 铁氧化物 Red/Blue 665/493 nm',
            'applicable': ['Sentinel-2 MSI'],
        }),
        's2_hydroxyl_clay': ({
            'expr': 'B12 / B11',
            'name_cn': 'Sentinel-2 羟基/粘土指数',
            'desc': 'S2 羟基粘土 SWIR2/SWIR1 2202/1614 nm',
            'applicable': ['Sentinel-2 MSI'],
        }),
        's2_ferrous': ({
            'expr': 'B11 / B8',
            'name_cn': 'Sentinel-2 铁镁质指数',
            'desc': 'S2 含铁矿化 SWIR1/NIR 1614/833 nm',
            'applicable': ['Sentinel-2 MSI'],
        }),
        's2_ndvi': ({
            'expr': '(B8 - B4) / (B8 + B4 + 1e-9)',
            'name_cn': 'Sentinel-2 NDVI',
            'desc': 'S2 归一化植被指数',
            'applicable': ['Sentinel-2 MSI'],
        }),
        's2_mndwi': ({
            'expr': '(B3 - B11) / (B3 + B11 + 1e-9)',
            'name_cn': 'Sentinel-2 MNDWI',
            'desc': 'S2 改进型归一化水体指数',
            'applicable': ['Sentinel-2 MSI'],
        }),
    }

    # 通用热液蚀变/矿化指数
    _ALTERATION_INDEX_DEFS = {
        'rbd_swir1': ({
            'expr': 'B6 / (B5 + B7) * 2',
            'name_cn': 'SWIR1 相对吸收深度',
            'desc': 'ASTER 风格 Al-OH 吸收深度相对指数 (B6/(B5+B7)*2)',
            'applicable': ['ASTER'],
        }),
        'rbd_swir2': ({
            'expr': 'B6 / (B4 + B8) * 2',
            'name_cn': 'SWIR2 相对吸收深度',
            'desc': 'ASTER 风格 Mg-OH/Fe-OH 吸收深度相对指数 (B6/(B4+B8)*2)',
            'applicable': ['ASTER'],
        }),
        'swir_aloh': ({
            'expr': '(B7 + B5) / (B6 + 1e-9)',
            'name_cn': 'Al-OH 异常指数',
            'desc': 'ASTER Al-OH 包络线异常 (B7+B5)/B6',
            'applicable': ['ASTER'],
        }),
        'swir_mgoh': ({
            'expr': '(B8 + B9) / (B6 + 1e-9)',
            'name_cn': 'Mg-OH 异常指数',
            'desc': 'ASTER Mg-OH 包络线异常 (B8+B9)/B6',
            'applicable': ['ASTER'],
        }),
    }

    _INDEX_DEFS = {
        **_LANDSAT8_INDEX_DEFS,
        **_ASTER_INDEX_DEFS,
        **_SENTINEL2_INDEX_DEFS,
        **_ALTERATION_INDEX_DEFS,
    }

    @classmethod
    def list_indices(cls, source_filter: Optional[str] = None) -> List[Tuple[str, str, str]]:
        """返回 (key, 中文名, 描述) 列表。source_filter 不匹配时返回全部。"""
        result = []
        known_sources = set()
        for defn in cls._INDEX_DEFS.values():
            known_sources.update(defn['applicable'])

        # 如果 source_filter 未知或为 None，显示全部
        show_all = source_filter is None or source_filter not in known_sources

        for key, defn in cls._INDEX_DEFS.items():
            if not show_all and source_filter not in defn['applicable']:
                continue
            result.append((key, defn['name_cn'], defn['desc']))
        return result

    @classmethod
    def get_expr(cls, key: str) -> str:
        if key not in cls._INDEX_DEFS:
            raise KeyError(f"未知指数: {key}")
        return cls._INDEX_DEFS[key]['expr']

    @classmethod
    def get_def(cls, key: str) -> Dict:
        return cls._INDEX_DEFS.get(key)

    @classmethod
    def register_index(cls, key: str, expr: str, name_cn: str = '',
                       desc: str = '', applicable: Optional[List[str]] = None):
        """运行时注册新指数。"""
        cls._INDEX_DEFS[key] = {
            'expr': expr,
            'name_cn': name_cn or key,
            'desc': desc or f"自定义指数: {expr}",
            'applicable': applicable or [],
        }
        logger.info(f"注册指数: {key} = {expr}")

    @classmethod
    def unregister_index(cls, key: str):
        """删除自定义指数（内置指数亦可删除，谨慎使用）。"""
        if key in cls._INDEX_DEFS:
            del cls._INDEX_DEFS[key]

    @classmethod
    def get_user_plugin_dir(cls) -> Path:
        """返回用户自定义指数插件目录。"""
        plugin_dir = Path.home() / '.rs_geology' / 'plugins' / 'indices'
        plugin_dir.mkdir(parents=True, exist_ok=True)
        return plugin_dir

    @classmethod
    def create_example_plugin(cls):
        """在用户插件目录中创建示例自定义指数文件。"""
        plugin_dir = cls.get_user_plugin_dir()
        example = plugin_dir / 'example_custom_indices.json'
        if example.exists():
            return example
        data = {
            'my_iron_index': {
                'expr': 'B4 / B2',
                'name_cn': '自定义铁染指数',
                'desc': '示例：自定义 Landsat 风格铁染指数',
                'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM'],
            },
            'my_custom_ratio': {
                'expr': '(B5 - B3) / (B5 + B3 + 1e-9)',
                'name_cn': '自定义比值指数',
                'desc': '示例：自定义植被/土壤比值指数',
                'applicable': [],
            },
        }
        example.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        logger.info(f"已创建示例插件文件: {example}")
        return example

    @classmethod
    def load_plugins(cls, plugin_dir: Optional[Path] = None):
        """
        从插件目录加载自定义指数 JSON 文件。
        文件格式：{index_key: {expr, name_cn, desc, applicable}}
        """
        if plugin_dir is None:
            plugin_dir = cls.get_user_plugin_dir()
        plugin_dir = Path(plugin_dir)
        if not plugin_dir.exists():
            return 0

        count = 0
        for path in sorted(plugin_dir.glob('*.json')):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for key, defn in data.items():
                    if 'expr' not in defn:
                        logger.warning(f"插件 {path} 中的 {key} 缺少 expr，跳过")
                        continue
                    cls.register_index(
                        key=key,
                        expr=defn['expr'],
                        name_cn=defn.get('name_cn', key),
                        desc=defn.get('desc', ''),
                        applicable=defn.get('applicable', []),
                    )
                    count += 1
                logger.info(f"已加载插件: {path} ({len(data)} 个指数)")
            except Exception as e:
                logger.warning(f"加载插件 {path} 失败: {e}")
        return count


def band_ratio(rs_data, numerator: str, denominator: str, eps: float = 1e-9) -> np.ndarray:
    """简单波段比值。"""
    num = rs_data.require_band(numerator)
    den = rs_data.require_band(denominator)
    return num / (den + eps)


def compute_index(rs_data, index_key: str) -> np.ndarray:
    """按索引名称计算指数。"""
    from .band_math import safe_eval_expr
    expr = IndexLibrary.get_expr(index_key)
    return safe_eval_expr(rs_data, expr)
