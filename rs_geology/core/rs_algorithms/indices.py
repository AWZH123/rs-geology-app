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
            'expr_by_source': {
                'Landsat 8/9 OLI': 'B4 / B3',
                'Landsat 7 ETM+': 'B3 / B2',
                'Landsat 5 TM': 'B3 / B2',
                'Sentinel-2 MSI': 'B4 / B2',
            },
            'name_cn': '铁染指数1',
            'desc': '铁氧化物增强',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'iron_oxide_2': ({
            'expr': 'B2 / B1',
            'name_cn': '铁染指数2',
            'desc': '铁氧化物，B2/B1（TM/ETM+）',
            'applicable': ['Landsat 7 ETM+', 'Landsat 5 TM'],
        }),
        'hydroxyl_clay': ({
            'expr': 'B6 / B7',
            'expr_by_source': {
                'Landsat 8/9 OLI': 'B6 / B7',
                'Landsat 7 ETM+': 'B5 / B7',
                'Landsat 5 TM': 'B5 / B7',
                'Sentinel-2 MSI': 'B12 / B11',
            },
            'name_cn': '羟基/粘土指数',
            'desc': '羟基和粘土矿物',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'clay': ({
            'expr': '(B5 + B7) / B6',
            'expr_by_source': {
                'Landsat 8/9 OLI': '(B5 + B7) / B6',
                'Landsat 7 ETM+': '(B4 + B7) / B5',
                'Landsat 5 TM': '(B4 + B7) / B5',
                'Sentinel-2 MSI': '(B8A + B12) / B11',
            },
            'name_cn': '粘土指数',
            'desc': '粘土矿物指数',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'ndvi': ({
            'expr': '(B5 - B4) / (B5 + B4 + 1e-9)',
            'expr_by_source': {
                'Landsat 8/9 OLI': '(B5 - B4) / (B5 + B4 + 1e-9)',
                'Landsat 7 ETM+': '(B4 - B3) / (B4 + B3 + 1e-9)',
                'Landsat 5 TM': '(B4 - B3) / (B4 + B3 + 1e-9)',
                'Sentinel-2 MSI': '(B8 - B4) / (B8 + B4 + 1e-9)',
            },
            'name_cn': '归一化植被指数',
            'desc': 'NDVI',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'evi': ({
            'expr': '2.5 * (B5 - B4) / (B5 + 6.0 * B4 - 7.5 * B2 + 1.0 + 1e-9)',
            'expr_by_source': {
                'Landsat 8/9 OLI': '2.5 * (B5 - B4) / (B5 + 6.0 * B4 - 7.5 * B2 + 1.0 + 1e-9)',
                'Landsat 7 ETM+': '2.5 * (B4 - B3) / (B4 + 6.0 * B3 - 7.5 * B1 + 1.0 + 1e-9)',
                'Landsat 5 TM': '2.5 * (B4 - B3) / (B4 + 6.0 * B3 - 7.5 * B1 + 1.0 + 1e-9)',
                'Sentinel-2 MSI': '2.5 * (B8 - B4) / (B8 + 6.0 * B4 - 7.5 * B2 + 1.0 + 1e-9)',
            },
            'name_cn': '增强型植被指数',
            'desc': 'EVI',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'ndwi': ({
            'expr': '(B3 - B5) / (B3 + B5 + 1e-9)',
            'expr_by_source': {
                'Landsat 8/9 OLI': '(B3 - B5) / (B3 + B5 + 1e-9)',
                'Landsat 7 ETM+': '(B2 - B4) / (B2 + B4 + 1e-9)',
                'Landsat 5 TM': '(B2 - B4) / (B2 + B4 + 1e-9)',
                'Sentinel-2 MSI': '(B3 - B8) / (B3 + B8 + 1e-9)',
            },
            'name_cn': '归一化水体指数',
            'desc': 'NDWI (McFeeters)',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'mndwi': ({
            'expr': '(B3 - B6) / (B3 + B6 + 1e-9)',
            'expr_by_source': {
                'Landsat 8/9 OLI': '(B3 - B6) / (B3 + B6 + 1e-9)',
                'Landsat 7 ETM+': '(B2 - B5) / (B2 + B5 + 1e-9)',
                'Landsat 5 TM': '(B2 - B5) / (B2 + B5 + 1e-9)',
                'Sentinel-2 MSI': '(B3 - B11) / (B3 + B11 + 1e-9)',
            },
            'name_cn': '改进型归一化水体指数',
            'desc': 'MNDWI (Xu 2006)',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
        }),
        'ferrous': ({
            'expr': 'B6 / B5',
            'expr_by_source': {
                'Landsat 8/9 OLI': 'B6 / B5',
                'Landsat 7 ETM+': 'B5 / B4',
                'Landsat 5 TM': 'B5 / B4',
                'Sentinel-2 MSI': 'B11 / B8',
            },
            'name_cn': '铁镁质指数',
            'desc': '含铁矿化',
            'applicable': ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM', 'Sentinel-2 MSI'],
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

    # 记录初始内置 key，供 reset_builtins 复位（与插件区分）。
    _BUILTIN_KEYS = set(_INDEX_DEFS.keys())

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
    def get_expr(cls, key: str, source: Optional[str] = None) -> str:
        if key not in cls._INDEX_DEFS:
            raise KeyError(f"未知指数: {key}")
        defn = cls._INDEX_DEFS[key]
        if source:
            by_source = defn.get('expr_by_source', {})
            if source in by_source:
                return by_source[source]
        return defn['expr']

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

    # 各数据源可用波段词表（用于自定义指数公式校验）。
    # 键与 defn['applicable'] 中的字符串保持一致；值为该源合法波段名集合。
    BAND_VOCAB = {
        'Landsat 8/9 OLI': [f'B{i}' for i in range(1, 12)],          # B1..B11
        'Landsat 7 ETM+': [f'B{i}' for i in range(1, 9)],            # B1..B8
        'Landsat 5 TM': [f'B{i}' for i in range(1, 8)],              # B1..B7
        'Sentinel-2 MSI': [f'B{i}' for i in range(1, 13)] + ['B8A'], # B1..B12 + B8A
        'ASTER': [f'B{i}' for i in range(1, 15)],                    # B1..B14 (VNIR+SWIR+TIR)
        'WorldView': [f'B{i}' for i in range(1, 9)],                 # B1..B8 (多光谱；WV-3 另有 SWIR8)
    }

    @classmethod
    def validate_index_expr(cls, expr: str, source: Optional[str] = None,
                            available_bands: Optional[List[str]] = None) -> Dict:
        """
        校验自定义指数表达式，返回诊断信息。

        校验内容：
          1. 可解析为 ast 表达式；
          2. 仅含 safe_eval_expr 允许节点（常量/波段名/四则/一元/白名单函数）；
          3. 引用的波段名（B1..）合法：
             - 若给定 source 且词表存在 -> 必须在 BAND_VOCAB[source] 中；
             - 若给定 available_bands -> 必须在其内；
             - 否则仅做形如 'B<数字>' 的宽松校验。

        Returns:
            {'ok': bool, 'error': str, 'referenced_bands': list, 'needs_source': bool}
        """
        import ast as _ast
        expr = (expr or '').strip()
        result = {'ok': False, 'error': '', 'referenced_bands': [], 'needs_source': False}

        if not expr:
            result['error'] = '表达式为空'
            return result

        # 语法解析
        try:
            tree = _ast.parse(expr, mode='eval')
        except SyntaxError as e:
            result['error'] = f'语法错误: {e}'
            return result

        referenced = []
        allowed_funcs = {'sqrt', 'log', 'log10', 'exp', 'abs', 'sin', 'cos', 'tan',
                         'max', 'min', 'clip', 'where'}
        allowed_binops = (_ast.Add, _ast.Sub, _ast.Mult,
                          _ast.Div, _ast.Pow, _ast.Mod)
        allowed_unary = (_ast.UAdd, _ast.USub)

        def visit(node):
            if isinstance(node, _ast.Expression):
                return visit(node.body)
            if isinstance(node, _ast.Constant):
                if not isinstance(node.value, (int, float)):
                    raise ValueError(f'不支持的常量: {node.value!r}')
                return
            if isinstance(node, _ast.Name):
                name = node.id
                if name in allowed_funcs:
                    return
                # 波段名：优先匹配可用波段（大小写不敏感），否则宽松接受 B<数字>
                if available_bands and (name in available_bands
                                        or name.upper() in {b.upper() for b in available_bands}):
                    referenced.append(name)
                    return
                if name[:1].upper() == 'B' and name[1:].isdigit():
                    referenced.append(name)
                    return
                raise ValueError(f'未定义的变量或函数: {name}')
            if isinstance(node, _ast.BinOp):
                if type(node.op) not in allowed_binops:
                    raise ValueError(f'不支持的运算符: {type(node.op).__name__}')
                visit(node.left); visit(node.right)
                return
            if isinstance(node, _ast.UnaryOp):
                if type(node.op) not in allowed_unary:
                    raise ValueError(f'不支持的一元运算符: {type(node.op).__name__}')
                visit(node.operand)
                return
            if isinstance(node, _ast.Call):
                if not isinstance(node.func, _ast.Name) or node.func.id not in allowed_funcs:
                    raise ValueError('表达式中只允许调用白名单函数 (sqrt/log/abs/...)')
                for a in node.args:
                    visit(a)
                for kw in node.keywords:
                    visit(kw.value)
                return
            raise ValueError(f'不支持的语法: {type(node).__name__}')

        try:
            visit(tree)
        except ValueError as e:
            result['error'] = str(e)
            return result

        referenced = sorted(set(referenced), key=lambda s: (not s[0].isupper(), s))
        result['referenced_bands'] = referenced

        # 波段名合法性（按源词表）
        vocab = None
        if source and source in cls.BAND_VOCAB:
            vocab = set(cls.BAND_VOCAB[source])
        elif available_bands:
            vocab = set(available_bands)
        if vocab:
            bad = [b for b in referenced if b not in vocab and b.upper() not in {v.upper() for v in vocab}]
            if bad:
                result['error'] = (
                    f'波段 {", ".join(bad)} 不在数据源「{source or "所选"}」的可用波段中。'
                    f'可用: {", ".join(sorted(vocab))}'
                )
                return result

        if not referenced:
            # 纯常数表达式（如 "1.0"）允许但无意义；给出提示而非报错
            result['error'] = '表达式未引用任何波段（请检查波段名，如 B4/B5）'
            result['needs_source'] = bool(source)
            result['ok'] = False
            return result

        result['ok'] = True
        result['error'] = ''
        return result

    @classmethod
    def list_plugin_indices(cls, plugin_dir: Optional[Path] = None) -> List[Tuple[str, Dict, str]]:
        """列出插件目录下所有自定义指数：(key, defn, file_path)。"""
        if plugin_dir is None:
            plugin_dir = cls.get_user_plugin_dir()
        plugin_dir = Path(plugin_dir)
        out = []
        if not plugin_dir.exists():
            return out
        for path in sorted(plugin_dir.glob('*.json')):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for key, defn in data.items():
                    if isinstance(defn, dict) and 'expr' in defn:
                        out.append((key, defn, str(path)))
            except Exception as e:
                logger.warning(f"读取插件文件 {path} 失败: {e}")
        return out

    @classmethod
    def write_plugin_index(cls, key: str, expr: str, name_cn: str = '', desc: str = '',
                           applicable: Optional[List[str]] = None,
                           plugin_file: Optional[Path] = None,
                           overwrite: bool = False) -> Path:
        """
        将自定义矿物指数固化（写入）到插件 JSON 文件。

        会先调用 validate_index_expr(expr, source=applicable[0] if applicable else None)。
        默认写至用户插件目录的 custom_indices.json；plugin_file 可指定具体文件。
        返回写入的文件路径。
        """
        key = (key or '').strip()
        if not key:
            raise ValueError('指数 key 不能为空')
        source = applicable[0] if applicable else None
        diag = cls.validate_index_expr(expr, source=source)
        if not diag['ok']:
            raise ValueError(f'指数公式校验未通过: {diag["error"]}')

        if plugin_file is None:
            plugin_dir = cls.get_user_plugin_dir()
            plugin_file = plugin_dir / 'custom_indices.json'
        plugin_file = Path(plugin_file)
        plugin_file.parent.mkdir(parents=True, exist_ok=True)

        data = {}
        if plugin_file.exists():
            try:
                with open(plugin_file, 'r', encoding='utf-8') as f:
                    data = json.load(f) or {}
            except Exception as e:
                logger.warning(f"读取已有插件文件失败，将以新文件覆盖: {e}")
                data = {}
        if key in data and not overwrite:
            raise ValueError(f'key「{key}」已存在于 {plugin_file.name}，请改名或勾选覆盖')
        data[key] = {
            'expr': expr,
            'name_cn': name_cn or key,
            'desc': desc or f'自定义矿物指数: {expr}',
            'applicable': applicable or [],
        }
        with open(plugin_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"已写入自定义指数 {key} -> {plugin_file}")
        return plugin_file

    @classmethod
    def remove_plugin_index(cls, key: str, plugin_file: Optional[Path] = None) -> bool:
        """从插件文件中删除一个自定义指数。返回是否删除成功。"""
        if plugin_file is None:
            plugin_dir = cls.get_user_plugin_dir()
            # 在所有插件文件中查找并删除
            found = False
            for path in sorted(plugin_dir.glob('*.json')):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        data = json.load(f) or {}
                    if key in data:
                        del data[key]
                        with open(path, 'w', encoding='utf-8') as fw:
                            json.dump(data, fw, ensure_ascii=False, indent=2)
                        found = True
                except Exception as e:
                    logger.warning(f"处理插件文件 {path} 失败: {e}")
            if found:
                cls.reload_plugins(reset=True)  # 同步内存状态
            return found
        plugin_file = Path(plugin_file)
        if not plugin_file.exists():
            return False
        with open(plugin_file, 'r', encoding='utf-8') as f:
            data = json.load(f) or {}
        if key not in data:
            return False
        del data[key]
        with open(plugin_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        cls.reload_plugins(reset=True)  # 同步内存状态
        return True

    @classmethod
    def reset_builtins(cls):
        """将 _INDEX_DEFS 复位为初始内置指数（清空所有插件与运行时注册）。"""
        cls._INDEX_DEFS = {
            k: v for k, v in {
                **cls._LANDSAT8_INDEX_DEFS,
                **cls._ASTER_INDEX_DEFS,
                **cls._SENTINEL2_INDEX_DEFS,
                **cls._ALTERATION_INDEX_DEFS,
            }.items()
        }
        cls._BUILTIN_KEYS = set(cls._INDEX_DEFS.keys())

    @classmethod
    def reload_plugins(cls, reset: bool = True) -> int:
        """
        重新从插件目录热加载所有自定义指数。

        reset=True（默认）：先复位为内置指数再加载，保证删除/改名后内存状态与磁盘一致。
        reset=False：在现有 _INDEX_DEFS 基础上追加（用于启动时增量加载）。
        返回加载个数。
        """
        if reset:
            cls.reset_builtins()
        return cls.load_plugins()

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
    """按索引名称计算指数，自动根据数据源选择对应波段公式。"""
    from .band_math import safe_eval_expr
    source = getattr(rs_data, 'source', None)
    expr = IndexLibrary.get_expr(index_key, source=source)
    return safe_eval_expr(rs_data, expr)
