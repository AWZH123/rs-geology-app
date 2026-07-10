# -*- coding: utf-8 -*-
"""
CIPW 标准矿物计算（简化版）
基于全岩氧化物质量百分含量计算标准矿物分子数。

参考: Cox et al. (1979), Igneous Petrology.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


# 氧化物分子量
OXIDE_MW = {
    'SiO2': 60.084, 'TiO2': 79.866, 'Al2O3': 101.961, 'Fe2O3': 159.687,
    'FeO': 71.844, 'MnO': 70.937, 'MgO': 40.304, 'CaO': 56.077,
    'Na2O': 61.979, 'K2O': 94.196, 'P2O5': 141.944, 'Cr2O3': 151.990,
}

# 标准矿物分子量
MINERAL_MW = {
    'q': 60.084,        # 石英 Quartz
    'c': 100.089,       # 刚玉 Corundum
    'or': 556.664,      # 钾长石 Orthoclase
    'ab': 524.446,      # 钠长石 Albite
    'an': 278.209,      # 钙长石 Anorthite
    'ne': 284.107,      # 霞石 Nepheline
    'lc': 436.494,      # 白榴石 Leucite
    'di': 216.550,      # 透辉石 Diopside
    'wo': 116.164,      # 硅灰石 Wollastonite
    'en': 100.389,      # 顽火辉石 Enstatite
    'fs': 131.931,      # 铁辉石 Ferrosilite
    'fo': 140.691,      # 镁橄榄石 Forsterite
    'fa': 203.774,      # 铁橄榄石 Fayalite
    'mt': 231.539,      # 磁铁矿 Magnetite
    'il': 151.745,      # 钛铁矿 Ilmenite
    'hm': 159.687,      # 赤铁矿 Hematite
    'ap': 328.185,      # 磷灰石 Apatite
    'cc': 100.087,      # 方解石 Calcite
    'pr': 259.000,      # 黄铁矿 Pyrite (近似)
}


def _to_molecular(df: pd.DataFrame, col: str) -> pd.Series:
    """将氧化物 wt% 转换为分子数（每 100g 样品）。"""
    mw = OXIDE_MW[col]
    return pd.to_numeric(df[col], errors='coerce').fillna(0) / mw


def cipw_norm(df: pd.DataFrame,
              oxide_cols: Optional[Dict[str, str]] = None,
              adjust_fe: bool = True) -> pd.DataFrame:
    """
    计算 CIPW 标准矿物（wt%）。

    Args:
        oxide_cols: 列名映射，例如 {'SiO2': 'SiO2_wt%', ...}。
        adjust_fe: 是否将 Fe2O3 按 FeO=0.9*FeOt 分配（若未给出 FeO/Fe2O3 分开时）。
    """
    oxide_cols = oxide_cols or {}
    std_names = list(OXIDE_MW.keys())
    col_map = {ox: oxide_cols.get(ox, ox) for ox in std_names}

    # 确保列存在，缺失补 0
    for ox, col in col_map.items():
        if col not in df.columns:
            col_map[ox] = None

    # 分子数
    moles = pd.DataFrame(index=df.index)
    for ox, col in col_map.items():
        if col is None:
            moles[ox] = 0.0
        else:
            moles[ox] = _to_molecular(df, col)

    # 处理 Fe：如果没有 FeO 但有 Fe2O3，按 2:1 换算部分 Fe2O3 -> FeO
    # 这里采用简化策略：若 FeO=0 且 Fe2O3>0，将 Fe2O3 的 2/3 视为 FeO
    feo = moles['FeO'].values.copy()
    fe2o3 = moles['Fe2O3'].values.copy()
    if adjust_fe:
        mask = (feo == 0) & (fe2o3 > 0)
        feo[mask] = fe2o3[mask] * 2.0
        fe2o3[mask] = fe2o3[mask] - feo[mask] / 2.0
        fe2o3 = np.maximum(fe2o3, 0)
        moles['FeO'] = feo
        moles['Fe2O3'] = fe2o3

    results = []
    for idx in df.index:
        m = moles.loc[idx].to_dict()
        minerals = _cipw_single(m)
        results.append(minerals)

    result_df = pd.DataFrame(results, index=df.index)
    result_df = result_df.fillna(0)
    # 仅保留非全 0 的列
    result_df = result_df.loc[:, result_df.sum() > 0]
    return result_df


def _cipw_single(m: Dict[str, float]) -> Dict[str, float]:
    """对单个样品的分子数做 CIPW 配分。"""
    minerals = {k: 0.0 for k in MINERAL_MW.keys()}

    # 1. 磷灰石：P2O5 * 10/3 + CaO
    ap = m['P2O5'] * 10.0 / 3.0
    minerals['ap'] = ap * MINERAL_MW['ap']
    m['CaO'] -= ap * 3.0 / 10.0 * 3.0  # 消耗 CaO

    # 2. 钛铁矿
    il = m['TiO2']
    minerals['il'] = il * MINERAL_MW['il']
    m['FeO'] -= il

    # 3. 磁铁矿
    mt = m['Fe2O3']
    minerals['mt'] = mt * MINERAL_MW['mt']
    m['FeO'] -= mt

    # 4. 方解石（简化，若 CaO 有剩余且 CO2 未考虑则忽略）

    # 5. 钾长石
    or_val = m['K2O']
    minerals['or'] = or_val * MINERAL_MW['or']
    m['Al2O3'] -= or_val
    m['SiO2'] -= or_val * 6.0

    # 6. 钠长石
    ab = m['Na2O']
    minerals['ab'] = ab * MINERAL_MW['ab']
    m['Al2O3'] -= ab
    m['SiO2'] -= ab * 6.0

    # 7. 钙长石（消耗剩余 Al2O3 和 CaO）
    an = min(m['Al2O3'], m['CaO'])
    minerals['an'] = an * MINERAL_MW['an']
    m['Al2O3'] -= an
    m['CaO'] -= an
    m['SiO2'] -= an * 2.0

    # 8. 辉石/橄榄石分配
    # 简化：CaO 进入透辉石
    di = min(m['CaO'], m['MgO'] + m['FeO'])
    if di > 0:
        # 透辉石 CaMgSi2O6 / CaFeSi2O6
        mg_ratio = m['MgO'] / (m['MgO'] + m['FeO'] + 1e-12)
        minerals['di'] = di * MINERAL_MW['di']
        m['CaO'] -= di
        m['MgO'] -= di * mg_ratio
        m['FeO'] -= di * (1 - mg_ratio)
        m['SiO2'] -= di * 2.0

    # 9. 橄榄石/辉石（Mg-Fe 硅酸盐）
    # 简化：剩余 MgO/FeO 先成顽火辉石/铁辉石，SiO2 不足时成橄榄石
    total_mfe = m['MgO'] + m['FeO']
    if total_mfe > 0 and m['SiO2'] > 0:
        # 优先形成辉石 (Mg,Fe)SiO3，需要等摩尔 SiO2
        pyroxene = min(total_mfe, m['SiO2'])
        mg_ratio = m['MgO'] / total_mfe
        minerals['en'] = pyroxene * mg_ratio * MINERAL_MW['en']
        minerals['fs'] = pyroxene * (1 - mg_ratio) * MINERAL_MW['fs']
        m['MgO'] -= pyroxene * mg_ratio
        m['FeO'] -= pyroxene * (1 - mg_ratio)
        m['SiO2'] -= pyroxene

    # 10. 橄榄石（SiO2 不足时）
    total_mfe = m['MgO'] + m['FeO']
    if total_mfe > 0 and m['SiO2'] > 0:
        olivine = min(total_mfe / 2.0, m['SiO2'])
        mg_ratio = m['MgO'] / total_mfe
        minerals['fo'] = olivine * mg_ratio * MINERAL_MW['fo']
        minerals['fa'] = olivine * (1 - mg_ratio) * MINERAL_MW['fa']
        m['MgO'] -= olivine * mg_ratio * 2.0
        m['FeO'] -= olivine * (1 - mg_ratio) * 2.0
        m['SiO2'] -= olivine

    # 11. 石英或霞石
    if m['SiO2'] > 0:
        minerals['q'] = m['SiO2'] * MINERAL_MW['q']
    elif m['SiO2'] < 0:
        # 硅不足，将部分钠长石/钾长石转为霞石/白榴石（简化处理）
        deficit = -m['SiO2']
        # 每分子霞石比钠长石少 2SiO2
        ne = min(deficit / 2.0, minerals['ab'] / MINERAL_MW['ab'])
        minerals['ne'] = ne * MINERAL_MW['ne']
        minerals['ab'] -= ne * MINERAL_MW['ab']
        m['SiO2'] += ne * 2.0
        if m['SiO2'] < 0:
            # 白榴石
            lc = min(-m['SiO2'] / 2.0, minerals['or'] / MINERAL_MW['or'])
            minerals['lc'] = lc * MINERAL_MW['lc']
            minerals['or'] -= lc * MINERAL_MW['or']

    # 归一化到 100%
    total = sum(minerals.values())
    if total > 0:
        minerals = {k: v / total * 100.0 for k, v in minerals.items()}
    return minerals


def saturation_index(df: pd.DataFrame,
                     oxide_cols: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    计算饱和指数：石英（Q）、刚玉（C）、霞石（Ne）等过饱和/欠饱和指标。
    """
    norm = cipw_norm(df, oxide_cols=oxide_cols)
    result = pd.DataFrame(index=df.index)
    result['Q'] = norm.get('q', 0.0)
    result['C'] = norm.get('c', 0.0)
    result['Ne'] = norm.get('ne', 0.0)
    result['Lc'] = norm.get('lc', 0.0)
    result['DI'] = norm.get('q', 0.0) + norm.get('or', 0.0) + norm.get('ab', 0.0) + norm.get('ne', 0.0)
    return result
