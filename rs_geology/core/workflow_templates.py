# -*- coding: utf-8 -*-
"""
课题任务工作流模板库
====================
把研究生期间常见课题任务预定义为可一键运行的工作流模板，覆盖：
  1. hydrothermal_alteration      热液蚀变提取与成图（斑岩-矽卡岩蚀变填图）
  2. lineament_extraction         线性构造（断裂）提取
  3. comprehensive_prediction_trinity  综合信息矿产预测（三位一体·知识驱动）
  4. multi_index_batch            多遥感指数批处理

模板为 Workflow.from_dict 可加载的 dict；`build_workflow` 把用户输入
（数据文件夹 / 输出目录 / 数据源）填入后返回可执行 Workflow。
"""

from typing import Dict

from .workflow import Workflow

TEMPLATES: Dict[str, dict] = {
    'hydrothermal_alteration': {
        'name': '热液蚀变提取与成图',
        'description': '对遥感影像计算铁染/羟基指数、Crosta、综合蚀变并导出图件，'
                       '适用于斑岩-矽卡岩系统的蚀变填图与找矿标志提取。',
        'inputs': {'folder': '', 'output_dir': 'outputs/alteration'},
        'steps': [
            {'name': '加载数据', 'op': 'load_folder', 'params': {}},
            {'name': '铁染指数', 'op': 'index', 'params': {'index': 'iron_oxide_1', 'export': 'iron.tif'}},
            {'name': '羟基指数', 'op': 'index', 'params': {'index': 'hydroxyl_clay', 'export': 'hydroxyl.tif'}},
            {'name': 'Crosta', 'op': 'crosta', 'params': {'export': 'crosta.tif'}},
            {'name': '综合蚀变', 'op': 'alteration', 'params': {'export_combined': 'alteration_combined.tif'}},
            {'name': '假彩色', 'op': 'false_color', 'params': {'export': 'false_color.tif'}},
        ],
    },
    'lineament_extraction': {
        'name': '线性构造（断裂）提取',
        'description': '从短波红外波段提取线性构造/断裂并导出矢量与栅格，'
                       '用于成矿结构面分析与控矿构造研究。',
        'inputs': {'folder': '', 'output_dir': 'outputs/lineament'},
        'steps': [
            {'name': '加载数据', 'op': 'load_folder', 'params': {}},
            {'name': '线性构造', 'op': 'lineament',
             'params': {'band': 'B6', 'export_vector': 'lineaments.geojson', 'export': 'lineament.tif'}},
        ],
    },
    'comprehensive_prediction_trinity': {
        'name': '综合信息矿产预测（三位一体·知识驱动）',
        'description': '基于叶天竺"三位一体"勘查区找矿预测框架，将蚀变/地质等'
                       '证据层综合为有利度图。无需训练样本，可作为先验或快速评价。',
        'inputs': {'output_dir': 'outputs/trinity'},
        'steps': [
            {'name': '加载示例数据', 'op': 'load_simulated', 'params': {}},
            {'name': '铁染指数', 'op': 'index', 'params': {'index': 'iron_oxide_1'}},
            {'name': '羟基指数', 'op': 'index', 'params': {'index': 'hydroxyl_clay'}},
            {'name': '综合蚀变', 'op': 'alteration', 'params': {}},
            {'name': '三位一体综合', 'op': 'trinity_composite', 'params': {'export': 'trinity_map.tif'}},
        ],
    },
    'multi_index_batch': {
        'name': '多遥感指数批处理',
        'description': '批量计算多种遥感指数并导出，便于后续制作证据层与综合信息预测。',
        'inputs': {'folder': '', 'output_dir': 'outputs/indices'},
        'steps': [
            {'name': '加载数据', 'op': 'load_folder', 'params': {}},
            {'name': '指数 iron_oxide_1', 'op': 'index', 'params': {'index': 'iron_oxide_1', 'export': 'iron_oxide_1.tif'}},
            {'name': '指数 hydroxyl_clay', 'op': 'index', 'params': {'index': 'hydroxyl_clay', 'export': 'hydroxyl_clay.tif'}},
            {'name': '指数 ndvi', 'op': 'index', 'params': {'index': 'ndvi', 'export': 'ndvi.tif'}},
            {'name': '指数 ndbi', 'op': 'index', 'params': {'index': 'ndbi', 'export': 'ndbi.tif'}},
        ],
    },
}


def list_templates() -> list:
    """返回模板名列表。"""
    return list(TEMPLATES.keys())


def get_template(name: str) -> dict:
    if name not in TEMPLATES:
        raise KeyError(f"未知模板: {name}（可选: {list_templates()}）")
    return TEMPLATES[name]


def build_workflow(template_name: str, base_inputs: Dict = None) -> Workflow:
    """根据模板名与用户输入构造可执行 Workflow。"""
    tpl = get_template(template_name)
    inputs = dict(tpl.get('inputs', {}))
    if base_inputs:
        inputs.update(base_inputs)
    output_dir = inputs.get('output_dir', '.')
    wf = Workflow(name=tpl['name'], inputs=inputs,
                  steps=tpl['steps'], output_dir=output_dir)
    return wf
