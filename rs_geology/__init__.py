# -*- coding: utf-8 -*-
"""
遥感地质学 - 矿床学遥感应用可视化程序 (专业版重构)
====================================================
面向地质资源与地质工程专业 / 遥感科学与技术背景

模块结构:
  rs_geology.core.io           遥感/矢量/CSV 数据读写
  rs_geology.core.preprocessing 辐射定标、大气校正、重投影、分块
  rs_geology.core.rs_algorithms 假彩色、比值、PCA/MNF、SAM、NDVI、线性构造、综合蚀变
  rs_geology.core.geochem      品位、Harker、REE、微量元素、石榴石等
  rs_geology.core.ml           成矿预测机器学习
  rs_geology.gui               PyQt5 界面
  rs_geology.config            全局配置与主题
"""

__version__ = "2.0.0"
__author__ = "遥感地质程序设计"

from .config.config import APP_CONFIG, UI_CONFIG, reload_config
