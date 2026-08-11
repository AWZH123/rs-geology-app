# -*- coding: utf-8 -*-
"""
主窗口
集成遥感、地球化学、成矿预测三大模块。
"""

import logging
from pathlib import Path

import numpy as np

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTabWidget, QPushButton, QComboBox, QLabel, QSpinBox, QDoubleSpinBox,
    QLineEdit, QFileDialog, QMessageBox, QProgressBar, QGroupBox,
    QSplitter, QListWidget, QTextEdit, QAction,
    QDockWidget
)
from PyQt5.QtCore import Qt

from ..config.config import UI_CONFIG, APP_CONFIG, setup_logging
from ..core.io.rs_data import SATELLITE_PRESETS
from ..core.geochem.ree import REE_STANDARDIZATIONS
from .worker import WorkerThread
from .widgets.image_canvas import ImageCanvas
from .widgets.layer_tree import LayerTree, LayerItem
from .widgets.log_dock import LogDockWidget
from .widgets.histogram_widget import HistogramWidget
from .widgets.contrast_dialog import ContrastStretchDialog
from .widgets.index_plugin_dialog import CustomIndexPluginDialog
from .widgets.prospectivity_integration_dialog import ProspectivityIntegrationDialog
from .widgets.ml_params_widget import MLParamsWidget, MLTuningWidget
from .controllers import (RSController, GeochemController, MLController,
                          EvidenceController, TerrainController)

# ---------- 中文字体设置 ----------
def _setup_chinese_font():
    """自动选择系统可用的中文字体, 避免图表标题显示为方框。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    candidates = [
        'PingFang SC', 'Heiti SC', 'STHeiti', 'Microsoft YaHei',
        'SimHei', 'Arial Unicode MS', 'WenQuanYi Micro Hei',
        'Noto Sans CJK SC', 'Source Han Sans SC', 'DejaVu Sans',
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for name in candidates:
        if name in available:
            chosen = name
            break
    if chosen is None:
        for name in sorted(available):
            if any(k in name for k in ('CJK', 'SC', 'Hei', 'YaHei',
                                       'PingFang', 'Noto', 'Source')):
                chosen = name
                break
    if chosen:
        plt.rcParams['font.sans-serif'] = [chosen] + candidates
    plt.rcParams['axes.unicode_minus'] = False
    return chosen


_setup_chinese_font()

logger = logging.getLogger('rs_geology')


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        setup_logging()
        self.setWindowTitle("遥感地质学专业软件 v2.0")
        self.resize(1400, 900)
        self._apply_styles()

        self.rs_data = None
        self.geochem_df = None
        self.geochem_coords = {}
        self.evidence_layers = {}
        self.evidence_grid = None
        self.dem_data = None
        self.dem_cellsize = 30.0
        self.dem_path = None
        self.terrain_layers = {}
        self.ml_result = None
        self._result_cache = {}
        # 阶段1：已知矿点验证 + 知识驱动集成 + 可解释性
        self.deposit_mask = None
        self.deposit_points = None
        self.deposit_grid = None
        self.last_prospectivity = None
        self._worker = None

        self._build_ui()
        self.rs_controller = RSController(self)
        self.geochem_controller = GeochemController(self)
        self.evidence_controller = EvidenceController(self)
        self.terrain_controller = TerrainController(self)
        self.ml_controller = MLController(self)
        self._create_menus()
        self._connect_signals()
        # 启动即热加载用户自定义矿物指数插件（~/.rs_geology/plugins/indices/*.json）
        try:
            from ..core.rs_algorithms.indices import IndexLibrary
            n = IndexLibrary.load_plugins()
            if n:
                logger.info(f"启动热加载自定义指数插件 {n} 个")
        except Exception as e:
            logger.warning(f"启动热加载自定义指数插件失败: {e}")
        self._load_simulated_data()

    # ---- 样式 ----
    def _apply_styles(self):
        cfg = UI_CONFIG
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {cfg['bg_main']}; }}
            QWidget {{ font-family: {cfg['font_family']}; font-size: {cfg['font_size_normal']}pt; color: {cfg['text_normal']}; }}
            QGroupBox {{ font-weight: bold; border: 1px solid {cfg['border_color']}; margin-top: {cfg['group_margin_top']}px; padding-top: {cfg['group_padding']}px; }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px; color: {cfg['text_group']}; }}
            QPushButton {{ background-color: {cfg['bg_button']}; border: 1px solid {cfg['border_color']}; padding: 5px 12px; min-width: {cfg['button_min_width']}px; }}
            QPushButton:hover {{ background-color: {cfg['bg_button_hover']}; }}
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{ min-height: 22px; border: 1px solid {cfg['border_color']}; background: {cfg['bg_widget']}; }}
            QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {cfg['border_focus']}; }}
            QLabel {{ color: {cfg['text_label']}; }}
            QProgressBar {{ border: 1px solid {cfg['border_color']}; text-align: center; }}
            QProgressBar::chunk {{ background-color: {cfg['accent']}; }}
        """)

    # ---- UI 构建 ----
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)

        self.splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(self.splitter)

        # 左侧面板
        self.left_tabs = QTabWidget()
        self.left_tabs.setMinimumWidth(300)
        self.left_tabs.setMaximumWidth(400)
        self._build_rs_tab()
        self._build_geochem_tab()
        self._build_ml_tab()
        self.splitter.addWidget(self.left_tabs)

        # 中间图像
        self.canvas = ImageCanvas(title="显示区")
        self.canvas.pixelHovered.connect(self._on_pixel_hovered)
        self.canvas.roiCreated.connect(self._on_roi_created)
        self.canvas.profileLineCreated.connect(self._on_profile_line_created)
        self.splitter.addWidget(self.canvas)

        # 右侧图层
        self.right_dock = QDockWidget("图层管理", self)
        self.right_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.layer_tree = LayerTree()
        self.right_dock.setWidget(self.layer_tree)
        self.addDockWidget(Qt.RightDockWidgetArea, self.right_dock)

        # 右侧直方图
        self.histogram_dock = QDockWidget("直方图", self)
        self.histogram_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.histogram_widget = HistogramWidget()
        self.histogram_dock.setWidget(self.histogram_widget)
        self.addDockWidget(Qt.RightDockWidgetArea, self.histogram_dock)
        self.tabifyDockWidget(self.right_dock, self.histogram_dock)

        # 底部日志
        self.log_dock = LogDockWidget(self)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)

        # 状态栏
        self.statusBar().showMessage("就绪")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.statusBar().addPermanentWidget(self.progress)

        self.splitter.setSizes([350, 900])

    def _build_rs_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # 数据源
        data_group = QGroupBox("数据源")
        data_layout = QGridLayout(data_group)
        self.btn_load_sim = QPushButton("加载模拟数据")
        self.btn_load_folder = QPushButton("加载文件夹")
        self.combo_satellite = QComboBox()
        self.combo_satellite.addItems(list(SATELLITE_PRESETS.keys()) + ['自动识别'])
        self.combo_satellite.setCurrentText('自动识别')
        data_layout.addWidget(self.btn_load_sim, 0, 0, 1, 2)
        data_layout.addWidget(QLabel("卫星预设:"), 1, 0)
        data_layout.addWidget(self.combo_satellite, 1, 1)
        data_layout.addWidget(self.btn_load_folder, 2, 0, 1, 2)
        layout.addWidget(data_group)

        # RGB 合成
        rgb_group = QGroupBox("彩色合成")
        rgb_layout = QGridLayout(rgb_group)
        self.combo_r = QComboBox()
        self.combo_g = QComboBox()
        self.combo_b = QComboBox()
        rgb_layout.addWidget(QLabel("R:"), 0, 0)
        rgb_layout.addWidget(self.combo_r, 0, 1)
        rgb_layout.addWidget(QLabel("G:"), 1, 0)
        rgb_layout.addWidget(self.combo_g, 1, 1)
        rgb_layout.addWidget(QLabel("B:"), 2, 0)
        rgb_layout.addWidget(self.combo_b, 2, 1)
        self.btn_rgb = QPushButton("显示 RGB")
        rgb_layout.addWidget(self.btn_rgb, 3, 0, 1, 2)
        self.btn_false_color = QPushButton("假彩色 (B6-B5-B4)")
        rgb_layout.addWidget(self.btn_false_color, 4, 0, 1, 2)
        layout.addWidget(rgb_group)

        # 指数
        idx_group = QGroupBox("地质指数")
        idx_layout = QGridLayout(idx_group)
        self.combo_index = QComboBox()
        self.combo_index.setMinimumWidth(200)
        idx_layout.addWidget(QLabel("指数:"), 0, 0)
        idx_layout.addWidget(self.combo_index, 0, 1)
        self.btn_index = QPushButton("计算指数")
        idx_layout.addWidget(self.btn_index, 1, 0, 1, 2)
        self.btn_custom_index = QPushButton("自定义矿物指数插件…")
        self.btn_custom_index.setToolTip(
            "把研究区 ASTER/WorldView/Landsat 矿物指数公式固化进插件目录，"
            "热加载到本下拉框，可删除/预览")
        idx_layout.addWidget(self.btn_custom_index, 2, 0, 1, 2)
        layout.addWidget(idx_group)

        # 高级分析
        adv_group = QGroupBox("高级分析")
        adv_layout = QGridLayout(adv_group)
        self.btn_pca = QPushButton("PCA 变换")
        self.btn_mnf = QPushButton("MNF 变换")
        self.btn_crosta = QPushButton("Crosta 综合蚀变")
        self.btn_sam = QPushButton("SAM 端元提取")
        self.btn_alteration = QPushButton("综合蚀变分级")
        self.btn_lineament = QPushButton("线性构造")
        adv_layout.addWidget(self.btn_pca, 0, 0)
        adv_layout.addWidget(self.btn_mnf, 0, 1)
        adv_layout.addWidget(self.btn_crosta, 1, 0, 1, 2)
        adv_layout.addWidget(self.btn_sam, 2, 0, 1, 2)
        adv_layout.addWidget(self.btn_alteration, 3, 0, 1, 2)
        adv_layout.addWidget(self.btn_lineament, 4, 0, 1, 2)
        layout.addWidget(adv_group)

        # DEM 地形分析
        dem_group = QGroupBox("DEM 地形分析")
        dem_layout = QGridLayout(dem_group)
        self.btn_load_dem = QPushButton("加载 DEM")
        self.btn_dem_from_band = QPushButton("用波段当 DEM")
        self.btn_dem_derivatives = QPushButton("生成衍生要素（坡度/汇水/距水系）")
        self.btn_load_dem.setToolTip("从 GeoTIFF 加载数字高程模型；地理坐标系会自动折算像元米数")
        self.btn_dem_from_band.setToolTip("无独立 DEM 时，把某个波段当作高程用于演示")
        self.btn_dem_derivatives.setToolTip(
            "坡度/坡向/晕渲/曲率/粗糙度/汇水累积/水系/距水系距离/TWI，\n"
            "结果自动并入证据层与成矿预测特征")
        dem_layout.addWidget(self.btn_load_dem, 0, 0)
        dem_layout.addWidget(self.btn_dem_from_band, 0, 1)
        dem_layout.addWidget(self.btn_dem_derivatives, 1, 0, 1, 2)
        layout.addWidget(dem_group)

        # 安全 Band Math
        math_group = QGroupBox("Band Math")
        math_layout = QGridLayout(math_group)
        self.line_expr = QLineEdit()
        self.line_expr.setPlaceholderText("例如: (B5 - B4) / (B5 + B4 + 1e-9)")
        math_layout.addWidget(self.line_expr, 0, 0, 1, 2)
        self.btn_expr = QPushButton("计算表达式")
        math_layout.addWidget(self.btn_expr, 1, 0, 1, 2)
        layout.addWidget(math_group)

        layout.addStretch()
        self.left_tabs.addTab(tab, "遥感")

    def _build_geochem_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        file_group = QGroupBox("数据")
        file_layout = QGridLayout(file_group)
        self.btn_load_csv = QPushButton("加载 CSV/Excel")
        self.btn_geochem_overview = QPushButton("数据概览")
        file_layout.addWidget(self.btn_load_csv, 0, 0, 1, 2)
        file_layout.addWidget(self.btn_geochem_overview, 1, 0, 1, 2)
        layout.addWidget(file_group)

        viz_group = QGroupBox("可视化")
        viz_layout = QGridLayout(viz_group)
        self.btn_harker = QPushButton("Harker 图")
        self.btn_ree = QPushButton("REE 配分图")
        self.btn_spider = QPushButton("微量元素蛛网图")
        self.combo_ree_std = QComboBox()
        self.combo_ree_std.addItems(list(REE_STANDARDIZATIONS.keys()))
        viz_layout.addWidget(self.btn_harker, 0, 0, 1, 2)
        viz_layout.addWidget(QLabel("REE 标准化:"), 1, 0)
        viz_layout.addWidget(self.combo_ree_std, 1, 1)
        viz_layout.addWidget(self.btn_ree, 2, 0, 1, 2)
        viz_layout.addWidget(self.btn_spider, 3, 0, 1, 2)
        layout.addWidget(viz_group)

        stats_group = QGroupBox("统计")
        stats_layout = QGridLayout(stats_group)
        self.combo_grade_col = QComboBox()
        self.btn_grade = QPushButton("品位统计")
        self.btn_anomaly_stats = QPushButton("元素异常统计")
        self.btn_correlation = QPushButton("元素相关矩阵")
        self.btn_enrichment = QPushButton("富集系数")
        stats_layout.addWidget(QLabel("品位列:"), 0, 0)
        stats_layout.addWidget(self.combo_grade_col, 0, 1)
        stats_layout.addWidget(self.btn_grade, 1, 0, 1, 2)
        stats_layout.addWidget(self.btn_anomaly_stats, 2, 0, 1, 2)
        stats_layout.addWidget(self.btn_correlation, 3, 0, 1, 2)
        stats_layout.addWidget(self.btn_enrichment, 4, 0, 1, 2)
        layout.addWidget(stats_group)

        anomaly_group = QGroupBox("异常下限（多重分形 / 稳健 / 衬值）")
        anomaly_layout = QGridLayout(anomaly_group)
        self.btn_ca_anomaly = QPushButton("C-A 多重分形异常")
        self.btn_robust_anomaly = QPushButton("稳健统计异常 (MAD)")
        self.btn_contrast_anomaly = QPushButton("衬值法异常")
        anomaly_layout.addWidget(self.btn_ca_anomaly, 0, 0, 1, 2)
        anomaly_layout.addWidget(self.btn_robust_anomaly, 1, 0, 1, 2)
        anomaly_layout.addWidget(self.btn_contrast_anomaly, 2, 0, 1, 2)
        self.btn_export_ca = QPushButton("导出异常分类 CSV")
        anomaly_layout.addWidget(self.btn_export_ca, 3, 0, 1, 2)
        layout.addWidget(anomaly_group)

        petro_group = QGroupBox("岩石地球化学")
        petro_layout = QGridLayout(petro_group)
        self.btn_cipw = QPushButton("CIPW 标准矿物")
        self.btn_nb_y = QPushButton("Nb-Y 构造判别")
        self.btn_rb_yb_ta = QPushButton("Rb-Yb+Ta 构造判别")
        self.btn_ta_yb = QPushButton("Ta-Yb 构造判别")
        petro_layout.addWidget(self.btn_cipw, 0, 0, 1, 2)
        petro_layout.addWidget(self.btn_nb_y, 1, 0)
        petro_layout.addWidget(self.btn_rb_yb_ta, 1, 1)
        petro_layout.addWidget(self.btn_ta_yb, 2, 0, 1, 2)
        layout.addWidget(petro_group)

        combo_group = QGroupBox("元素组合（R 型）")
        combo_layout = QGridLayout(combo_group)
        self.btn_r_factor = QPushButton("R 型因子分析")
        self.btn_r_cluster = QPushButton("R 型聚类 / 探途元素")
        combo_layout.addWidget(self.btn_r_factor, 0, 0, 1, 2)
        combo_layout.addWidget(self.btn_r_cluster, 1, 0, 1, 2)
        self.btn_pathfinder = QPushButton("探途元素组合（一键）")
        combo_layout.addWidget(self.btn_pathfinder, 2, 0, 1, 2)
        layout.addWidget(combo_group)

        evidence_group = QGroupBox("证据层（矢量 → 栅格）")
        evidence_layout = QGridLayout(evidence_group)
        self.btn_add_evidence = QPushButton("矢量 → 栅格证据层")
        self.btn_add_proximity = QPushButton("距离 / 缓冲环带证据")
        self.btn_add_density = QPushButton("要素密度证据")
        self.btn_add_contact = QPushButton("侵入体接触带证据")
        self.btn_evidence_summary = QPushButton("证据层汇总")
        self.btn_export_evidence = QPushButton("导出 GeoTIFF")
        self.btn_reset_evidence = QPushButton("清空 / 重置网格")
        self.btn_add_evidence.setToolTip("岩性单元 / 矿点 / 断裂 → 存在性或属性代码栅格；\n若已加载影像会自动对齐影像网格")
        self.btn_add_proximity.setToolTip("距断裂、距岩体距离场，可附加 WofE 累进缓冲环带")
        self.btn_add_density.setToolTip("圆窗统计断裂密度 / 矿点密度")
        self.btn_add_contact.setToolTip("从岩性代码层提取侵入体—围岩接触面（矽卡岩型关键要素）")
        self.btn_reset_evidence.setToolTip("清空所有证据层并重置统一网格，便于改用其他分辨率/参考影像")
        evidence_layout.addWidget(self.btn_add_evidence, 0, 0, 1, 2)
        evidence_layout.addWidget(self.btn_add_proximity, 1, 0)
        evidence_layout.addWidget(self.btn_add_density, 1, 1)
        evidence_layout.addWidget(self.btn_add_contact, 2, 0)
        evidence_layout.addWidget(self.btn_evidence_summary, 2, 1)
        evidence_layout.addWidget(self.btn_export_evidence, 3, 0)
        evidence_layout.addWidget(self.btn_reset_evidence, 3, 1)
        layout.addWidget(evidence_group)

        layout.addStretch()
        self.left_tabs.addTab(tab, "地球化学")

    def _build_ml_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # 数据选择
        data_group = QGroupBox("数据选择")
        data_layout = QGridLayout(data_group)
        self.combo_ml_features = QListWidget()
        self.combo_ml_features.setSelectionMode(QListWidget.MultiSelection)
        self.combo_ml_label = QComboBox()
        self.combo_ml_coords = QComboBox()
        self.combo_ml_coords.setToolTip("可选：空间交叉验证所需的 X/Y 坐标列")
        self.combo_ml_coords.setEditable(True)
        data_layout.addWidget(QLabel("特征:"), 0, 0)
        data_layout.addWidget(self.combo_ml_features, 0, 1)
        data_layout.addWidget(QLabel("标签:"), 1, 0)
        data_layout.addWidget(self.combo_ml_label, 1, 1)
        data_layout.addWidget(QLabel("坐标列:"), 2, 0)
        data_layout.addWidget(self.combo_ml_coords, 2, 1)
        layout.addWidget(data_group)

        # 模型与参数
        self.ml_params_widget = MLParamsWidget()
        self.ml_params_widget.setMaximumHeight(320)
        layout.addWidget(self.ml_params_widget)

        # 超参数搜索
        self.ml_tuning_widget = MLTuningWidget()
        self.ml_tuning_widget.setMaximumHeight(260)
        layout.addWidget(self.ml_tuning_widget)

        # 操作按钮
        btn_layout = QHBoxLayout()
        self.btn_train_ml = QPushButton("训练模型")
        self.btn_tune_ml = QPushButton("超参数搜索")
        self.btn_eval_ml = QPushButton("评估图表")
        self.btn_predict_map = QPushButton("生成预测图")
        btn_layout.addWidget(self.btn_train_ml)
        btn_layout.addWidget(self.btn_tune_ml)
        btn_layout.addWidget(self.btn_eval_ml)
        btn_layout.addWidget(self.btn_predict_map)
        layout.addLayout(btn_layout)

        # 栅格特征
        raster_group = QGroupBox("栅格特征")
        raster_layout = QGridLayout(raster_group)
        self.combo_raster_features = QListWidget()
        self.combo_raster_features.setSelectionMode(QListWidget.MultiSelection)
        self.combo_raster_features.setToolTip("选择用于预测图的栅格图层，顺序需与训练特征一致")
        self.btn_refresh_raster_features = QPushButton("刷新栅格特征")
        raster_layout.addWidget(QLabel("图层:"), 0, 0)
        raster_layout.addWidget(self.combo_raster_features, 0, 1)
        raster_layout.addWidget(self.btn_refresh_raster_features, 1, 0, 1, 2)
        layout.addWidget(raster_group)

        # 知识驱动集成 + 验证 + 解释
        adv_ml_box = QGroupBox("知识驱动集成 / 验证 / 解释（阶段 1）")
        adv_ml_layout = QGridLayout(adv_ml_box)
        self.btn_load_deposits = QPushButton("加载已知矿点")
        self.btn_load_deposits.setToolTip(
            "加载已知矿床/矿点（GeoJSON 点或 CSV x,y），栅格化为验证掩膜，对齐证据网格")
        self.btn_integrate = QPushButton("知识驱动集成预测 (WofE/AHP/模糊)")
        self.btn_validate_deposits = QPushButton("已知矿点验证 (ROC/成功率)")
        self.btn_shap = QPushButton("SHAP 解释")
        self.btn_pdp = QPushButton("PDP 解释")
        adv_ml_layout.addWidget(self.btn_load_deposits, 0, 0)
        adv_ml_layout.addWidget(self.btn_integrate, 0, 1)
        adv_ml_layout.addWidget(self.btn_validate_deposits, 1, 0)
        adv_ml_layout.addWidget(self.btn_shap, 1, 1)
        adv_ml_layout.addWidget(self.btn_pdp, 2, 0, 1, 2)
        self.btn_spatial_cv = QPushButton("空间交叉验证 (KMeans, ROC-AUC)")
        self.btn_spatial_cv.setToolTip(
            "按坐标 K-Means 聚类做留一簇交叉验证，对比空间 CV 与随机 CV 的 AUC，"
            "量化空间自相关导致的性能高估（泄漏）")
        adv_ml_layout.addWidget(self.btn_spatial_cv, 3, 0, 1, 2)
        self.btn_spatial_cv.clicked.connect(self._run_spatial_cv)
        layout.addWidget(adv_ml_box)

        # 规范成图与报告（阶段1收尾）
        carto_box = QGroupBox("规范成图与报告（阶段1收尾）")
        carto_layout = QGridLayout(carto_box)
        self.btn_cartography = QPushButton("规范成图（有利度/蚀变/证据）")
        carto_layout.addWidget(self.btn_cartography, 0, 0)
        self.btn_cartography.clicked.connect(self._open_cartography)
        self.btn_report = QPushButton("综合预测报告")
        carto_layout.addWidget(self.btn_report, 0, 1)
        self.btn_report.clicked.connect(self._generate_report)
        layout.addWidget(carto_box)

        # 不确定性量化（阶段2）
        unc_box = QGroupBox("不确定性量化（阶段2）")
        unc_layout = QGridLayout(unc_box)
        self.btn_uncertainty = QPushButton("不确定性量化（集成/分位数/贝叶斯）")
        unc_layout.addWidget(self.btn_uncertainty, 0, 0)
        self.btn_uncertainty.clicked.connect(self._open_uncertainty)
        layout.addWidget(unc_box)

        # 集成 / 校准 / 敏感性 / 深部（阶段2）
        deep_box = QGroupBox("集成 / 校准 / 敏感性 / 深部（阶段2）")
        deep_layout = QGridLayout(deep_box)
        self.btn_ensemble = QPushButton("多模型集成预测")
        self.btn_calibration = QPushButton("概率校准（后验）")
        self.btn_sensitivity = QPushButton("敏感性分析")
        self.btn_volume = QPushButton("三维深部预测（体素）")
        deep_layout.addWidget(self.btn_ensemble, 0, 0)
        deep_layout.addWidget(self.btn_calibration, 0, 1)
        deep_layout.addWidget(self.btn_sensitivity, 1, 0, 1, 2)
        deep_layout.addWidget(self.btn_volume, 2, 0, 1, 2)
        self.btn_potential = QPushButton("重磁位场变换（深部证据）")
        deep_layout.addWidget(self.btn_potential, 3, 0, 1, 2)
        self.btn_ensemble.clicked.connect(self._run_ensemble)
        self.btn_calibration.clicked.connect(self._run_calibration)
        self.btn_sensitivity.clicked.connect(self._run_sensitivity)
        self.btn_volume.clicked.connect(self._open_volume)
        self.btn_potential.clicked.connect(self._open_potential)
        layout.addWidget(deep_box)

        # 综合信息与靶区（三位一体 / 靶区 / 验证，课题-论文门槛）
        comp_box = QGroupBox("综合信息与靶区（三位一体/靶区/验证）")
        comp_layout = QGridLayout(comp_box)
        self.btn_trinity = QPushButton("三位一体证据组织")
        self.btn_target = QPushButton("靶区圈定与排序")
        self.btn_neg_sample = QPushButton("负样本科学采样")
        self.btn_indep_val = QPushButton("独立时空验证")
        comp_layout.addWidget(self.btn_trinity, 0, 0)
        comp_layout.addWidget(self.btn_target, 0, 1)
        comp_layout.addWidget(self.btn_neg_sample, 1, 0)
        comp_layout.addWidget(self.btn_indep_val, 1, 1)
        self.btn_trinity.clicked.connect(self._open_trinity)
        self.btn_target.clicked.connect(self._open_targeting)
        self.btn_neg_sample.clicked.connect(self._run_negative_sampling)
        self.btn_indep_val.clicked.connect(self._run_independent_validation)
        layout.addWidget(comp_box)

        # GIS 叠置分析（锦上添花）
        gis_box = QGroupBox("GIS 叠置分析（锦上添花）")
        gis_layout = QHBoxLayout(gis_box)
        self.btn_gis = QPushButton("GIS 叠置 / 专属性分析")
        gis_layout.addWidget(self.btn_gis)
        self.btn_gis.clicked.connect(self._open_gis)
        layout.addWidget(gis_box)

        # 工作流复现（锦上添花）
        proj_box = QGroupBox("工作流复现（锦上添花）")
        proj_layout = QHBoxLayout(proj_box)
        self.btn_project = QPushButton("项目配置 保存/加载")
        proj_layout.addWidget(self.btn_project)
        self.btn_project.clicked.connect(self._open_project)
        layout.addWidget(proj_box)

        # 课题任务向导 / 演示（一键流程）
        wizard_box = QGroupBox("课题任务向导 / 演示（一键流程）")
        wizard_layout = QHBoxLayout(wizard_box)
        self.btn_wizard = QPushButton("打开任务向导")
        wizard_layout.addWidget(self.btn_wizard)
        self.btn_wizard.clicked.connect(self._open_wizard)
        self.btn_demo = QPushButton("一键演示（合成数据）")
        wizard_layout.addWidget(self.btn_demo)
        self.btn_demo.clicked.connect(self._open_demo)
        layout.addWidget(wizard_box)

        # 结果文本
        self.ml_text = QTextEdit()
        self.ml_text.setReadOnly(True)
        self.ml_text.setMaximumHeight(180)
        layout.addWidget(self.ml_text)

        layout.addStretch()
        self.left_tabs.addTab(tab, "成矿预测")

    def _create_menus(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")
        self.act_export_geotiff = QAction("导出当前图层为 GeoTIFF", self)
        self.act_export_png = QAction("导出当前图层为 PNG", self)
        self.act_export_lineaments = QAction("导出线性构造为 Shapefile", self)
        self.act_export_report = QAction("生成综合蚀变报告", self)
        self.act_export_package = QAction("导出预测产物包（tif/shp/xlsx）", self)
        self.act_settings = QAction("设置", self)
        self.act_exit = QAction("退出", self)
        file_menu.addAction(self.act_export_geotiff)
        file_menu.addAction(self.act_export_png)
        file_menu.addAction(self.act_export_lineaments)
        file_menu.addAction(self.act_export_report)
        file_menu.addAction(self.act_export_package)
        self.act_generate_sample = QAction("生成示例数据包", self)
        file_menu.addAction(self.act_generate_sample)
        file_menu.addSeparator()
        self.act_save_project = QAction("保存项目", self)
        self.act_load_project = QAction("加载项目", self)
        file_menu.addAction(self.act_save_project)
        file_menu.addAction(self.act_load_project)
        file_menu.addSeparator()
        self.act_toggle_histogram = QAction("显示/隐藏直方图", self)
        self.act_toggle_histogram.setCheckable(True)
        self.act_toggle_histogram.setChecked(True)
        self.act_stretch = QAction("对比度拉伸", self)
        file_menu.addAction(self.act_toggle_histogram)
        file_menu.addAction(self.act_stretch)
        file_menu.addSeparator()
        file_menu.addAction(self.act_settings)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        preprocess_menu = menubar.addMenu("预处理")
        self.act_subset_window = QAction("按窗口裁剪", self)
        self.act_subset_shapefile = QAction("按 Shapefile 裁剪", self)
        self.act_toa = QAction("Landsat TOA 反射率", self)
        self.act_dos = QAction("DOS 大气校正", self)
        self.act_filter_gaussian = QAction("高斯滤波", self)
        self.act_filter_median = QAction("中值滤波", self)
        self.act_filter_mean = QAction("均值滤波", self)
        self.act_filter_sobel = QAction("Sobel 边缘检测", self)
        preprocess_menu.addAction(self.act_subset_window)
        preprocess_menu.addAction(self.act_subset_shapefile)
        preprocess_menu.addSeparator()
        self.act_cloud_mask = QAction("应用云掩膜", self)
        preprocess_menu.addAction(self.act_cloud_mask)
        self.act_unify_resolution = QAction("统一波段分辨率", self)
        preprocess_menu.addAction(self.act_unify_resolution)
        self.act_coregister = QAction("自动配准 (ORB)", self)
        preprocess_menu.addAction(self.act_coregister)
        preprocess_menu.addSeparator()
        preprocess_menu.addAction(self.act_toa)
        preprocess_menu.addAction(self.act_dos)
        preprocess_menu.addSeparator()
        preprocess_menu.addAction(self.act_filter_gaussian)
        preprocess_menu.addAction(self.act_filter_median)
        preprocess_menu.addAction(self.act_filter_mean)
        preprocess_menu.addAction(self.act_filter_sobel)

        tools_menu = menubar.addMenu("工具")
        self.act_roi_rect = QAction("绘制矩形 ROI", self)
        self.act_roi_poly = QAction("绘制多边形 ROI", self)
        self.act_roi_clear = QAction("清除 ROI", self)
        self.act_roi_stats = QAction("ROI 统计", self)
        self.act_roi_clip = QAction("按 ROI 裁剪", self)
        self.act_profile_line = QAction("剖面线工具", self)
        self.act_layer_style = QAction("图层样式", self)
        self.act_swipe_compare = QAction("卷帘对比", self)
        self.act_stop_swipe = QAction("停止卷帘对比", self)
        tools_menu.addAction(self.act_roi_rect)
        tools_menu.addAction(self.act_roi_poly)
        tools_menu.addAction(self.act_roi_clear)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_roi_stats)
        tools_menu.addAction(self.act_roi_clip)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_profile_line)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_layer_style)
        tools_menu.addAction(self.act_swipe_compare)
        tools_menu.addAction(self.act_stop_swipe)

        help_menu = menubar.addMenu("帮助")
        self.act_usage = QAction("使用说明", self)
        self.act_quickref = QAction("课题任务速查", self)
        self.act_about = QAction("关于", self)
        help_menu.addAction(self.act_usage)
        help_menu.addAction(self.act_quickref)
        help_menu.addAction(self.act_about)

    def _connect_signals(self):
        self.btn_load_sim.clicked.connect(self._load_simulated_data)
        self.btn_load_folder.clicked.connect(self._load_folder)
        self.btn_rgb.clicked.connect(self._show_rgb)
        self.btn_false_color.clicked.connect(self._show_false_color)
        self.btn_index.clicked.connect(self._compute_index)
        self.btn_custom_index.clicked.connect(self._open_index_plugin)
        self.btn_pca.clicked.connect(self._run_pca)
        self.btn_mnf.clicked.connect(self._run_mnf)
        self.btn_crosta.clicked.connect(self._run_crosta)
        self.btn_sam.clicked.connect(self._run_sam)
        self.btn_alteration.clicked.connect(self._run_alteration)
        self.btn_lineament.clicked.connect(self._run_lineament)
        self.btn_expr.clicked.connect(self._run_expr)
        self.btn_load_dem.clicked.connect(self._load_dem)
        self.btn_dem_from_band.clicked.connect(self._dem_from_band)
        self.btn_dem_derivatives.clicked.connect(self._dem_derivatives)

        self.btn_load_csv.clicked.connect(self._load_geochem_csv)
        self.btn_geochem_overview.clicked.connect(self._geochem_overview)
        self.btn_harker.clicked.connect(self._plot_harker)
        self.btn_ree.clicked.connect(self._plot_ree)
        self.btn_spider.clicked.connect(self._plot_spider)
        self.btn_grade.clicked.connect(self._grade_stats)
        self.btn_anomaly_stats.clicked.connect(self._run_anomaly_stats)
        self.btn_correlation.clicked.connect(self._run_correlation_matrix)
        self.btn_enrichment.clicked.connect(self._run_enrichment_factor)
        self.btn_cipw.clicked.connect(self._run_cipw)
        self.btn_ca_anomaly.clicked.connect(self._run_ca_anomaly)
        self.btn_robust_anomaly.clicked.connect(self._run_robust_anomaly)
        self.btn_contrast_anomaly.clicked.connect(self._run_contrast_anomaly)
        self.btn_export_ca.clicked.connect(self._export_ca_classification)
        self.btn_r_factor.clicked.connect(self._run_r_factor)
        self.btn_r_cluster.clicked.connect(self._run_r_cluster)
        self.btn_pathfinder.clicked.connect(self._run_pathfinder)
        self.btn_add_evidence.clicked.connect(self._add_evidence_layer)
        self.btn_add_proximity.clicked.connect(self._add_proximity_layer)
        self.btn_add_density.clicked.connect(self._add_density_layer)
        self.btn_add_contact.clicked.connect(self._add_contact_zone)
        self.btn_evidence_summary.clicked.connect(self._show_evidence_summary)
        self.btn_export_evidence.clicked.connect(self._export_evidence)
        self.btn_reset_evidence.clicked.connect(self._reset_evidence)
        self.btn_nb_y.clicked.connect(self._run_nb_y)
        self.btn_rb_yb_ta.clicked.connect(self._run_rb_yb_ta)
        self.btn_ta_yb.clicked.connect(self._run_ta_yb)

        self.btn_train_ml.clicked.connect(self._train_ml)
        self.btn_tune_ml.clicked.connect(self._tune_ml)
        self.btn_eval_ml.clicked.connect(self._eval_ml)
        self.btn_predict_map.clicked.connect(self._predict_map)
        self.btn_load_deposits.clicked.connect(self._load_deposits)
        self.btn_integrate.clicked.connect(self._open_integration)
        self.btn_validate_deposits.clicked.connect(self._validate_deposits)
        self.btn_shap.clicked.connect(self._explain_shap)
        self.btn_pdp.clicked.connect(self._explain_pdp)
        self.btn_refresh_raster_features.clicked.connect(self._refresh_raster_features)

        self.layer_tree.layerSelected.connect(self._on_layer_selected)
        self.layer_tree.layerRemoved.connect(self._on_layer_removed)
        self.layer_tree.visibilityChanged.connect(self._on_layer_visibility_changed)
        self.act_exit.triggered.connect(self.close)
        self.act_about.triggered.connect(self._show_about)
        self.act_usage.triggered.connect(self._open_usage_doc)
        self.act_quickref.triggered.connect(self._open_quickref_doc)
        self.act_save_project.triggered.connect(self._save_project)
        self.act_load_project.triggered.connect(self._load_project)
        self.act_export_geotiff.triggered.connect(self._export_current_layer_geotiff)
        self.act_export_png.triggered.connect(self._export_current_layer_png)
        self.act_export_lineaments.triggered.connect(self._export_lineaments)
        self.act_export_report.triggered.connect(self._export_alteration_report)
        self.act_export_package.triggered.connect(self._export_prediction_package)
        self.act_generate_sample.triggered.connect(self._generate_sample_data)
        self.act_toggle_histogram.triggered.connect(self._toggle_histogram)
        self.act_stretch.triggered.connect(self._stretch_contrast)
        self.act_settings.triggered.connect(self._show_settings)

        self.act_subset_window.triggered.connect(self._subset_by_window)
        self.act_subset_shapefile.triggered.connect(self._subset_by_shapefile)
        self.act_cloud_mask.triggered.connect(self._apply_cloud_mask)
        self.act_unify_resolution.triggered.connect(self._apply_unify_resolution)
        self.act_coregister.triggered.connect(self._apply_coregister)
        self.act_toa.triggered.connect(self._apply_toa)
        self.act_dos.triggered.connect(self._apply_dos)

        self.act_roi_rect.triggered.connect(lambda: self.canvas.set_mode('roi_rect'))
        self.act_roi_poly.triggered.connect(lambda: self.canvas.set_mode('roi_poly'))
        self.act_roi_clear.triggered.connect(self._clear_rois)
        self.act_roi_stats.triggered.connect(self._roi_stats)
        self.act_roi_clip.triggered.connect(self._roi_clip)
        self.act_profile_line.triggered.connect(self._start_profile_tool)
        self.act_layer_style.triggered.connect(self._open_layer_style)
        self.act_swipe_compare.triggered.connect(self._open_swipe_compare)
        self.act_stop_swipe.triggered.connect(self._stop_swipe_compare)
        self.act_filter_gaussian.triggered.connect(lambda: self._apply_filter('gaussian_filter', sigma=1.0))
        self.act_filter_median.triggered.connect(lambda: self._apply_filter('median_filter', size=3))
        self.act_filter_mean.triggered.connect(lambda: self._apply_filter('mean_filter', size=3))
        self.act_filter_sobel.triggered.connect(lambda: self._apply_filter('sobel_filter'))

    # ---- 遥感模块入口 ----
    def _load_simulated_data(self):
        self.rs_controller.load_simulated_data()

    def _load_folder(self):
        self.rs_controller.load_folder()

    def _show_rgb(self):
        self.rs_controller.show_rgb()

    def _show_false_color(self):
        self.rs_controller.show_false_color()

    def _compute_index(self):
        self.rs_controller.compute_index()

    def _open_index_plugin(self):
        """打开自定义矿物指数插件对话框（固化/热加载/删除/预览）。"""
        dlg = CustomIndexPluginDialog(
            parent=self, main_window=self,
            on_saved=self.rs_controller.refresh_index_list)
        dlg.exec_()

    def _run_pca(self):
        self.rs_controller.run_pca()

    def _run_mnf(self):
        self.rs_controller.run_mnf()

    def _run_crosta(self):
        self.rs_controller.run_crosta()

    def _run_sam(self):
        self.rs_controller.run_sam()

    def _run_alteration(self):
        self.rs_controller.run_alteration()

    def _run_lineament(self):
        self.rs_controller.run_lineament()

    def _run_expr(self):
        self.rs_controller.run_expr()

    # ---- DEM 地形分析入口 ----
    def _load_dem(self):
        self.terrain_controller.load_dem()

    def _dem_from_band(self):
        self.terrain_controller.load_dem_from_bands()

    def _dem_derivatives(self):
        self.terrain_controller.compute_derivatives()

    # ---- 地球化学模块入口 ----
    def _load_geochem_csv(self):
        self.geochem_controller.load_csv()

    def _geochem_overview(self):
        self.geochem_controller.geochem_overview()

    def _export_ca_classification(self):
        self.geochem_controller.export_ca_classification()

    def _run_pathfinder(self):
        self.geochem_controller.run_pathfinder()

    def _plot_harker(self):
        self.geochem_controller.plot_harker()

    def _plot_ree(self):
        self.geochem_controller.plot_ree()

    def _plot_spider(self):
        self.geochem_controller.plot_spider()

    def _grade_stats(self):
        self.geochem_controller.grade_stats()

    def _run_anomaly_stats(self):
        self.geochem_controller.run_anomaly_stats()

    def _run_correlation_matrix(self):
        self.geochem_controller.run_correlation_matrix()

    def _run_enrichment_factor(self):
        self.geochem_controller.run_enrichment_factor()

    def _run_cipw(self):
        self.geochem_controller.run_cipw()

    def _run_ca_anomaly(self):
        self.geochem_controller.run_ca_anomaly()

    def _run_robust_anomaly(self):
        self.geochem_controller.run_robust_anomaly()

    def _run_contrast_anomaly(self):
        self.geochem_controller.run_contrast_anomaly()

    def _run_r_factor(self):
        self.geochem_controller.run_r_factor()

    def _run_r_cluster(self):
        self.geochem_controller.run_r_cluster()

    def _run_nb_y(self):
        self.geochem_controller.run_nb_y()

    def _run_rb_yb_ta(self):
        self.geochem_controller.run_rb_yb_ta()

    def _run_ta_yb(self):
        self.geochem_controller.run_ta_yb()

    # ---- 证据层模块入口 ----
    def _add_evidence_layer(self):
        self.evidence_controller.add_vector_layer()

    def _add_proximity_layer(self):
        self.evidence_controller.add_proximity_layer()

    def _add_density_layer(self):
        self.evidence_controller.add_density_layer()

    def _add_contact_zone(self):
        self.evidence_controller.add_contact_zone()

    def _show_evidence_summary(self):
        self.evidence_controller.show_evidence_summary()

    def _export_evidence(self):
        self.evidence_controller.export_evidence()

    def _reset_evidence(self):
        self.evidence_controller.reset_evidence()

    # ---- 成矿预测模块入口 ----
    def _train_ml(self):
        self.ml_controller.train_ml()

    def _tune_ml(self):
        self.ml_controller.tune_ml()

    def _eval_ml(self):
        self.ml_controller.eval_ml()

    def _predict_map(self):
        self.ml_controller.predict_map()

    def _load_deposits(self):
        self.ml_controller.load_deposits()

    def _open_integration(self):
        self.ml_controller.open_integration()

    def _validate_deposits(self):
        self.ml_controller.validate_known_deposits()

    def _explain_shap(self):
        self.ml_controller.explain_shap()

    def _explain_pdp(self):
        self.ml_controller.explain_pdp()

    def _open_cartography(self):
        from .widgets.cartography_dialog import CartographyDialog
        dlg = CartographyDialog(self, parent=self)
        dlg.exec_()

    def _generate_report(self):
        self.ml_controller.generate_report()

    def _open_uncertainty(self):
        from .widgets.uncertainty_dialog import UncertaintyDialog
        dlg = UncertaintyDialog(self, parent=self)
        dlg.exec_()

    def _run_ensemble(self):
        self.ml_controller.run_ensemble()

    def _run_calibration(self):
        self.ml_controller.run_calibration()

    def _run_sensitivity(self):
        self.ml_controller.run_sensitivity()

    def _open_volume(self):
        from .widgets.volume_dialog import VolumeDialog
        dlg = VolumeDialog(self, parent=self)
        dlg.exec_()

    def _open_potential(self):
        from .widgets.potential_dialog import PotentialFieldDialog
        dlg = PotentialFieldDialog(self, parent=self)
        dlg.exec_()

    def _run_spatial_cv(self):
        self.ml_controller.run_spatial_cv()

    def _open_trinity(self):
        from .widgets.trinity_dialog import TrinityDialog
        dlg = TrinityDialog(self, parent=self)
        dlg.exec_()

    def _open_targeting(self):
        from .widgets.targeting_dialog import TargetingDialog
        dlg = TargetingDialog(self, parent=self)
        dlg.exec_()

    def _run_negative_sampling(self):
        self.ml_controller.run_negative_sampling()

    def _run_independent_validation(self):
        self.ml_controller.run_independent_validation()

    def _open_gis(self):
        from .widgets.gis_dialog import GisOverlayDialog
        dlg = GisOverlayDialog(self, parent=self)
        dlg.exec_()

    def _open_wizard(self):
        from .widgets.wizard_dialog import WizardDialog
        dlg = WizardDialog(self, parent=self)
        dlg.exec_()

    def _open_demo(self):
        from PyQt5.QtWidgets import QFileDialog, QMessageBox
        out = QFileDialog.getExistingDirectory(self, '选择演示输出目录') or 'outputs/demo'
        from rs_geology.core.demo import run_demo
        try:
            result = run_demo(out, size=128)
            QMessageBox.information(self, '演示完成',
                                    f"一键演示已完成。\n产物目录：{out}\n报告：{result['report']}")
        except Exception as e:
            QMessageBox.critical(self, '演示失败', str(e))

    def _open_project(self):
        from .widgets.project_dialog import ProjectDialog
        dlg = ProjectDialog(self, parent=self)
        dlg.exec_()

    def _refresh_raster_features(self):
        self.ml_controller.refresh_raster_features()

    # ---- 显示与图层管理 ----
    def _add_layer(self, name: str, data_type: str, data):
        item = LayerItem(name, data_type, data)
        self.layer_tree.add_layer(item)

    def _on_layer_selected(self, name: str):
        item = self.layer_tree.get_layer(name)
        if item is None:
            return
        self.histogram_widget.update_from_layer(item)
        if item.data is None:
            return
        if item.data_type == 'rgb':
            self.canvas.display_rgb(item.data, title=name)
        elif item.data_type == 'gray':
            self.canvas.display_grayscale(item.data, title=name)
        elif item.data_type == 'index':
            self.canvas.display_index(item.data, title=name)
        elif item.data_type == 'classification':
            self.canvas.display_classification(item.data, title=name)
        elif item.data_type == 'vector':
            # 矢量图层：在当前底层图像上叠加线段
            self.canvas.display_vector(item.data)
            self.statusBar().showMessage(f"已叠加矢量图层: {name}")

    def _on_layer_removed(self, name: str):
        self._result_cache.pop(name, None)
        current_name = self.layer_tree.selected_layer_name()
        if current_name == name:
            self._show_next_visible_layer()

    def _on_layer_visibility_changed(self, name: str, visible: bool):
        item = self.layer_tree.get_layer(name)
        if item is None:
            return
        item.visible = visible
        current_name = self.layer_tree.selected_layer_name()
        if not visible and current_name == name:
            self._show_next_visible_layer()
        elif visible and (current_name is None or not self.layer_tree.get_layer(current_name).visible):
            self._select_and_display_layer(name)

    def _select_and_display_layer(self, name: str):
        entry = self.layer_tree._layers.get(name)
        if entry is None:
            return
        tree_item, _ = entry
        self.layer_tree.setCurrentItem(tree_item)
        self._on_layer_selected(name)

    def _show_next_visible_layer(self):
        for n, (tree_item, layer_item) in self.layer_tree._layers.items():
            if layer_item.visible:
                self.layer_tree.setCurrentItem(tree_item)
                self._on_layer_selected(n)
                return
        self.canvas.clear()

    def _on_pixel_hovered(self, x, y, val):
        geo = self.canvas.get_geo_coords(x, y)
        msg = f"列={x}, 行={y}, 值={val:.4f}"
        if geo:
            msg += f" | {geo}"
        self.statusBar().showMessage(msg)

    def _on_roi_created(self, roi):
        self.statusBar().showMessage(f"已创建 {roi.name}，按 Esc 可取消当前绘制")
        logger.info(f"创建 ROI: {roi.name}, 类型={roi.roi_type}, bounds={roi.bounds()}")

    def _on_profile_line_created(self, line):
        self.rs_controller.show_profile(line)

    def _clear_rois(self):
        self.canvas.clear_rois()
        self.statusBar().showMessage("已清除 ROI")

    def _roi_stats(self):
        rois = self.canvas.get_rois()
        if not rois:
            QMessageBox.information(self, "提示", "请先绘制 ROI")
            return
        name = self.layer_tree.selected_layer_name()
        item = self.layer_tree.get_layer(name) if name else None
        if item is None or item.data is None:
            QMessageBox.information(self, "提示", "请先在图层树中选择一个图层")
            return
        arr = np.asarray(item.data)
        roi = rois[-1]
        mask = roi.create_mask(arr.shape)
        values = arr[mask]
        if values.size == 0:
            QMessageBox.information(self, "提示", "ROI 内无有效像元")
            return
        valid = values[np.isfinite(values)]
        text = f"{roi.name} 统计 ({name}):\n"
        text += f"  像元数: {values.size}\n"
        text += f"  有效值: {valid.size}\n"
        if valid.size > 0:
            text += f"  min: {valid.min():.4f}\n"
            text += f"  max: {valid.max():.4f}\n"
            text += f"  mean: {valid.mean():.4f}\n"
            text += f"  std: {valid.std():.4f}\n"
        QMessageBox.information(self, "ROI 统计", text)

    def _roi_clip(self):
        rois = self.canvas.get_rois()
        if not rois:
            QMessageBox.information(self, "提示", "请先绘制 ROI")
            return
        roi = rois[-1]
        try:
            self.rs_controller.subset_by_roi(roi)
        except Exception as e:
            logger.exception("ROI 裁剪失败")
            QMessageBox.critical(self, "裁剪失败", str(e))

    def _start_profile_tool(self):
        self.canvas.set_mode('profile')
        self.statusBar().showMessage("请在图像上点击两点绘制剖面线")

    def _open_layer_style(self):
        from PyQt5.QtWidgets import (
            QDialog, QVBoxLayout, QHBoxLayout, QLabel, QSlider,
            QComboBox, QPushButton, QDoubleSpinBox
        )

        dialog = QDialog(self)
        dialog.setWindowTitle("图层样式")
        dialog.resize(320, 260)
        layout = QVBoxLayout(dialog)

        arr = self.canvas.current_image_array()
        if arr is None:
            QMessageBox.information(self, "提示", "当前画布没有可设置样式的图层")
            dialog.close()
            return
        if arr.ndim != 2:
            QMessageBox.information(self, "提示", "图层样式仅支持单波段（灰度/指数）图层")
            dialog.close()
            return

        vmin, vmax, cmap = self.canvas.current_stretch()
        if vmin is None or vmax is None:
            vmin, vmax = 0.0, 1.0

        # 透明度
        alpha_layout = QHBoxLayout()
        alpha_layout.addWidget(QLabel("透明度:"))
        alpha_slider = QSlider()
        alpha_slider.setOrientation(1)  # Qt.Horizontal
        alpha_slider.setMinimum(0)
        alpha_slider.setMaximum(100)
        alpha_slider.setValue(100)
        alpha_layout.addWidget(alpha_slider)
        layout.addLayout(alpha_layout)

        # 色带
        cmap_layout = QHBoxLayout()
        cmap_layout.addWidget(QLabel("色带:"))
        cmap_combo = QComboBox()
        cmap_list = ['viridis', 'jet', 'terrain', 'RdYlGn', 'gray', 'hot', 'coolwarm', 'seismic', 'plasma', 'inferno']
        cmap_combo.addItems(cmap_list)
        if cmap in cmap_list:
            cmap_combo.setCurrentText(cmap)
        cmap_layout.addWidget(cmap_combo)
        layout.addLayout(cmap_layout)

        # 值域范围
        range_layout = QHBoxLayout()
        range_layout.addWidget(QLabel("最小值:"))
        spin_min = QDoubleSpinBox()
        spin_min.setRange(-1e12, 1e12)
        spin_min.setDecimals(4)
        spin_min.setValue(vmin)
        range_layout.addWidget(spin_min)
        range_layout.addWidget(QLabel("最大值:"))
        spin_max = QDoubleSpinBox()
        spin_max.setRange(-1e12, 1e12)
        spin_max.setDecimals(4)
        spin_max.setValue(vmax)
        range_layout.addWidget(spin_max)
        layout.addLayout(range_layout)

        def apply():
            alpha = alpha_slider.value() / 100.0
            cmap = cmap_combo.currentText()
            self.canvas.set_image_alpha(alpha)
            self.canvas.set_image_cmap(cmap)
            self.canvas.set_image_clim(spin_min.value(), spin_max.value())

        btn = QPushButton("应用")
        btn.clicked.connect(apply)
        layout.addWidget(btn)
        dialog.exec_()

    def _open_swipe_compare(self):
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton

        top_arr = self.canvas.current_image_array()
        if top_arr is None or top_arr.ndim != 2:
            QMessageBox.information(self, "提示", "请先在图层树中选择一个单波段（灰度/指数）图层作为顶层")
            return

        candidates = []
        for name, (_, item) in self.layer_tree._layers.items():
            if item.data is None:
                continue
            arr = np.asarray(item.data)
            if arr.ndim == 2 and arr.shape == top_arr.shape:
                candidates.append(name)

        if len(candidates) < 2:
            QMessageBox.information(self, "提示", "需要至少两个相同尺寸的单波段图层才能进行卷帘对比")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("卷帘对比")
        dialog.resize(320, 200)
        layout = QVBoxLayout(dialog)

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("顶层图层:"))
        top_combo = QComboBox()
        top_combo.addItems(candidates)
        current = self.layer_tree.selected_layer_name()
        if current in candidates:
            top_combo.setCurrentText(current)
        top_layout.addWidget(top_combo)
        layout.addLayout(top_layout)

        bottom_layout = QHBoxLayout()
        bottom_layout.addWidget(QLabel("底层图层:"))
        bottom_combo = QComboBox()
        bottom_combo.addItems(candidates)
        # 默认选择与顶层不同的第一个图层
        default_bottom = candidates[1] if candidates[0] == top_combo.currentText() else candidates[0]
        bottom_combo.setCurrentText(default_bottom)
        bottom_layout.addWidget(bottom_combo)
        layout.addLayout(bottom_layout)

        orient_layout = QHBoxLayout()
        orient_layout.addWidget(QLabel("方向:"))
        orient_combo = QComboBox()
        orient_combo.addItems(["垂直", "水平"])
        orient_layout.addWidget(orient_combo)
        layout.addLayout(orient_layout)

        def start():
            top_name = top_combo.currentText()
            bottom_name = bottom_combo.currentText()
            if top_name == bottom_name:
                QMessageBox.warning(self, "提示", "顶层与底层不能选择同一图层")
                return
            orientation = 'vertical' if orient_combo.currentText() == "垂直" else 'horizontal'
            self._select_and_display_layer(top_name)
            bottom_item = self.layer_tree.get_layer(bottom_name)
            try:
                self.canvas.start_swipe(np.asarray(bottom_item.data), orientation=orientation)
                self.statusBar().showMessage(f"卷帘对比: {top_name} / {bottom_name}")
                dialog.accept()
            except Exception as e:
                logger.exception("启动卷帘对比失败")
                QMessageBox.critical(self, "卷帘对比失败", str(e))

        btn = QPushButton("开始对比")
        btn.clicked.connect(start)
        layout.addWidget(btn)
        dialog.exec_()

    def _stop_swipe_compare(self):
        self.canvas.stop_swipe()
        self.statusBar().showMessage("已停止卷帘对比")

    def _generate_sample_data(self):
        from PyQt5.QtWidgets import QFileDialog
        from ..core.sample_data import generate_sample_data_package

        path = QFileDialog.getExistingDirectory(self, "选择示例数据包保存目录")
        if not path:
            return
        try:
            output_dir = Path(path) / 'rs_geology_sample_data'
            generate_sample_data_package(output_dir)
            self.statusBar().showMessage(f"示例数据包已生成: {output_dir}")
            QMessageBox.information(
                self, "完成",
                f"示例数据包已生成至:\n{output_dir}\n\n"
                "包含 sample_landsat.tif、sample_geochem.csv、\n"
                "sample_faults.geojson、sample_deposits.geojson 及 README.txt")
        except Exception as e:
            logger.exception("生成示例数据包失败")
            QMessageBox.critical(self, "生成失败", str(e))

    def _show_profile_plot(self, profile, layer_name, p1, p2):
        from PyQt5.QtWidgets import QDialog, QVBoxLayout
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

        dialog = QDialog(self)
        dialog.setWindowTitle(f"剖面线 - {layer_name}")
        dialog.resize(600, 400)
        layout = QVBoxLayout(dialog)
        fig = Figure(figsize=(6, 4))
        ax = fig.add_subplot(111)
        ax.plot(profile['distance'], profile['values'], 'b-')
        ax.set_xlabel("距离 (像素)")
        ax.set_ylabel("像元值")
        ax.set_title(f"从 {p1} 到 {p2}")
        ax.grid(True)
        canvas = FigureCanvas(fig)
        layout.addWidget(canvas)
        dialog.exec_()

    def _save_project(self):
        from PyQt5.QtWidgets import QFileDialog
        from ..core.project import save_project, default_project_path, build_project_state
        path, _ = QFileDialog.getSaveFileName(
            self, "保存项目", str(default_project_path() / "project.rsproj"),
            "RS Geology Project (*.rsproj)")
        if not path:
            return
        try:
            state = build_project_state(self)
            save_project(path, state)
            self.statusBar().showMessage(f"项目已保存: {path}")
        except Exception as e:
            logger.exception("保存项目失败")
            QMessageBox.critical(self, "保存项目失败", str(e))

    def _load_project(self):
        from PyQt5.QtWidgets import QFileDialog
        from ..core.project import load_project, default_project_path
        path, _ = QFileDialog.getOpenFileName(
            self, "加载项目", str(default_project_path()),
            "RS Geology Project (*.rsproj)")
        if not path:
            return
        try:
            state = load_project(path)
            # 恢复图层可见性
            if hasattr(self, 'layer_tree') and 'layers' in state:
                for layer_state in state['layers']:
                    item = self.layer_tree.get_layer(layer_state['name'])
                    if item is not None:
                        item.setCheckState(0, 2 if layer_state['visible'] else 0)
            self.statusBar().showMessage(f"项目已加载: {path}")
            logger.info(f"加载项目: {path}, 状态: {state.get('rs_source')}")
        except Exception as e:
            logger.exception("加载项目失败")
            QMessageBox.critical(self, "加载项目失败", str(e))

    # ---- 后台线程 ----
    def _run_in_worker(self, func, on_result, message, *args, **kwargs):
        """在 WorkerThread 中执行耗时函数，结果回到主线程。"""
        # 若前一个 Worker 仍在运行，先请求取消、断开信号并等待，避免并发结果冲突
        if self._worker is not None:
            if self._worker.isRunning():
                self._worker.stop()
                self._worker.wait(3000)
            try:
                self._worker.result.disconnect()
                self._worker.error.disconnect()
                self._worker.finished_work.disconnect()
            except Exception:
                pass
        self.progress.setRange(0, 0)
        self.statusBar().showMessage(message)
        self._worker = WorkerThread(func, *args, **kwargs)
        self._worker.result.connect(on_result)
        self._worker.error.connect(lambda msg: QMessageBox.critical(self, "处理失败", msg))
        self._worker.finished_work.connect(lambda: self.progress.setRange(0, 100))
        self._worker.finished_work.connect(lambda: self.statusBar().showMessage("就绪"))
        self._worker.start()

    # ---- 导出 ----
    def _export_current_layer_geotiff(self):
        name = self.layer_tree.selected_layer_name()
        if name is None:
            QMessageBox.information(self, "提示", "请先在图层树中选择要导出的图层")
            return
        item = self.layer_tree.get_layer(name)
        if item is None or item.data is None:
            QMessageBox.information(self, "提示", "所选图层无数据")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出 GeoTIFF", str(Path(APP_CONFIG['default_export_dir']) / f"{name}.tif"),
            "GeoTIFF (*.tif *.TIF)")
        if not path:
            return

        try:
            import rasterio
            arr = np.asarray(item.data)
            profile = self.rs_data.build_profile(count=1, dtype=arr.dtype) if self.rs_data else {
                'driver': 'GTiff', 'height': arr.shape[0], 'width': arr.shape[1],
                'count': 1, 'dtype': arr.dtype, 'crs': None, 'transform': None}
            with rasterio.open(path, 'w', **profile) as dst:
                dst.write(arr, 1)
            logger.info(f"导出 GeoTIFF: {path}")
            self.statusBar().showMessage(f"已导出: {path}")
        except Exception as e:
            logger.exception("导出 GeoTIFF 失败")
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_lineaments(self):
        name = self.layer_tree.selected_layer_name()
        if name is None:
            # 尝试查找线性构造图层
            for n, item in self.layer_tree._layers.items():
                if '线性构造' in n and item.data is not None:
                    name = n
                    break
        if name is None:
            QMessageBox.information(self, "提示", "请先在图层树中选择线性构造图层")
            return

        item = self.layer_tree.get_layer(name)
        if item is None or item.data is None:
            QMessageBox.information(self, "提示", "所选图层无数据")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出线性构造", str(Path(APP_CONFIG['default_export_dir']) / "lineaments.shp"),
            "Shapefile (*.shp);;GeoJSON (*.geojson)")
        if not path:
            return

        try:
            from ..core.rs_algorithms.lineament import extract_line_segments, lineament_to_geodataframe
            skeleton = item.data.astype(np.uint8)
            lines = extract_line_segments(skeleton)
            if not lines:
                QMessageBox.information(self, "提示", "未提取到线段")
                return
            transform = self.rs_data.profile.get('transform') if self.rs_data else None
            crs = self.rs_data.profile.get('crs') if self.rs_data else None
            gdf = lineament_to_geodataframe(lines, transform=transform, crs=crs)
            if path.lower().endswith('.geojson'):
                gdf.to_file(path, driver='GeoJSON')
            else:
                gdf.to_file(path)
            logger.info(f"导出线性构造: {path}")
            self.statusBar().showMessage(f"已导出: {path}")
        except Exception as e:
            logger.exception("导出线性构造失败")
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_current_layer_png(self):
        name = self.layer_tree.selected_layer_name()
        if name is None:
            QMessageBox.information(self, "提示", "请先在图层树中选择要导出的图层")
            return
        item = self.layer_tree.get_layer(name)
        if item is None or item.data is None:
            QMessageBox.information(self, "提示", "所选图层无数据")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 PNG", str(Path(APP_CONFIG['default_export_dir']) / f"{name}.png"),
            "PNG (*.png)")
        if not path:
            return
        try:
            from ..core.reporting import export_layer_to_png
            cmap = 'jet'
            if item.data_type == 'classification':
                cmap = 'tab10'
            export_layer_to_png(item.data, path, cmap=cmap, title=name)
            logger.info(f"导出 PNG: {path}")
            self.statusBar().showMessage(f"已导出: {path}")
        except Exception as e:
            logger.exception("导出 PNG 失败")
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_alteration_report(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据并运行综合蚀变")
            return
        # 尝试从图层树中找到最新的蚀变分级图层
        iron = hydroxyl = combined = None
        for n, item in self.layer_tree._layers.items():
            if item.data is None:
                continue
            if n.startswith('铁染分级'):
                iron = item.data
            elif n.startswith('羟基分级'):
                hydroxyl = item.data
            elif n.startswith('综合蚀变分级'):
                combined = item.data
        if combined is None:
            QMessageBox.information(self, "提示", "未找到综合蚀变分级结果，请先运行“综合蚀变分级”")
            return
        if iron is None or hydroxyl is None:
            # 如果没有单独分级，用 combined 占位
            iron = iron if iron is not None else combined
            hydroxyl = hydroxyl if hydroxyl is not None else combined

        out_dir = QFileDialog.getExistingDirectory(
            self, "选择报告输出目录", APP_CONFIG['default_export_dir'])
        if not out_dir:
            return
        try:
            from ..core.reporting import build_alteration_report
            html_path = build_alteration_report(self.rs_data, iron, hydroxyl, combined, out_dir)
            logger.info(f"生成报告: {html_path}")
            self.statusBar().showMessage(f"报告已生成: {html_path}")
            QMessageBox.information(self, "报告生成完成", f"HTML 报告已保存到:\n{html_path}")
        except Exception as e:
            logger.exception("生成报告失败")
            QMessageBox.critical(self, "生成失败", str(e))

    def _export_prediction_package(self):
        """导出综合预测规范产物包：有利度图/三位一体图 GeoTIFF + 靶区 Shapefile + 统计 Excel。"""
        prospectivity = getattr(self, 'last_prospectivity', None)
        trinity = getattr(self, 'last_trinity', None)
        trinity_map = trinity.get('trinity_map') if isinstance(trinity, dict) else None
        targets = getattr(self, 'last_targets', None)
        validation = getattr(self, 'last_validation', None)
        grid = getattr(self, 'deposit_grid', None) or getattr(self, 'evidence_grid', None)

        if prospectivity is None and trinity_map is None and not targets:
            QMessageBox.information(self, "提示",
                                    "尚未生成预测产物（有利度图 / 三位一体图 / 找矿靶区）。\n"
                                    "请先运行预测、三位一体组织或靶区圈定。")
            return

        out_dir = QFileDialog.getExistingDirectory(
            self, "选择产物导出目录", APP_CONFIG['default_export_dir'])
        if not out_dir:
            return
        try:
            from ..core.io.export import export_prediction_package
            paths = export_prediction_package(
                prospectivity=prospectivity, trinity_map=trinity_map, grid=grid,
                targets=targets, validation=validation, out_dir=out_dir)
            if not paths:
                QMessageBox.information(self, "提示", "没有可导出的产物（缺少地理参考网格）。")
                return
            lines = "\n".join(f"• {k}: {v}" for k, v in paths.items())
            logger.info("导出预测产物包:\n" + lines)
            self.statusBar().showMessage(f"已导出 {len(paths)} 个产物到: {out_dir}")
            QMessageBox.information(self, "导出完成",
                                    f"已导出 {len(paths)} 个规范产物到:\n{out_dir}\n\n{lines}")
        except Exception as e:
            logger.exception("导出预测产物包失败")
            QMessageBox.critical(self, "导出失败", str(e))

    def _toggle_histogram(self, checked):
        self.histogram_dock.setVisible(checked)

    def _stretch_contrast(self):
        name = self.layer_tree.selected_layer_name()
        if name is None:
            QMessageBox.information(self, "提示", "请先在图层树中选择一个图层")
            return
        item = self.layer_tree.get_layer(name)
        if item is None or item.data is None:
            QMessageBox.information(self, "提示", "所选图层无数据")
            return
        if item.data_type not in ('index', 'gray'):
            QMessageBox.information(self, "提示", "仅支持单波段/指数图层的对比度拉伸")
            return

        data = np.asarray(item.data)
        current_vmin, current_vmax, current_cmap = self.canvas.current_stretch()
        dlg = ContrastStretchDialog(data, current_vmin, current_vmax, current_cmap, parent=self)
        if dlg.exec_() != ContrastStretchDialog.Accepted:
            return
        params = dlg.get_params()
        if params['equalize']:
            from skimage.exposure import equalize_hist
            stretched = equalize_hist(np.nan_to_num(data, nan=data.min()))
            self.canvas.display_index(stretched, title=f"{name}-均衡化", cmap=params['cmap'], vmin=0, vmax=1)
        else:
            self.canvas.display_index(data, title=name, cmap=params['cmap'],
                                      vmin=params['vmin'], vmax=params['vmax'])

    def _subset_by_window(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QGridLayout, QSpinBox, QLabel, QPushButton, QDialogButtonBox
        dlg = QDialog(self)
        dlg.setWindowTitle("按窗口裁剪")
        layout = QVBoxLayout(dlg)
        grid = QGridLayout()
        h, w = self.rs_data.shape
        spins = {}
        for i, (label, default) in enumerate([
            ("行起始", 0), ("行结束", h), ("列起始", 0), ("列结束", w)
        ]):
            grid.addWidget(QLabel(label), i, 0)
            spin = QSpinBox()
            spin.setRange(0, max(h, w))
            spin.setValue(default)
            grid.addWidget(spin, i, 1)
            spins[label] = spin
        layout.addLayout(grid)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)
        if dlg.exec_() != QDialog.Accepted:
            return
        window = (
            spins["行起始"].value(), spins["行结束"].value(),
            spins["列起始"].value(), spins["列结束"].value()
        )
        try:
            self.rs_controller.subset_by_window(window)
        except Exception as e:
            logger.exception("窗口裁剪失败")
            QMessageBox.critical(self, "裁剪失败", str(e))

    def _subset_by_shapefile(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 Shapefile/GeoJSON", APP_CONFIG['default_data_dir'],
            "Shapefile (*.shp);;GeoJSON (*.geojson)")
        if not path:
            return
        try:
            self.rs_controller.subset_by_shapefile(path)
        except Exception as e:
            logger.exception("矢量裁剪失败")
            QMessageBox.critical(self, "裁剪失败", str(e))

    def _apply_toa(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        try:
            self.rs_controller.apply_toa()
        except Exception as e:
            logger.exception("TOA 转换失败")
            QMessageBox.critical(self, "TOA 转换失败", str(e))

    def _apply_dos(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        try:
            self.rs_controller.apply_dos()
        except Exception as e:
            logger.exception("DOS 校正失败")
            QMessageBox.critical(self, "DOS 校正失败", str(e))

    def _apply_cloud_mask(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        try:
            self.rs_controller.run_cloud_mask()
        except Exception as e:
            logger.exception("云掩膜应用失败")
            QMessageBox.critical(self, "云掩膜失败", str(e))

    def _apply_unify_resolution(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        try:
            self.rs_controller.apply_unify_resolution()
        except Exception as e:
            logger.exception("统一分辨率失败")
            QMessageBox.critical(self, "统一分辨率失败", str(e))

    def _apply_coregister(self):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        try:
            self.rs_controller.apply_coregister()
        except Exception as e:
            logger.exception("自动配准失败")
            QMessageBox.critical(self, "自动配准失败", str(e))

    def _apply_filter(self, filter_name, **kwargs):
        if self.rs_data is None:
            QMessageBox.information(self, "提示", "请先加载遥感数据")
            return
        try:
            from .widgets.algorithm_dialogs import FilterDialog
            layer_names = [
                name for name, (_, item) in self.layer_tree._layers.items()
                if item.data is not None and item.data_type in ('index', 'gray', 'rgb')
            ]
            dialog = FilterDialog(
                self.rs_data.names, layer_names, filter_name, parent=self)
            if dialog.exec_() != FilterDialog.Accepted:
                return
            params = dialog.get_params()
            params.update(kwargs)
            self.rs_controller.apply_filter(filter_name, **params)
        except Exception as e:
            logger.exception(f"滤波失败: {filter_name}")
            QMessageBox.critical(self, "滤波失败", str(e))

    def _show_settings(self):
        from .widgets.settings_dialog import SettingsDialog
        dlg = SettingsDialog(self)
        if dlg.exec_():
            self._apply_styles()

    def _open_usage_doc(self):
        from PyQt5.QtGui import QDesktopServices
        from PyQt5.QtCore import QUrl
        from pathlib import Path

        doc_path = Path(__file__).resolve().parents[2] / 'docs' / 'usage.md'
        if doc_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(doc_path)))
        else:
            QMessageBox.information(self, "提示", f"未找到使用说明文件:\n{doc_path}")

    def _open_quickref_doc(self):
        from PyQt5.QtGui import QDesktopServices
        from PyQt5.QtCore import QUrl

        doc_path = Path(__file__).resolve().parents[2] / 'docs' / '课题任务速查.md'
        if doc_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(doc_path)))
        else:
            QMessageBox.information(self, "提示", f"未找到课题任务速查文件:\n{doc_path}")

    def _show_about(self):
        QMessageBox.about(self, "关于", "遥感地质学专业软件 v2.0\n面向矿床学遥感应用与地球化学分析")
