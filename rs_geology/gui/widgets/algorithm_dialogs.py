# -*- coding: utf-8 -*-
"""
高级算法参数对话框
为 PCA/MNF/Crosta、SAM、线性构造、综合蚀变等提供参数化配置。
"""

from typing import Dict, List, Optional

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QGridLayout, QHBoxLayout,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit,
    QPushButton, QDialogButtonBox, QListWidget, QCheckBox,
    QGroupBox, QButtonGroup, QRadioButton, QWidget,
)
from PyQt5.QtCore import Qt


class FilterDialog(QDialog):
    """滤波图层选择对话框。"""

    def __init__(self, band_names: List[str], layer_names: List[str],
                 filter_name: str, parent=None):
        super().__init__(parent)
        self.filter_name = filter_name
        self.setWindowTitle(f"{filter_name} - 选择图层/波段")
        self.resize(420, 360)
        self._build_ui(band_names, layer_names)

    def _build_ui(self, band_names, layer_names):
        layout = QVBoxLayout(self)

        source_group = QGroupBox("选择数据源")
        source_layout = QVBoxLayout(source_group)
        self.combo_source = QComboBox()
        for name in band_names:
            self.combo_source.addItem(f"波段: {name}", ('band', name))
        for name in layer_names:
            self.combo_source.addItem(f"图层: {name}", ('layer', name))
        source_layout.addWidget(self.combo_source)
        layout.addWidget(source_group)

        param_group = QGroupBox("参数")
        param_layout = QGridLayout(param_group)
        self.param_widget = None

        if self.filter_name == 'gaussian_filter':
            param_layout.addWidget(QLabel("Sigma:"), 0, 0)
            self.spin_sigma = QDoubleSpinBox()
            self.spin_sigma.setRange(0.1, 10.0)
            self.spin_sigma.setSingleStep(0.1)
            self.spin_sigma.setValue(1.0)
            param_layout.addWidget(self.spin_sigma, 0, 1)
        elif self.filter_name in ('median_filter', 'mean_filter'):
            param_layout.addWidget(QLabel("核大小:"), 0, 0)
            self.spin_size = QSpinBox()
            self.spin_size.setRange(3, 21)
            self.spin_size.setSingleStep(2)
            self.spin_size.setValue(3)
            param_layout.addWidget(self.spin_size, 0, 1)
        else:
            param_layout.addWidget(QLabel("当前滤波器无额外参数"), 0, 0, 1, 2)

        layout.addWidget(param_group)
        layout.addStretch()

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def get_params(self) -> Dict:
        source_type, source_name = self.combo_source.currentData()
        params = {'source_type': source_type, 'source_name': source_name}
        if self.filter_name == 'gaussian_filter':
            params['sigma'] = self.spin_sigma.value()
        elif self.filter_name in ('median_filter', 'mean_filter'):
            params['size'] = self.spin_size.value()
        return params


class _AlgorithmDialog(QDialog):
    """参数对话框基类。"""

    def __init__(self, title: str, band_names: List[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(480, 360)
        self.band_names = band_names or []
        self._main_layout = QVBoxLayout(self)
        self._build_ui()
        self._add_buttons()

    def _build_ui(self):
        raise NotImplementedError

    def _add_buttons(self):
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self._main_layout.addWidget(self.buttons)

    def _band_list_widget(self, selection_mode=QListWidget.MultiSelection,
                          default_all: bool = True) -> QListWidget:
        widget = QListWidget()
        widget.setSelectionMode(selection_mode)
        for name in self.band_names:
            item = widget.addItem(name)
        if default_all:
            widget.selectAll()
        return widget

    def selected_bands(self, widget: QListWidget) -> List[str]:
        return [item.text() for item in widget.selectedItems()]

    def get_params(self) -> Dict:
        """子类重写，返回参数字典。"""
        raise NotImplementedError


class PCADialog(_AlgorithmDialog):
    """PCA / MNF / Crosta 参数对话框。"""

    def __init__(self, band_names: List[str], method: str = 'PCA', parent=None):
        self.method = method
        title = {'PCA': 'PCA 参数', 'MNF': 'MNF 参数', 'Crosta': 'Crosta 综合蚀变参数'}[method]
        super().__init__(title, band_names, parent)

    def _build_ui(self):
        band_group = QGroupBox("选择波段")
        band_layout = QVBoxLayout(band_group)
        self.list_bands = self._band_list_widget()
        band_layout.addWidget(self.list_bands)
        self._main_layout.addWidget(band_group)

        param_group = QGroupBox("参数")
        param_layout = QGridLayout(param_group)

        row = 0
        self.spin_components = QSpinBox()
        self.spin_components.setRange(1, max(1, len(self.band_names)))
        self.spin_components.setValue(min(6, len(self.band_names)))
        param_layout.addWidget(QLabel("主成分数:"), row, 0)
        param_layout.addWidget(self.spin_components, row, 1)

        row += 1
        self.spin_max_pixels = QSpinBox()
        self.spin_max_pixels.setRange(1000, 500000)
        self.spin_max_pixels.setSingleStep(5000)
        self.spin_max_pixels.setValue(50000)
        param_layout.addWidget(QLabel("最大采样像元:"), row, 0)
        param_layout.addWidget(self.spin_max_pixels, row, 1)

        if self.method in ('PCA', 'MNF'):
            row += 1
            self.check_standardize = QCheckBox("标准化（相关系数矩阵）")
            self.check_standardize.setChecked(True)
            param_layout.addWidget(self.check_standardize, row, 0, 1, 2)

        if self.method == 'Crosta':
            row += 1
            self.combo_iron_sign = QComboBox()
            self.combo_iron_sign.addItems(['positive', 'negative'])
            self.combo_iron_sign.setCurrentText('positive')
            param_layout.addWidget(QLabel("铁染主成分符号:"), row, 0)
            param_layout.addWidget(self.combo_iron_sign, row, 1)

            row += 1
            self.combo_hydroxyl_sign = QComboBox()
            self.combo_hydroxyl_sign.addItems(['positive', 'negative'])
            self.combo_hydroxyl_sign.setCurrentText('negative')
            param_layout.addWidget(QLabel("羟基主成分符号:"), row, 0)
            param_layout.addWidget(self.combo_hydroxyl_sign, row, 1)

        self._main_layout.addWidget(param_group)
        self._main_layout.addStretch()

    def get_params(self) -> Dict:
        params = {
            'band_names': self.selected_bands(self.list_bands),
            'n_components': self.spin_components.value(),
            'max_pixels': self.spin_max_pixels.value(),
        }
        if self.method in ('PCA', 'MNF'):
            params['standardize'] = self.check_standardize.isChecked()
        if self.method == 'Crosta':
            params['iron_sign'] = self.combo_iron_sign.currentText()
            params['hydroxyl_sign'] = self.combo_hydroxyl_sign.currentText()
        return params


class SAMDialog(_AlgorithmDialog):
    """SAM 端元提取与分类参数对话框。"""

    def __init__(self, band_names: List[str], parent=None):
        super().__init__("SAM 光谱角制图参数", band_names, parent)

    def _build_ui(self):
        band_group = QGroupBox("选择波段")
        band_layout = QVBoxLayout(band_group)
        self.list_bands = self._band_list_widget()
        band_layout.addWidget(self.list_bands)
        self._main_layout.addWidget(band_group)

        param_group = QGroupBox("端元提取参数")
        param_layout = QGridLayout(param_group)

        self.spin_n_endmembers = QSpinBox()
        self.spin_n_endmembers.setRange(1, 20)
        self.spin_n_endmembers.setValue(3)
        param_layout.addWidget(QLabel("端元数量:"), 0, 0)
        param_layout.addWidget(self.spin_n_endmembers, 0, 1)

        self.spin_n_iterations = QSpinBox()
        self.spin_n_iterations.setRange(100, 20000)
        self.spin_n_iterations.setSingleStep(500)
        self.spin_n_iterations.setValue(1000)
        param_layout.addWidget(QLabel("PPI 迭代次数:"), 1, 0)
        param_layout.addWidget(self.spin_n_iterations, 1, 1)

        self.spin_max_pixels = QSpinBox()
        self.spin_max_pixels.setRange(1000, 500000)
        self.spin_max_pixels.setSingleStep(5000)
        self.spin_max_pixels.setValue(50000)
        param_layout.addWidget(QLabel("最大采样像元:"), 2, 0)
        param_layout.addWidget(self.spin_max_pixels, 2, 1)

        self.spin_angle_threshold = QDoubleSpinBox()
        self.spin_angle_threshold.setRange(0.0, 1.57)
        self.spin_angle_threshold.setSingleStep(0.05)
        self.spin_angle_threshold.setValue(0.15)
        self.spin_angle_threshold.setDecimals(3)
        param_layout.addWidget(QLabel("角度阈值 (rad):"), 3, 0)
        param_layout.addWidget(self.spin_angle_threshold, 3, 1)

        self.check_multi = QCheckBox("多端元分类（生成每个端元的角度图）")
        self.check_multi.setChecked(True)
        param_layout.addWidget(self.check_multi, 4, 0, 1, 2)

        self._main_layout.addWidget(param_group)
        self._main_layout.addStretch()

    def get_params(self) -> Dict:
        return {
            'band_names': self.selected_bands(self.list_bands),
            'n_endmembers': self.spin_n_endmembers.value(),
            'n_iterations': self.spin_n_iterations.value(),
            'max_pixels': self.spin_max_pixels.value(),
            'angle_threshold': self.spin_angle_threshold.value(),
            'multi': self.check_multi.isChecked(),
        }


class LineamentDialog(_AlgorithmDialog):
    """线性构造提取参数对话框。"""

    def __init__(self, band_names: List[str], parent=None):
        super().__init__("线性构造提取参数", band_names, parent)

    def _build_ui(self):
        band_group = QGroupBox("选择波段")
        band_layout = QVBoxLayout(band_group)
        self.combo_band = QComboBox()
        self.combo_band.addItems(self.band_names)
        # 默认尝试 SWIR1
        for i, name in enumerate(self.band_names):
            if 'swir' in name.lower() or name in ('B6', 'B11', 'B12'):
                self.combo_band.setCurrentIndex(i)
                break
        band_layout.addWidget(self.combo_band)
        self._main_layout.addWidget(band_group)

        param_group = QGroupBox("边缘检测参数")
        param_layout = QGridLayout(param_group)

        self.combo_method = QComboBox()
        self.combo_method.addItems(['canny', 'sobel', 'prewitt'])
        param_layout.addWidget(QLabel("边缘检测方法:"), 0, 0)
        param_layout.addWidget(self.combo_method, 0, 1)

        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.1, 5.0)
        self.spin_sigma.setSingleStep(0.1)
        self.spin_sigma.setValue(1.0)
        param_layout.addWidget(QLabel("Canny Sigma:"), 1, 0)
        param_layout.addWidget(self.spin_sigma, 1, 1)

        self.spin_low_threshold = QDoubleSpinBox()
        self.spin_low_threshold.setRange(0.0, 1.0)
        self.spin_low_threshold.setSingleStep(0.01)
        self.spin_low_threshold.setValue(0.05)
        param_layout.addWidget(QLabel("低阈值:"), 2, 0)
        param_layout.addWidget(self.spin_low_threshold, 2, 1)

        self.spin_high_threshold = QDoubleSpinBox()
        self.spin_high_threshold.setRange(0.0, 1.0)
        self.spin_high_threshold.setSingleStep(0.01)
        self.spin_high_threshold.setValue(0.15)
        param_layout.addWidget(QLabel("高阈值:"), 3, 0)
        param_layout.addWidget(self.spin_high_threshold, 3, 1)

        hough_group = QGroupBox("Hough 线段提取")
        hough_layout = QGridLayout(hough_group)

        self.spin_min_length = QSpinBox()
        self.spin_min_length.setRange(5, 500)
        self.spin_min_length.setValue(20)
        hough_layout.addWidget(QLabel("最小线段长度:"), 0, 0)
        hough_layout.addWidget(self.spin_min_length, 0, 1)

        self.spin_line_gap = QSpinBox()
        self.spin_line_gap.setRange(0, 100)
        self.spin_line_gap.setValue(10)
        hough_layout.addWidget(QLabel("线段最大间隙:"), 1, 0)
        hough_layout.addWidget(self.spin_line_gap, 1, 1)

        self.check_extract_segments = QCheckBox("提取矢量线段")
        self.check_extract_segments.setChecked(True)
        hough_layout.addWidget(self.check_extract_segments, 2, 0, 1, 2)

        self._main_layout.addWidget(param_group)
        self._main_layout.addWidget(hough_group)
        self._main_layout.addStretch()

    def get_params(self) -> Dict:
        return {
            'band': self.combo_band.currentText(),
            'method': self.combo_method.currentText(),
            'sigma': self.spin_sigma.value(),
            'low_threshold': self.spin_low_threshold.value(),
            'high_threshold': self.spin_high_threshold.value(),
            'min_length': self.spin_min_length.value(),
            'line_gap': self.spin_line_gap.value(),
            'extract_segments': self.check_extract_segments.isChecked(),
        }


class AlterationDialog(_AlgorithmDialog):
    """综合蚀变提取参数对话框。"""

    def __init__(self, band_names: List[str], index_keys: List[str], parent=None):
        self.index_keys = index_keys
        super().__init__("综合蚀变提取参数", band_names, parent)

    def _build_ui(self):
        param_group = QGroupBox("指数与掩膜")
        param_layout = QGridLayout(param_group)

        self.combo_iron = QComboBox()
        self.combo_iron.addItems(self.index_keys)
        self._set_default(self.combo_iron, 'iron_oxide_1')
        param_layout.addWidget(QLabel("铁染指数:"), 0, 0)
        param_layout.addWidget(self.combo_iron, 0, 1)

        self.combo_hydroxyl = QComboBox()
        self.combo_hydroxyl.addItems(self.index_keys)
        self._set_default(self.combo_hydroxyl, 'hydroxyl_clay')
        param_layout.addWidget(QLabel("羟基指数:"), 1, 0)
        param_layout.addWidget(self.combo_hydroxyl, 1, 1)

        self.check_veg_mask = QCheckBox("去除植被")
        self.check_veg_mask.setChecked(True)
        param_layout.addWidget(self.check_veg_mask, 2, 0, 1, 2)

        self.check_water_mask = QCheckBox("去除水体")
        self.check_water_mask.setChecked(True)
        param_layout.addWidget(self.check_water_mask, 3, 0, 1, 2)

        self._main_layout.addWidget(param_group)

        threshold_group = QGroupBox("分级方法")
        threshold_layout = QGridLayout(threshold_group)

        self.combo_method = QComboBox()
        self.combo_method.addItems(['mean_std', 'percentile', 'otsu'])
        threshold_layout.addWidget(QLabel("阈值方法:"), 0, 0)
        threshold_layout.addWidget(self.combo_method, 0, 1)

        self.spin_n_std1 = QDoubleSpinBox()
        self.spin_n_std1.setRange(0.0, 5.0)
        self.spin_n_std1.setSingleStep(0.25)
        self.spin_n_std1.setValue(1.0)
        threshold_layout.addWidget(QLabel("标准差阈值1:"), 1, 0)
        threshold_layout.addWidget(self.spin_n_std1, 1, 1)

        self.spin_n_std2 = QDoubleSpinBox()
        self.spin_n_std2.setRange(0.0, 5.0)
        self.spin_n_std2.setSingleStep(0.25)
        self.spin_n_std2.setValue(2.0)
        threshold_layout.addWidget(QLabel("标准差阈值2:"), 2, 0)
        threshold_layout.addWidget(self.spin_n_std2, 2, 1)

        self.spin_perc1 = QDoubleSpinBox()
        self.spin_perc1.setRange(0.0, 100.0)
        self.spin_perc1.setSingleStep(5.0)
        self.spin_perc1.setValue(80.0)
        threshold_layout.addWidget(QLabel("百分位阈值1 (%):"), 3, 0)
        threshold_layout.addWidget(self.spin_perc1, 3, 1)

        self.spin_perc2 = QDoubleSpinBox()
        self.spin_perc2.setRange(0.0, 100.0)
        self.spin_perc2.setSingleStep(5.0)
        self.spin_perc2.setValue(95.0)
        threshold_layout.addWidget(QLabel("百分位阈值2 (%):"), 4, 0)
        threshold_layout.addWidget(self.spin_perc2, 4, 1)

        self.spin_n_classes = QSpinBox()
        self.spin_n_classes.setRange(2, 10)
        self.spin_n_classes.setValue(3)
        threshold_layout.addWidget(QLabel("分级数:"), 5, 0)
        threshold_layout.addWidget(self.spin_n_classes, 5, 1)

        self._main_layout.addWidget(threshold_group)
        self._main_layout.addStretch()

    def _set_default(self, combo: QComboBox, key: str):
        idx = combo.findText(key)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def get_params(self) -> Dict:
        return {
            'iron_index': self.combo_iron.currentText(),
            'hydroxyl_index': self.combo_hydroxyl.currentText(),
            'veg_mask': self.check_veg_mask.isChecked(),
            'water_mask': self.check_water_mask.isChecked(),
            'method': self.combo_method.currentText(),
            'n_std': (self.spin_n_std1.value(), self.spin_n_std2.value()),
            'percentiles': (self.spin_perc1.value(), self.spin_perc2.value()),
            'n_classes': self.spin_n_classes.value(),
        }


class CloudMaskDialog(QDialog):
    """云掩膜参数对话框，根据数据源自动显示可用选项。"""

    def __init__(self, has_qa: bool = False, has_scl: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("云掩膜参数")
        self.resize(380, 320)
        self.has_qa = has_qa
        self.has_scl = has_scl
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        info = QLabel()
        if self.has_qa:
            info.setText("检测到 Landsat QA_PIXEL 波段")
        elif self.has_scl:
            info.setText("检测到 Sentinel-2 SCL 分类图层")
        else:
            info.setText("未检测到 QA_PIXEL 或 SCL，将使用默认逻辑")
        layout.addWidget(info)

        if self.has_qa:
            group = QGroupBox("Landsat QA_PIXEL 掩膜选项")
            grid = QGridLayout(group)
            self.check_cloud = QCheckBox("掩膜云")
            self.check_cloud.setChecked(True)
            self.check_shadow = QCheckBox("掩膜云阴影")
            self.check_shadow.setChecked(True)
            self.check_dilated = QCheckBox("掩膜膨胀云")
            self.check_dilated.setChecked(True)
            self.check_cirrus = QCheckBox("掩膜卷云")
            self.check_cirrus.setChecked(True)
            self.check_snow = QCheckBox("掩膜雪")
            self.check_snow.setChecked(False)
            grid.addWidget(self.check_cloud, 0, 0)
            grid.addWidget(self.check_shadow, 0, 1)
            grid.addWidget(self.check_dilated, 1, 0)
            grid.addWidget(self.check_cirrus, 1, 1)
            grid.addWidget(self.check_snow, 2, 0)
            layout.addWidget(group)
        elif self.has_scl:
            group = QGroupBox("Sentinel-2 SCL 掩膜类别")
            grid = QGridLayout(group)
            self.scl_checks = {}
            default_mask = {
                'NO_DATA (0)': True, 'SATURATED (1)': True, 'DARK (2)': False,
                'SHADOW (3)': True, 'VEGETATION (4)': False, 'BARE_SOIL (5)': False,
                'WATER (6)': False, 'LOW_CLOUD (7)': True, 'MED_CLOUD (8)': True,
                'HIGH_CLOUD (9)': True, 'THIN_CIRRUS (10)': True, 'SNOW (11)': False,
            }
            row, col = 0, 0
            for label, checked in default_mask.items():
                chk = QCheckBox(label)
                chk.setChecked(checked)
                self.scl_checks[label.split(' ')[-1].strip('()')] = chk
                grid.addWidget(chk, row, col)
                col += 1
                if col > 1:
                    col = 0
                    row += 1
            layout.addWidget(group)

        self.btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.btn_box.accepted.connect(self.accept)
        self.btn_box.rejected.connect(self.reject)
        layout.addStretch()
        layout.addWidget(self.btn_box)

    def get_params(self) -> Dict:
        if self.has_qa:
            return {
                'mask_cloud': self.check_cloud.isChecked(),
                'mask_cloud_shadow': self.check_shadow.isChecked(),
                'mask_dilated_cloud': self.check_dilated.isChecked(),
                'mask_cirrus': self.check_cirrus.isChecked(),
                'mask_snow': self.check_snow.isChecked(),
            }
        elif self.has_scl:
            classes = []
            for cls_str, chk in self.scl_checks.items():
                if chk.isChecked():
                    classes.append(int(cls_str))
            return {'classes_to_mask': classes}
        return {}
