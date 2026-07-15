# -*- coding: utf-8 -*-
"""
机器学习参数面板

- 根据 model_registry 动态生成模型参数输入控件
- 提供超参数搜索配置面板
"""

from typing import Any, Dict, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QLineEdit, QScrollArea, QFrame, QPushButton, QMessageBox,
)

from ...core.ml.model_registry import (
    list_available_models, get_model_spec, get_model_name, get_default_params
)


class MLParamsWidget(QWidget):
    """动态模型参数面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_key = None
        self._controls: Dict[str, Any] = {}
        self._advanced_controls: Dict[str, Any] = {}
        self._advanced_visible = False

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 模型选择
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("模型:"))
        self.combo_model = QComboBox()
        self.combo_model.currentTextChanged.connect(self._on_model_changed)
        model_row.addWidget(self.combo_model, 1)
        layout.addLayout(model_row)

        # 高级参数开关
        self.chk_advanced = QCheckBox("显示高级参数")
        self.chk_advanced.stateChanged.connect(self._toggle_advanced)
        layout.addWidget(self.chk_advanced)

        # 参数滚动区
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        self.params_container = QWidget()
        self.params_layout = QFormLayout(self.params_container)
        self.params_layout.setLabelAlignment(Qt.AlignRight)
        scroll.setWidget(self.params_container)
        layout.addWidget(scroll)

        # 重置按钮
        self.btn_reset = QPushButton("恢复默认参数")
        self.btn_reset.clicked.connect(self._reset_params)
        layout.addWidget(self.btn_reset)

        self._refresh_model_list()

    def _refresh_model_list(self):
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        for key in list_available_models():
            self.combo_model.addItem(get_model_name(key), key)
        self.combo_model.blockSignals(False)
        if self.combo_model.count() > 0:
            self._on_model_changed(self.combo_model.currentText())

    def _on_model_changed(self, text: str):
        key = self.combo_model.currentData()
        if key == self._current_key:
            return
        self._current_key = key
        self._rebuild_params()

    def _rebuild_params(self):
        # 清空旧控件
        while self.params_layout.count():
            item = self.params_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._controls.clear()
        self._advanced_controls.clear()

        key = self._current_key
        if key is None:
            return

        spec = get_model_spec(key)
        for param in spec.params:
            widget = self._create_control(param)
            label = QLabel(f"{param.name}:")
            label.setToolTip(param.description)
            widget.setToolTip(param.description)
            if param.tunable:
                self._controls[param.name] = widget
            else:
                self._advanced_controls[param.name] = widget
                widget.setVisible(self._advanced_visible)
            self.params_layout.addRow(label, widget)

    def _create_control(self, param):
        if param.dtype == 'int':
            spin = QSpinBox()
            spin.setRange(int(param.min_value) if param.min_value is not None else -999999,
                          int(param.max_value) if param.max_value is not None else 999999)
            if param.step:
                spin.setSingleStep(int(param.step))
            spin.setValue(int(param.default))
            return spin

        if param.dtype == 'float':
            spin = QDoubleSpinBox()
            spin.setDecimals(6)
            spin.setRange(float(param.min_value) if param.min_value is not None else -1e9,
                          float(param.max_value) if param.max_value is not None else 1e9)
            if param.step:
                spin.setSingleStep(float(param.step))
            spin.setValue(float(param.default))
            return spin

        if param.dtype == 'categorical':
            combo = QComboBox()
            for choice in param.choices or []:
                combo.addItem('None' if choice is None else str(choice), choice)
            idx = combo.findData(param.default)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            return combo

        if param.dtype == 'bool':
            chk = QCheckBox()
            chk.setChecked(bool(param.default))
            return chk

        # 默认字符串输入
        line = QLineEdit(str(param.default))
        return line

    def _toggle_advanced(self, state: int):
        self._advanced_visible = (state == Qt.Checked)
        for widget in self._advanced_controls.values():
            widget.setVisible(self._advanced_visible)

    def _reset_params(self):
        if self._current_key is None:
            return
        defaults = get_default_params(self._current_key)
        self.set_params(defaults)

    def current_model_key(self) -> Optional[str]:
        return self._current_key

    def get_params(self) -> Dict[str, Any]:
        """读取面板上的参数值。"""
        params = {}
        all_controls = {**self._controls, **self._advanced_controls}
        spec = get_model_spec(self._current_key)
        for name, widget in all_controls.items():
            param = spec.get_param(name)
            if param is None:
                continue
            if param.dtype == 'int':
                params[name] = widget.value()
            elif param.dtype == 'float':
                params[name] = widget.value()
            elif param.dtype == 'categorical':
                params[name] = widget.currentData()
            elif param.dtype == 'bool':
                params[name] = widget.isChecked()
            else:
                text = widget.text().strip()
                if text.lower() in ('none', ''):
                    params[name] = None
                else:
                    params[name] = text
        return params

    def set_params(self, params: Dict[str, Any]):
        """根据字典设置面板参数值。"""
        spec = get_model_spec(self._current_key)
        for name, value in params.items():
            widget = self._controls.get(name) or self._advanced_controls.get(name)
            if widget is None:
                continue
            param = spec.get_param(name)
            if param.dtype == 'int':
                widget.setValue(int(value))
            elif param.dtype == 'float':
                widget.setValue(float(value))
            elif param.dtype == 'categorical':
                idx = widget.findData(value)
                if idx >= 0:
                    widget.setCurrentIndex(idx)
            elif param.dtype == 'bool':
                widget.setChecked(bool(value))
            else:
                widget.setText(str(value) if value is not None else '')


class MLTuningWidget(QWidget):
    """超参数搜索配置面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        group = QGroupBox("超参数搜索")
        form = QFormLayout(group)

        self.combo_strategy = QComboBox()
        self.combo_strategy.addItems(['random', 'grid', 'optuna'])
        self.combo_strategy.setToolTip("random: 随机搜索；grid: 网格搜索；optuna: 贝叶斯优化")
        form.addRow("策略:", self.combo_strategy)

        self.spin_n_iter = QSpinBox()
        self.spin_n_iter.setRange(5, 500)
        self.spin_n_iter.setValue(50)
        self.spin_n_iter.setToolTip("Random 采样次数或 Optuna trials 数")
        form.addRow("迭代次数:", self.spin_n_iter)

        self.spin_cv = QSpinBox()
        self.spin_cv.setRange(2, 10)
        self.spin_cv.setValue(5)
        self.spin_cv.setToolTip("交叉验证折数")
        form.addRow("CV 折数:", self.spin_cv)

        self.combo_scoring = QComboBox()
        self.combo_scoring.addItems([
            'roc_auc', 'f1', 'precision', 'recall', 'accuracy',
            'balanced_accuracy', 'matthews_corrcoef'
        ])
        form.addRow("评估指标:", self.combo_scoring)

        self.combo_scaler = QComboBox()
        self.combo_scaler.addItem("无", None)
        self.combo_scaler.addItem("StandardScaler", 'standard')
        self.combo_scaler.addItem("MinMaxScaler", 'minmax')
        self.combo_scaler.addItem("RobustScaler", 'robust')
        self.combo_scaler.setToolTip("对需要缩放的模型自动生效（SVM/LogisticRegression/k-NN/MLP）")
        form.addRow("特征缩放:", self.combo_scaler)

        self.chk_smote = QCheckBox("训练时使用 SMOTE 过采样")
        form.addRow("", self.chk_smote)

        self.chk_spatial_cv = QCheckBox("使用空间交叉验证")
        self.chk_spatial_cv.setToolTip("需要数据表中有坐标列")
        form.addRow("", self.chk_spatial_cv)

        self.spin_timeout = QSpinBox()
        self.spin_timeout.setRange(0, 3600)
        self.spin_timeout.setValue(0)
        self.spin_timeout.setSuffix(" 秒")
        self.spin_timeout.setToolTip("仅对 Optuna 有效，0 表示不限制")
        form.addRow("超时限制:", self.spin_timeout)

        self.combo_strategy.currentTextChanged.connect(self._on_strategy_changed)
        layout.addWidget(group)
        layout.addStretch()

    def _on_strategy_changed(self, text: str):
        if text == 'grid':
            self.spin_n_iter.setEnabled(False)
            self.spin_n_iter.setToolTip("Grid 搜索按网格点数自动决定，无需设置迭代次数")
        else:
            self.spin_n_iter.setEnabled(True)
            tooltip = "Random 采样次数或 Optuna trials 数"
            self.spin_n_iter.setToolTip(tooltip)

    def get_config(self) -> Dict[str, Any]:
        return {
            'strategy': self.combo_strategy.currentText(),
            'n_iter': self.spin_n_iter.value(),
            'cv': self.spin_cv.value(),
            'scoring': self.combo_scoring.currentText(),
            'scaler': self.combo_scaler.currentData(),
            'use_smote': self.chk_smote.isChecked(),
            'spatial_cv': self.chk_spatial_cv.isChecked(),
            'timeout': self.spin_timeout.value() if self.spin_timeout.value() > 0 else None,
        }
