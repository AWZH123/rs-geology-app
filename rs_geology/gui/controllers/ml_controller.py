# -*- coding: utf-8 -*-
"""
成矿预测业务控制器
"""

import logging

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox

from ...core.ml.prospectivity import (
    random_forest_prospectivity,
    prospectivity_map,
    xgboost_prospectivity,
)

logger = logging.getLogger('rs_geology')


class MLController:
    def __init__(self, main_window):
        self.main_window = main_window

    def train_ml(self):
        if self.main_window.geochem_df is None:
            return
        features = [item.text() for item in self.main_window.combo_ml_features.selectedItems()]
        label = self.main_window.combo_ml_label.currentText()
        model_name = self.main_window.combo_ml_model.currentText()
        if not features or not label:
            return
        self._pending_ml_params = {
            'df': self.main_window.geochem_df, 'features': features, 'label': label,
            'model_name': model_name
        }
        worker_func = random_forest_prospectivity if model_name == 'RandomForest' else xgboost_prospectivity
        self.main_window._run_in_worker(
            worker_func, self._on_train_ml_done, f"正在训练 {model_name} 模型...",
            self.main_window.geochem_df, feature_cols=features, label_col=label)

    def _on_train_ml_done(self, result):
        self.main_window.ml_result = result
        params = self._pending_ml_params
        self.main_window._ml_feature_cols = params['features']
        metrics = result['metrics']
        self.main_window.ml_text.setText(
            f"模型: {params['model_name']}\n"
            f"训练特征: {params['features']}\n"
            f"Accuracy: {metrics['accuracy']:.3f}\n"
            f"Precision: {metrics['precision']:.3f}\n"
            f"Recall: {metrics['recall']:.3f}\n"
            f"F1: {metrics['f1']:.3f}\n"
            f"ROC-AUC: {metrics['roc_auc']:.3f}\n"
            f"特征重要性: {result['feature_importance']}"
        )
        logger.info(f"ML 训练完成: {params['model_name']}")
        self.refresh_raster_features()

    def refresh_raster_features(self):
        """刷新可用于预测图的栅格图层列表。"""
        self.main_window.combo_raster_features.clear()
        if self.main_window.rs_data is None:
            return
        # 优先列出波段
        for name in self.main_window.rs_data.names:
            self.main_window.combo_raster_features.addItem(f"[波段] {name}")
        # 再列出图层树中的二维图层
        for name, (tree_item, layer_item) in self.main_window.layer_tree._layers.items():
            if layer_item.data_type in ('index', 'gray') and layer_item.data is not None:
                display_name = f"[图层] {name}"
                if not self.main_window.combo_raster_features.findItems(display_name, Qt.MatchExactly):
                    self.main_window.combo_raster_features.addItem(display_name)

    def predict_map(self):
        if self.main_window.ml_result is None:
            QMessageBox.information(self.main_window, "提示", "请先训练模型")
            return
        if self.main_window.rs_data is None:
            QMessageBox.information(self.main_window, "提示", "请先加载遥感数据")
            return
        if not hasattr(self.main_window, '_ml_feature_cols') or not self.main_window._ml_feature_cols:
            QMessageBox.information(self.main_window, "提示", "未记录训练特征")
            return

        selected = [item.text() for item in self.main_window.combo_raster_features.selectedItems()]
        if not selected:
            QMessageBox.information(self.main_window, "提示", "请在“栅格特征”中选择至少一个图层")
            return

        expected = len(self.main_window._ml_feature_cols)
        if len(selected) != expected:
            QMessageBox.information(
                self.main_window, "提示",
                f"训练特征数量为 {expected}，但选择了 {len(selected)} 个栅格图层，请保持数量一致。")
            return

        try:
            h, w = self.main_window.rs_data.shape
            stack = []
            for text in selected:
                kind, name = text.split(' ', 1)
                name = name.strip()
                if kind == '[波段]':
                    arr = self.main_window.rs_data.require_band(name)
                else:
                    layer = self.main_window.layer_tree.get_layer(name)
                    if layer is None or layer.data is None:
                        raise ValueError(f"图层 {name} 不存在或为空")
                    arr = layer.data
                if arr.shape != (h, w):
                    raise ValueError(f"图层 {name} 尺寸 {arr.shape} 与当前遥感数据 {(h, w)} 不一致")
                stack.append(arr.astype(np.float32))

            feature_stack = np.stack(stack, axis=-1)
        except Exception as e:
            logger.exception("准备预测特征失败")
            QMessageBox.critical(self.main_window, "准备预测特征失败", str(e))
            return

        model = self.main_window.ml_result['model']
        self.main_window._run_in_worker(
            prospectivity_map, self._on_predict_map_done, "正在生成成矿有利度图...",
            model, feature_stack)

    def _on_predict_map_done(self, pmap):
        name = "成矿有利度图"
        self.main_window._add_layer(name, 'index', pmap)
        self.main_window.canvas.display_index(pmap, title=name)
        logger.info("生成预测图完成")
