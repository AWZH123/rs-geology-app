# -*- coding: utf-8 -*-
"""
成矿预测业务控制器

- 支持 9 种主流分类模型
- 支持特征缩放、SMOTE、空间交叉验证
- 支持 Grid/Random/Optuna 超参数搜索
- 支持 ROC/PR/混淆矩阵/特征重要性可视化
"""

import logging
from typing import Any, Optional, Tuple

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox, QDialog, QVBoxLayout, QPushButton, QFileDialog

from ...core.ml.prospectivity import train_prospectivity, prospectivity_map
from ...core.ml.tuning import tune_prospectivity
from ...core.ml.evaluation import make_evaluation_figure
from ...core.ml.io_model import save_model

logger = logging.getLogger('rs_geology')


def _get_model_and_scaler(result: dict) -> Tuple[Optional[Any], Optional[Any]]:
    """
    从训练或调参结果中统一提取最终分类模型和 scaler。
    调参返回的是 sklearn Pipeline，需要拆开。
    """
    model = result.get('model')
    scaler = result.get('scaler')

    if hasattr(model, 'named_steps'):
        # Pipeline
        final_model = model.named_steps.get('model', model.steps[-1][1])
        pipeline_scaler = model.named_steps.get('scaler')
        return final_model, pipeline_scaler or scaler

    return model, scaler


class MLController:
    def __init__(self, main_window):
        self.main_window = main_window

    def _collect_data(self):
        """收集 GUI 上的特征、标签、坐标列。"""
        mw = self.main_window
        features = [item.text() for item in mw.combo_ml_features.selectedItems()]
        label = mw.combo_ml_label.currentText()
        coords_text = mw.combo_ml_coords.currentText().strip()
        coords_cols = None
        if coords_text:
            coords_cols = [c.strip() for c in coords_text.split(',') if c.strip()]
            # 简单校验列是否存在
            coords_cols = [c for c in coords_cols if c in mw.geochem_df.columns]
            if not coords_cols:
                coords_cols = None
        return features, label, coords_cols

    def _validate_input(self, features, label):
        """校验输入是否合法。"""
        mw = self.main_window
        if mw.geochem_df is None:
            QMessageBox.information(mw, "提示", "请先加载地球化学数据")
            return False
        if not features or not label:
            QMessageBox.information(mw, "提示", "请选择特征列和标签列")
            return False
        if label in features:
            QMessageBox.information(mw, "提示", "标签列不能同时作为特征列")
            return False
        return True

    def train_ml(self):
        """使用当前面板参数训练模型。"""
        mw = self.main_window
        features, label, coords_cols = self._collect_data()
        if not self._validate_input(features, label):
            return

        model_key = mw.ml_params_widget.current_model_key()
        model_params = mw.ml_params_widget.get_params()
        tuning_config = mw.ml_tuning_widget.get_config()

        self._pending_ml_params = {
            'df': mw.geochem_df,
            'feature_cols': features,
            'label_col': label,
            'model_key': model_key,
            'model_params': model_params,
            'coords_cols': coords_cols,
            'scaler': tuning_config['scaler'],
        }

        mw._run_in_worker(
            train_prospectivity, self._on_train_ml_done,
            f"正在训练 {model_key} 模型...",
            mw.geochem_df,
            feature_cols=features,
            label_col=label,
            model_key=model_key,
            model_params=model_params,
            coords_cols=coords_cols,
            scaler=tuning_config['scaler'],
        )

    def _on_train_ml_done(self, result):
        self.main_window.ml_result = result
        params = self._pending_ml_params
        self.main_window._ml_feature_cols = params['feature_cols']
        metrics = result['metrics']

        lines = [
            f"模型: {result.get('model_name', params['model_key'])}",
            f"训练特征: {params['feature_cols']}",
            f"Accuracy:  {metrics['accuracy']:.3f}",
            f"Precision: {metrics['precision']:.3f}",
            f"Recall:    {metrics['recall']:.3f}",
            f"F1:        {metrics['f1']:.3f}",
            f"ROC-AUC:   {metrics.get('roc_auc', float('nan')):.3f}",
            f"PR-AUC:    {metrics.get('pr_auc', float('nan')):.3f}",
            f"特征重要性: {result.get('feature_importance', {})}",
        ]
        self.main_window.ml_text.setText('\n'.join(lines))
        logger.info(f"ML 训练完成: {result.get('model_name', params['model_key'])}")
        self.refresh_raster_features()

    def tune_ml(self):
        """执行超参数搜索，搜索完成后把最佳参数写回面板。"""
        mw = self.main_window
        features, label, coords_cols = self._collect_data()
        if not self._validate_input(features, label):
            return

        model_key = mw.ml_params_widget.current_model_key()
        tuning_config = mw.ml_tuning_widget.get_config()

        self._pending_tune_params = {
            'df': mw.geochem_df,
            'feature_cols': features,
            'label_col': label,
            'model_key': model_key,
            'coords_cols': coords_cols,
        }

        msg = f"正在用 {tuning_config['strategy']} 搜索 {model_key} 超参数..."
        mw._run_in_worker(
            tune_prospectivity, self._on_tune_ml_done, msg,
            mw.geochem_df,
            feature_cols=features,
            label_col=label,
            model_key=model_key,
            strategy=tuning_config['strategy'],
            n_iter=tuning_config['n_iter'],
            cv=tuning_config['cv'],
            scoring=tuning_config['scoring'],
            use_smote=tuning_config['use_smote'],
            scaler=tuning_config['scaler'],
            coords_cols=coords_cols,
            spatial_cv=tuning_config['spatial_cv'],
            timeout=tuning_config['timeout'],
        )

    def _on_tune_ml_done(self, result):
        mw = self.main_window
        best_params = result['best_params']
        strategy = result['strategy']
        score = result['best_score']

        # 把最佳参数写回面板
        mw.ml_params_widget.set_params(best_params)

        text = mw.ml_text.toPlainText()
        tune_info = (
            f"\n\n--- 超参数搜索 ({strategy}) ---\n"
            f"最佳 CV 分数: {score:.4f}\n"
            f"最佳参数: {best_params}"
        )
        mw.ml_text.setText(text + tune_info)
        logger.info(f"超参数搜索完成 ({strategy}): 最佳分数={score:.4f}, 参数={best_params}")

        # 询问是否用最佳参数立即训练
        reply = QMessageBox.question(
            mw, "超参数搜索完成",
            f"最佳 {strategy} 分数: {score:.4f}\n是否立即用最佳参数训练模型？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.train_ml()

    def eval_ml(self):
        """显示 ROC/PR/混淆矩阵/特征重要性综合评估图。"""
        mw = self.main_window
        if mw.ml_result is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return

        try:
            fig = make_evaluation_figure(mw.ml_result, include_learning_curve=False)
            self._show_figure_dialog(fig, title="模型评估")
        except Exception as e:
            logger.exception("生成评估图失败")
            QMessageBox.critical(mw, "生成评估图失败", str(e))

    def _show_figure_dialog(self, fig, title: str = "图表"):
        """用弹窗显示 matplotlib Figure。"""
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

        dialog = QDialog(self.main_window)
        dialog.setWindowTitle(title)
        dialog.resize(900, 700)
        layout = QVBoxLayout(dialog)

        canvas = FigureCanvas(fig)
        toolbar = NavigationToolbar(canvas, dialog)
        layout.addWidget(toolbar)
        layout.addWidget(canvas)

        btn_save = QPushButton("保存图片")
        btn_save.clicked.connect(lambda: self._save_figure(fig))
        layout.addWidget(btn_save)

        dialog.exec_()

    def _save_figure(self, fig):
        path, _ = QFileDialog.getSaveFileName(
            self.main_window, "保存图片", "evaluation.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"
        )
        if path:
            fig.savefig(path, dpi=300, bbox_inches='tight')
            logger.info(f"评估图已保存: {path}")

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
        """生成成矿有利度图。"""
        mw = self.main_window
        if mw.ml_result is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        if mw.rs_data is None:
            QMessageBox.information(mw, "提示", "请先加载遥感数据")
            return
        if not hasattr(mw, '_ml_feature_cols') or not mw._ml_feature_cols:
            QMessageBox.information(mw, "提示", "未记录训练特征")
            return

        selected = [item.text() for item in mw.combo_raster_features.selectedItems()]
        if not selected:
            QMessageBox.information(mw, "提示", "请在“栅格特征”中选择至少一个图层")
            return

        expected = len(mw._ml_feature_cols)
        if len(selected) != expected:
            QMessageBox.information(
                mw, "提示",
                f"训练特征数量为 {expected}，但选择了 {len(selected)} 个栅格图层，请保持数量一致。")
            return

        try:
            h, w = mw.rs_data.shape
            stack = []
            for text in selected:
                kind, name = text.split(' ', 1)
                name = name.strip()
                if kind == '[波段]':
                    arr = mw.rs_data.require_band(name)
                else:
                    layer = mw.layer_tree.get_layer(name)
                    if layer is None or layer.data is None:
                        raise ValueError(f"图层 {name} 不存在或为空")
                    arr = layer.data
                if arr.shape != (h, w):
                    raise ValueError(f"图层 {name} 尺寸 {arr.shape} 与当前遥感数据 {(h, w)} 不一致")
                stack.append(arr.astype(np.float32))

            feature_stack = np.stack(stack, axis=-1)
        except Exception as e:
            logger.exception("准备预测特征失败")
            QMessageBox.critical(mw, "准备预测特征失败", str(e))
            return

        model, scaler = _get_model_and_scaler(mw.ml_result)
        if model is None:
            QMessageBox.critical(mw, "错误", "无法从训练结果中提取模型")
            return

        mw._run_in_worker(
            prospectivity_map, self._on_predict_map_done,
            "正在生成成矿有利度图...",
            model, feature_stack, scaler=scaler)

    def _on_predict_map_done(self, pmap):
        name = "成矿有利度图"
        self.main_window._add_layer(name, 'index', pmap)
        self.main_window.canvas.display_index(pmap, title=name)
        logger.info("生成预测图完成")

    def save_current_model(self):
        """保存当前训练好的模型。"""
        mw = self.main_window
        if mw.ml_result is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        path, _ = QFileDialog.getSaveFileName(
            mw, "保存模型", "model.joblib", "Joblib (*.joblib)"
        )
        if path:
            model, scaler = _get_model_and_scaler(mw.ml_result)
            metadata = {
                'model_name': mw.ml_result.get('model_name'),
                'model_key': mw.ml_result.get('model_key'),
                'feature_cols': mw.ml_result.get('feature_cols'),
                'scaler': scaler is not None,
            }
            save_model(model, path, metadata=metadata)
            QMessageBox.information(mw, "保存成功", f"模型已保存到:\n{path}")
