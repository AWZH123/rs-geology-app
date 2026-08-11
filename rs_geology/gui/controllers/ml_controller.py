# -*- coding: utf-8 -*-
"""
成矿预测业务控制器

- 支持 9 种主流分类模型
- 支持特征缩放、SMOTE、空间交叉验证
- 支持 Grid/Random/Optuna 超参数搜索
- 支持 ROC/PR/混淆矩阵/特征重要性可视化
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMessageBox, QDialog, QVBoxLayout, QPushButton, QFileDialog

from ...core.ml.prospectivity import train_prospectivity, prospectivity_map
from ...core.ml.tuning import tune_prospectivity
from ...core.ml.evaluation import make_evaluation_figure
from ...core.ml.io_model import save_model
from ...core.ml.cv import run_spatial_cv
from ...core.ml.ensemble import (
    calibrate_classifier, permutation_sensitivity,
    plot_calibration, plot_sensitivity,
)
from ...core.ml.trinity import (
    trinity_roles_default, weighted_trinity_map, plot_trinity,
)
from ...core.ml.volume import (
    make_volume_grid, build_volume_stack, volume_predict_map,
    volume_max_projection, plot_volume_slices, plot_depth_profile,
)
from ...core.geophysics.potential import (
    vertical_derivative, upward_continue, downward_continue,
    reduce_to_pole, tilt_derivative, plot_potential,
)
from ...core.gis.overlay import (
    overlay as gis_overlay, clip as gis_clip,
    exclusivity_table, lithology_mineral_relation, plot_overlay,
)
from ...core.persistence.project import (
    default_project_config, save_project, load_project, update_config,
)
from ...core.ml.targeting import (
    extract_targets, rank_targets, plot_targets,
)
from ...core.ml.sampling import (
    sample_negative_points, geo_coords_to_pixels, sampling_summary, plot_sampling,
)
from ...core.ml.independent_validation import (
    bootstrap_auc, spatial_block_auc, omission_analysis, plot_independent_validation,
)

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
        """刷新可用于预测图的栅格图层列表（波段 / 派生图层 / 地质证据层）。"""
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
        # 最后列出地质证据层（岩性/断裂距离/密度/接触带等）
        for name in (getattr(self.main_window, 'evidence_layers', None) or {}):
            display_name = f"[证据] {name}"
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
                elif kind == '[证据]':
                    arr = (getattr(mw, 'evidence_layers', None) or {}).get(name)
                    if arr is None:
                        raise ValueError(f"证据层 {name} 不存在")
                    if arr.shape != (h, w):
                        raise ValueError(
                            f"证据层 {name} 网格 {arr.shape} 与影像 {(h, w)} 不一致。\n"
                            f"请先加载遥感影像再生成证据层（会自动对齐影像网格），"
                            f"或删除已有统一网格后重建。")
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

    # ------------------------------------------------- 已知矿点 / 知识驱动集成 / 解释
    def load_deposits(self):
        """加载已知矿点（GeoJSON/CSV 点），栅格化为与证据网格对齐的二值掩膜。"""
        mw = self.main_window
        path, _ = QFileDialog.getOpenFileName(
            mw, "加载已知矿点", "",
            "GeoJSON (*.geojson *.json);;CSV (*.csv);;所有文件 (*)")
        if not path:
            return
        try:
            from ...core.ml.integration import read_deposit_points, rasterize_points_to_mask
            coords = read_deposit_points(path)
        except Exception as e:
            logger.exception("读取矿点失败")
            QMessageBox.critical(mw, "读取失败", str(e))
            return

        grid = getattr(mw, 'evidence_grid', None)
        if grid is None:
            QMessageBox.warning(mw, "无统一网格",
                "请先生成证据层（会建立统一网格），再加载已知矿点以便对齐。")
            return
        try:
            mask = rasterize_points_to_mask(coords, grid)
        except Exception as e:
            logger.exception("栅格化矿点失败")
            QMessageBox.critical(mw, "栅格化失败", str(e))
            return
        mw.deposit_mask = mask
        mw.deposit_points = coords
        mw.deposit_grid = grid
        QMessageBox.information(mw, "已加载已知矿点",
            f"共 {len(coords)} 个矿点，栅格化为 {int(mask.sum())} 个像元的验证掩膜。")

    def open_integration(self):
        """打开 WofE / AHP / Fuzzy 知识驱动集成对话框。"""
        from ..widgets.prospectivity_integration_dialog import ProspectivityIntegrationDialog
        dlg = ProspectivityIntegrationDialog(self.main_window, parent=self.main_window)
        dlg.exec_()

    def validate_known_deposits(self):
        """用已知矿点验证最新生成的有利度图（ROC/AUC + 成功率曲线）。"""
        mw = self.main_window
        if getattr(mw, 'deposit_mask', None) is None:
            QMessageBox.warning(mw, "缺少已知矿点",
                "请先点击「加载已知矿点」再验证。")
            return
        target = getattr(mw, 'last_prospectivity', None)
        if target is None:
            QMessageBox.warning(mw, "缺少预测图",
                "请先训练 ML 预测图或运行知识驱动集成（WofE/AHP/模糊）生成有利度图。")
            return
        prob, name, method = target
        try:
            from ...core.ml.known_deposit_eval import (
                validate_prospectivity, plot_known_deposit_validation)
            import numpy as np
            nodata = ~np.isfinite(np.asarray(prob, dtype=np.float64))
            result = validate_prospectivity(prob, mw.deposit_mask, nodata_mask=nodata)
            mw.last_validation = result
            fig = plot_known_deposit_validation(result, title=f"{name} vs 已知矿点")
        except Exception as e:
            logger.exception("已知矿点验证失败")
            QMessageBox.critical(mw, "验证失败", str(e))
            return
        self._show_figure_dialog(fig, title="已知矿点验证")
        lines = [
            f"预测图: {name}", f"方法: {method}",
            f"已知矿点: {result['n_deposits']} 个",
            f"ROC-AUC:        {result['roc_auc']:.3f}",
            f"成功率曲线 AUC:  {result['success_rate_auc']:.3f}",
            f"捕捉 50% 矿点所需面积: {result['area_for_50pct_deposits'] * 100:.1f}%",
            f"捕捉 90% 矿点所需面积: {result['area_for_90pct_deposits'] * 100:.1f}%",
        ]
        mw.ml_text.setText('\n'.join(lines))
        logger.info(f"已知矿点验证 {name}: ROC-AUC={result['roc_auc']:.3f}")

    def run_spatial_cv(self):
        """运行 KMeans 空间交叉验证，对比空间 CV 与随机 CV 的 ROC-AUC（量化空间自相关泄漏）。"""
        mw = self.main_window
        features, label, coords_cols = self._collect_data()
        if not self._validate_input(features, label):
            return
        if not coords_cols:
            QMessageBox.information(mw, "提示",
                "空间交叉验证需要坐标列（经纬度/坐标）。请在「坐标列」下拉中选择坐标列。")
            return
        model_key = mw.ml_params_widget.current_model_key()
        tuning_config = mw.ml_tuning_widget.get_config()
        mw._run_in_worker(
            run_spatial_cv, self._on_spatial_cv_done,
            "正在运行 KMeans 空间交叉验证...",
            mw.geochem_df,
            feature_cols=features, label_col=label, model_key=model_key,
            coords_cols=coords_cols, cv=tuning_config.get('cv', 5),
            scoring='roc_auc', use_smote=tuning_config.get('use_smote', False),
            scaler=tuning_config.get('scaler'), random_state=42, n_jobs=1)

    def _on_spatial_cv_done(self, result):
        mw = self.main_window
        mw.last_spatial_cv = result
        try:
            from ...core.ml.cv import plot_spatial_cv
            fig = plot_spatial_cv(result)
            self._show_figure_dialog(fig, title="空间交叉验证")
        except Exception as e:
            logger.exception("绘制空间CV图失败")
        s, r = result['spatial'], result['random']
        leaked = result['leakage_ratio'] > 1.05
        lines = [
            "KMeans 空间交叉验证",
            f"模型: {result['model_key']}   折数: {result['cv']}",
            f"空间 CV AUC: {s['mean']:.3f} ± {s['std']:.3f}",
            f"随机 CV AUC: {r['mean']:.3f} ± {r['std']:.3f}",
            f"泄漏比 (随机/空间): {result['leakage_ratio']:.3f}",
            "结论: " + ("随机划分显著高估性能（存在空间自相关泄漏），"
                       "应以空间 CV 为准" if leaked else "空间与随机划分差异不大"),
        ]
        mw.ml_text.setText('\n'.join(lines))
        logger.info(f"空间交叉验证完成: 空间AUC={s['mean']:.3f}, 随机AUC={r['mean']:.3f}")

    def explain_shap(self):
        """SHAP 解释（优先用 shap 库；缺失时回退到排列重要性）。"""
        mw = self.main_window
        if mw.ml_result is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        result = mw.ml_result
        if result.get('X_train') is None or result.get('feature_cols') is None:
            QMessageBox.warning(mw, "数据缺失", "训练结果中缺少 X_train/feature_cols，无法解释。")
            return
        self._pending_shap = result
        mw._run_in_worker(self._shap_worker, self._on_shap_done,
                          "计算 SHAP / 特征重要性...", result)

    @staticmethod
    def _shap_worker(result: dict):
        import numpy as np
        model, _ = _get_model_and_scaler(result)
        X_train = np.asarray(result['X_train'], dtype=np.float64)
        X_test = np.asarray(result['X_test'], dtype=np.float64)
        feature_cols = result['feature_cols']
        try:
            import shap  # 优先使用 SHAP
            from ...core.ml.explain import shap_explain
            shap_result = shap_explain(model, X_train, X_test, feature_cols,
                                       background_samples=100)
            shap_result['explainer'] = 'shap'
            return shap_result
        except ImportError:
            # 回退：排列重要性（纯 sklearn）
            from sklearn.inspection import permutation_importance
            y = result.get('y_test')
            base = model
            if hasattr(model, 'predict'):
                scorer = None
            pi = permutation_importance(model, X_test, y, n_repeats=10,
                                        random_state=42, n_jobs=-1)
            imp = {c: float(v) for c, v in zip(feature_cols, pi.importances_mean)}
            imp = dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))
            return {'explainer': 'permutation', 'feature_importance': imp,
                    'feature_cols': feature_cols}

    def _on_shap_done(self, shap_result: dict):
        mw = self.main_window
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from ...core.ml.evaluation import _set_chinese_font
            _set_chinese_font()
            fig, ax = plt.subplots(figsize=(7, 5))
            fi = shap_result.get('feature_importance', {})
            if shap_result.get('explainer') == 'shap' and 'values' in shap_result:
                # 用 SHAP 均值绝对值作图
                import numpy as np
                vals = np.abs(np.asarray(shap_result['values'])).mean(axis=0)
                fi = {c: float(v) for c, v in zip(shap_result['feature_cols'], vals)}
                fi = dict(sorted(fi.items(), key=lambda kv: kv[1], reverse=True))
            names = list(fi.keys())[:15][::-1]
            vals = [fi[n] for n in names]
            ax.barh(names, vals, color='steelblue')
            ax.set_xlabel('重要性')
            ax.set_title('SHAP 重要性' if shap_result.get('explainer') == 'shap'
                         else '排列重要性（SHAP 未安装，已回退）')
            ax.grid(True, axis='x', alpha=0.3)
            fig.tight_layout()
            self._show_figure_dialog(fig, title="特征解释")
        except Exception as e:
            logger.exception("SHAP 绘图失败")
            QMessageBox.critical(mw, "绘图失败", str(e))
            return
        # 文本摘要
        fi = shap_result.get('feature_importance', {})
        top = list(fi.items())[:10]
        mw.ml_text.setText(
            f"解释方法: {shap_result.get('explainer')}\n"
            f"Top 特征:\n" + "\n".join(f"  {k}: {v:.4f}" for k, v in top))

    def explain_pdp(self):
        """部分依赖图（PDP）：选择特征后展示该特征对有利度的边际效应。"""
        mw = self.main_window
        if mw.ml_result is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        result = mw.ml_result
        feature_cols = result.get('feature_cols') or []
        if not feature_cols:
            QMessageBox.warning(mw, "数据缺失", "训练结果中缺少 feature_cols。")
            return
        from PyQt5.QtWidgets import QInputDialog
        feat, ok = QInputDialog.getItem(mw, "选择特征",
                                       "绘制哪个特征的部分依赖图？", feature_cols, 0, False)
        if not ok or not feat:
            return
        self._pending_pdp = (result, feat)
        mw._run_in_worker(self._pdp_worker, self._on_pdp_done,
                          f"计算 PDP ({feat})...", result, feat)

    @staticmethod
    def _pdp_worker(result: dict, feature_name: str):
        import numpy as np
        X = np.asarray(result['X_train'], dtype=np.float64)
        from ...core.ml.explain import partial_dependence
        grid, pdp = partial_dependence(result['model'], X, result['feature_cols'],
                                       feature_name, n_grid=50)
        return {'feature': feature_name, 'grid': grid, 'pdp': pdp}

    def _on_pdp_done(self, pdp_result: dict):
        mw = self.main_window
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from ...core.ml.evaluation import _set_chinese_font
            _set_chinese_font()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(pdp_result['grid'], pdp_result['pdp'], lw=2, color='darkorange')
            ax.set_xlabel(pdp_result['feature'])
            ax.set_ylabel('部分依赖（有利度边际效应）')
            ax.set_title(f"部分依赖图 - {pdp_result['feature']}")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            self._show_figure_dialog(fig, title="部分依赖图")
        except Exception as e:
            logger.exception("PDP 绘图失败")
            QMessageBox.critical(mw, "绘图失败", str(e))

    # ---- 综合预测报告（阶段1收尾） ----
    def generate_report(self):
        """收集当前会话的预测/验证/解释产物，生成自包含 HTML 报告。"""
        mw = self.main_window
        has_prosp = getattr(mw, 'last_prospectivity', None) is not None
        has_ml = getattr(mw, 'ml_result', None) is not None
        if not has_prosp and not has_ml:
            QMessageBox.information(mw, "提示",
                "请先生成有利度图（ML 预测图或知识驱动集成）后再生成报告")
            return
        try:
            meta = self._collect_report_meta()
        except Exception as e:
            logger.exception("收集报告数据失败")
            QMessageBox.critical(mw, "生成报告失败", str(e))
            return
        from ...core.reporting.report import build_prospectivity_report
        html = build_prospectivity_report(meta)
        from ..widgets.report_dialog import ReportPreviewDialog
        dlg = ReportPreviewDialog(html, parent=mw)
        dlg.exec_()

    def _collect_report_meta(self) -> dict:
        mw = self.main_window
        from ...core.mapping.cartography import make_prospectivity_map
        from ...core.reporting.report import fig_to_base64_png
        from ...core.ml.known_deposit_eval import plot_known_deposit_validation

        meta = {}
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        deposit_points = getattr(mw, 'deposit_points', None)

        lp = getattr(mw, 'last_prospectivity', None)
        if lp is not None:
            prob, name, method = lp
            fig = make_prospectivity_map(prob, grid=grid, title=name,
                                         deposit_points=deposit_points)
            meta['prospectivity_png'] = fig_to_base64_png(fig)
            meta['method'] = method

        val = getattr(mw, 'last_validation', None)
        if val is not None:
            fig = plot_known_deposit_validation(val, title='已知矿点验证')
            meta['validation_png'] = fig_to_base64_png(fig)
            meta['roc_auc'] = val.get('roc_auc')
            meta['success_rate_auc'] = val.get('success_rate_auc')
            meta['area_50'] = val.get('area_for_50pct_deposits')
            meta['area_90'] = val.get('area_for_90pct_deposits')
            meta['deposit_n'] = val.get('n_deposits')

        scv = getattr(mw, 'last_spatial_cv', None)
        if scv is not None:
            from ...core.ml.cv import plot_spatial_cv
            meta['spatial_cv_png'] = fig_to_base64_png(plot_spatial_cv(scv))
            meta['spatial_cv_mean'] = scv['spatial']['mean']
            meta['spatial_cv_std'] = scv['spatial']['std']
            meta['random_cv_mean'] = scv['random']['mean']
            meta['random_cv_std'] = scv['random']['std']
            meta['cv_folds'] = scv['cv']
            meta['leakage_ratio'] = scv['leakage_ratio']

        tri = getattr(mw, 'last_trinity', None)
        if tri is not None:
            meta['trinity_png'] = fig_to_base64_png(tri['figure'])
            meta['trinity_n_layers'] = tri['n_layers']
            meta['trinity_n_body'] = tri['n_body']
            meta['trinity_n_plane'] = tri['n_plane']
            meta['trinity_n_marker'] = tri['n_marker']

        mlr = getattr(mw, 'ml_result', None)
        if mlr is not None:
            meta['feature_importance'] = mlr.get('feature_importance') or {}
            fig = self._make_importance_figure(mlr)
            if fig is not None:
                meta['shap_png'] = fig_to_base64_png(fig)

        cal = getattr(mw, 'last_calibration', None)
        if cal is not None:
            from ...core.ml.ensemble import plot_calibration
            meta['calibration_png'] = fig_to_base64_png(plot_calibration(cal))
            meta['cal_brier_raw'] = cal['brier_raw']
            meta['cal_brier_cal'] = cal['brier_cal']
            meta['cal_method'] = cal['method']
        sens = getattr(mw, 'last_sensitivity', None)
        if sens is not None:
            from ...core.ml.ensemble import plot_sensitivity
            meta['sensitivity_png'] = fig_to_base64_png(plot_sensitivity(sens))
            meta['sensitivity_dict'] = sens['sensitivity']

        tgs = getattr(mw, 'last_targets', None)
        if tgs:
            meta['targets_rows'] = tgs
            meta['targets_png'] = fig_to_base64_png(getattr(mw, 'last_targets_fig', None))

        # 论文级成图：有利度主图 + 靶区编号 + 概率直方图（需同时具备有利度与靶区）
        lp = getattr(mw, 'last_prospectivity', None)
        if lp is not None and tgs:
            from ...core.mapping.cartography import make_publication_prospectivity
            prob, name, method = lp
            grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
            dp = getattr(mw, 'deposit_points', None)
            try:
                pub_fig = make_publication_prospectivity(
                    prob, grid=grid, title=f'{name}（{method}）',
                    deposit_points=dp, targets=tgs)
                meta['publication_png'] = fig_to_base64_png(pub_fig)
            except Exception as e:
                logger.warning(f'论文级成图生成失败: {e}')

        ns = getattr(mw, 'negative_sample_info', None)
        if ns is not None:
            meta['neg_sample_info'] = ns
            meta['neg_sample_png'] = fig_to_base64_png(
                getattr(mw, 'last_neg_sample_fig', None))

        iv = getattr(mw, 'last_independent_validation', None)
        if iv is not None:
            meta['indep_info'] = iv
            meta['indep_png'] = fig_to_base64_png(
                getattr(mw, 'last_independent_validation_fig', None))

        vol = getattr(mw, 'last_volume', None)
        if vol is not None:
            meta['volume_png'] = fig_to_base64_png(
                vol.get('figure', None) or getattr(mw, 'last_volume_fig', None))
            mp = vol.get('max_proj')
            dvals = vol.get('depth_values', [])
            meta['volume_info'] = {
                'n_layers': len(dvals),
                'depth_top': dvals[0] if len(dvals) else None,
                'depth_bottom': dvals[-1] if len(dvals) else None,
                'max_min': float(np.nanmin(mp)) if mp is not None else None,
                'max_max': float(np.nanmax(mp)) if mp is not None else None,
            }

        meta['study_area'] = getattr(mw, 'study_area', None) or '研究区'
        meta['notes'] = (getattr(mw, 'report_notes', None)
                         or '本报告由 rs_geology 自动生成，图件与指标基于当前会话的预测与验证结果。')
        return meta

    # ---- 三位一体证据组织（课题/论文门槛） ----
    def build_trinity_map(self):
        """按叶天竺「三位一体」框架把证据层归类为地质体/结构面/标志并综合。"""
        mw = self.main_window
        layers = getattr(mw, 'evidence_layers', None) or {}
        if not layers:
            QMessageBox.information(mw, '提示', '尚未生成证据层，无法组织三位一体')
            return
        roles = getattr(mw, 'trinity_roles', None)
        if not roles:
            roles = trinity_roles_default(list(layers.keys()))
            mw.trinity_roles = roles
        catw = getattr(mw, 'trinity_category_weights', None)
        res = weighted_trinity_map(layers, roles, category_weights=catw)
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        deposit_points = getattr(mw, 'deposit_points', None)
        fig = plot_trinity(res, grid=grid, deposit_points=deposit_points)
        self.main_window._add_layer('三位一体综合有利度图', 'index', res['trinity_map'])
        self.main_window.canvas.display_index(res['trinity_map'], title='三位一体综合有利度图')
        mw.last_trinity = {
            'trinity_map': res['trinity_map'],
            'figure': fig,
            'n_layers': res['info']['n_layers'],
            'n_body': res['info']['n_body'],
            'n_plane': res['info']['n_plane'],
            'n_marker': res['info']['n_marker'],
        }
        mw.ml_text.setText(
            '三位一体证据组织完成\n'
            f"证据层 {res['info']['n_layers']} 个：地质体 {res['info']['n_body']} / "
            f"结构面 {res['info']['n_plane']} / 标志 {res['info']['n_marker']}")
        logger.info("三位一体综合有利度图已生成")

    # ---- 找矿靶区圈定与排序（课题/论文门槛） ----
    def run_targeting(self, threshold: float = 0.70, min_area_px: int = 10,
                      method: str = 'mean_prob'):
        """从有利度图提取并排序找矿靶区，输出靶区表与分布图。"""
        mw = self.main_window
        lp = getattr(mw, 'last_prospectivity', None)
        if lp is None:
            QMessageBox.information(mw, '提示',
                '尚未生成有利度图（请先训练预测图或知识驱动集成）')
            return None
        prob = np.asarray(lp[0], dtype=np.float64)
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)

        from scipy.ndimage import label as _label, generate_binary_structure
        valid = ~np.isnan(prob)
        mask = (prob >= threshold) & valid
        structure = generate_binary_structure(2, 2)
        labels, _ = _label(mask, structure=structure)

        targets = extract_targets(prob, grid=grid, threshold=threshold,
                                  min_area_px=min_area_px, connectivity=2)
        targets = rank_targets(targets, method=method)

        dist = np.zeros_like(prob, dtype=np.float32)
        for t in targets:
            dist[labels == t['id']] = t.get('rank', t['id'])
        self.main_window._add_layer('找矿靶区分布图', 'index', dist)
        self.main_window.canvas.display_index(dist, title='找矿靶区分布图')

        deposit_points = getattr(mw, 'deposit_points', None)
        fig = plot_targets(prob, targets, grid=grid, deposit_points=deposit_points,
                          threshold=threshold)
        mw.last_targets = targets
        mw.last_targets_fig = fig

        if targets:
            top = targets[0]
            text = (f"找矿靶区圈定完成（阈值={threshold}）\n"
                    f"提取靶区 {len(targets)} 个（最小面积 {min_area_px} 像元）\n"
                    f"排序方式：{method}\n"
                    f"最优靶区：排名 {top['rank']}，中心({top['cx']:.4f}, {top['cy']:.4f})，"
                    f"均值概率 {top['mean_prob']:.3f}")
        else:
            text = (f"未提取到满足阈值={threshold}、最小面积={min_area_px} 的靶区，"
                    f"请降低阈值或最小面积。")
        mw.ml_text.setText(text)
        logger.info(f"靶区圈定完成: {len(targets)} 个")
        return targets

    # ---- 负样本科学采样（课题/论文门槛） ----
    def run_negative_sampling(self, strategy: str = 'background',
                               n_neg: Optional[int] = None,
                               exclude_radius: float = 3.0,
                               decluster_k: Optional[int] = None):
        """为矿产预测生成科学的负样本（避免标签泄漏与空间自相关）。"""
        mw = self.main_window
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        pos_px = None
        dp = getattr(mw, 'deposit_points', None)
        if dp is not None and grid is not None:
            pos_px = geo_coords_to_pixels(np.asarray(dp, dtype=float), grid)
        elif getattr(mw, 'geochem_df', None) is not None:
            df = mw.geochem_df
            label = getattr(mw, 'neg_sample_label', None)
            coords = getattr(mw, 'neg_sample_coords', None)
            if label in df.columns and coords and all(c in df.columns for c in coords):
                pos = df[df[label] == 1][list(coords)].values
                if len(pos) and grid is not None:
                    pos_px = geo_coords_to_pixels(pos, grid)
                elif len(pos):
                    pos_px = pos
        if pos_px is None or len(np.atleast_2d(pos_px)) == 0:
            QMessageBox.information(mw, '提示',
                '请先加载已知矿点（或带标签的地球化学数据）与统一网格，再采样负样本')
            return
        pos_px = np.atleast_2d(np.asarray(pos_px, dtype=float))
        if n_neg is None:
            n_neg = max(20, 3 * len(pos_px))
        low_ev = None
        if strategy == 'geological_disadvantage':
            tri = getattr(mw, 'last_trinity', None)
            if tri is not None and tri.get('trinity_map') is not None:
                low_ev = 1.0 - np.asarray(tri['trinity_map'], dtype=float)
        neg = sample_negative_points(pos_px, grid.shape, n_neg, strategy=strategy,
                                     exclude_radius=exclude_radius,
                                     decluster_k=decluster_k, low_evidence_map=low_ev)
        mw.negative_points = neg
        info = sampling_summary(pos_px, neg, grid.shape)
        info['strategy'] = strategy
        mw.negative_sample_info = info
        fig = plot_sampling(pos_px, neg, grid.shape, low_evidence_map=low_ev,
                            title=f'负样本采样（{strategy}）')
        mw.last_neg_sample_fig = fig
        self._show_figure_dialog(fig, title=f'负样本采样（{strategy}）')
        mw.ml_text.setText(
            f"负样本采样完成：策略={strategy}\n"
            f"正样本 {info['n_pos']} 个，负样本 {info['n_neg']} 个\n"
            f"负样本到正样本最近距离均值：{info['neg_mean_dist_to_pos']:.2f} 像元\n"
            f"负样本平均最近邻距离：{info['neg_mean_nearest_neighbour']:.2f} 像元")
        logger.info(f"负样本采样完成: {info['n_neg']} 个 ({strategy})")

    # ---- 独立时空验证（课题/论文门槛） ----
    def run_independent_validation(self):
        """给出带置信区间的 AUC、空间分块独立 AUC、与漏报分析。"""
        mw = self.main_window
        lp = getattr(mw, 'last_prospectivity', None)
        if lp is None:
            QMessageBox.information(mw, '提示',
                '尚未生成有利度图（请先训练预测图或知识驱动集成）')
            return
        deposit_mask = getattr(mw, 'deposit_mask', None)
        if deposit_mask is None:
            QMessageBox.information(mw, '提示',
                '请先加载已知矿点（用于独立验证的掩膜）')
            return
        prob = np.asarray(lp[0], dtype=float)
        valid = ~np.isnan(prob)
        y = deposit_mask[valid].astype(int)
        s = prob[valid]
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)

        overall = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float('nan')
        boot = bootstrap_auc(y, s, n_boot=500)
        spatial = spatial_block_auc(prob, deposit_mask, grid=grid, n_blocks=5)
        omission = omission_analysis(prob, deposit_mask)

        result = {
            'overall_auc': overall,
            'bootstrap': boot,
            'spatial_block': spatial,
            'omission': omission,
        }
        mw.last_independent_validation = result
        fig = plot_independent_validation(result)
        mw.last_independent_validation_fig = fig
        self._show_figure_dialog(fig, title='独立时空验证')
        mw.ml_text.setText(
            f"独立时空验证完成\n"
            f"整体 AUC = {overall:.3f}（95% CI {boot['ci_low']:.3f}–{boot['ci_high']:.3f}）\n"
            f"空间分块 AUC = {spatial.get('mean', float('nan')):.3f} "
            f"± {spatial.get('std', float('nan')):.3f}（{spatial.get('n_blocks', 0)} 块）\n"
            f"阈值 0.7 矿点捕获率 = "
            f"{[o['capture_rate'] for o in omission if abs(o['threshold'] - 0.7) < 1e-6] or ['—']}")
        logger.info(f"独立时空验证完成: AUC={overall:.3f}")

    @staticmethod
    def _make_importance_figure(mlr: dict):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from ...core.ml.evaluation import _set_chinese_font
        _set_chinese_font()
        fi = mlr.get('feature_importance') or {}
        if not fi:
            return None
        fig, ax = plt.subplots(figsize=(7, 5))
        names = list(fi.keys())[:15][::-1]
        vals = [fi[n] for n in names]
        ax.barh(names, vals, color='steelblue')
        ax.set_xlabel('重要性')
        ax.set_title('特征重要性')
        ax.grid(True, axis='x', alpha=0.3)
        fig.tight_layout()
        return fig

    # ---- 不确定性量化（阶段2） ----
    def _stack_features(self, selected):
        """由选中的栅格特征构造 (H, W, n_features) 特征栈（与 predict_map 同逻辑）。"""
        mw = self.main_window
        h, w = mw.rs_data.shape
        stack = []
        for text in selected:
            kind, name = text.split(' ', 1)
            name = name.strip()
            if kind == '[波段]':
                arr = mw.rs_data.require_band(name)
            elif kind == '[证据]':
                arr = (getattr(mw, 'evidence_layers', None) or {}).get(name)
                if arr is None:
                    raise ValueError(f"证据层 {name} 不存在")
                if arr.shape != (h, w):
                    raise ValueError(f"证据层 {name} 网格 {arr.shape} 与影像 {(h, w)} 不一致")
            else:
                layer = mw.layer_tree.get_layer(name)
                if layer is None or layer.data is None:
                    raise ValueError(f"图层 {name} 不存在或为空")
                arr = layer.data
            if arr.shape != (h, w):
                raise ValueError(f"图层 {name} 尺寸 {arr.shape} 与当前遥感数据 {(h, w)} 不一致")
            stack.append(arr.astype(np.float32))
        return np.stack(stack, axis=-1)

    def predict_uncertainty(self, method: str = 'ensemble_variance'):
        """生成有利度 + 不确定性两层图（阶段2）。

        method: 'ensemble_variance' / 'quantile'（需随机森林）/ 'gaussian_process'（需训练数据）
        """
        mw = self.main_window
        if getattr(mw, 'ml_result', None) is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        if mw.rs_data is None:
            QMessageBox.information(mw, "提示", "请先加载遥感数据")
            return
        selected = [item.text() for item in mw.combo_raster_features.selectedItems()]
        if not selected:
            QMessageBox.information(mw, "提示", "请在「栅格特征」中选择至少一个图层")
            return
        expected = len(getattr(mw, '_ml_feature_cols', []) or [])
        if expected and len(selected) != expected:
            QMessageBox.information(mw, "提示",
                f"训练特征数量为 {expected}，但选择了 {len(selected)} 个栅格图层，请保持数量一致。")
            return
        try:
            feature_stack = self._stack_features(selected)
        except Exception as e:
            logger.exception("准备不确定性特征失败")
            QMessageBox.critical(mw, "准备特征失败", str(e))
            return

        model, scaler = _get_model_and_scaler(mw.ml_result)
        if model is None:
            QMessageBox.critical(mw, "错误", "无法从训练结果中提取模型")
            return

        from ...core.ml.uncertainty import (
            ensemble_uncertainty_map, quantile_uncertainty_map, bayesian_prospectivity_map)

        if method in ('ensemble_variance', 'quantile'):
            if not hasattr(model, 'estimators_'):
                QMessageBox.warning(mw, "不支持",
                    "集成方差/分位数需要随机森林类模型（含 estimators_）；"
                    "当前模型不支持，请改用「贝叶斯」方法。")
                return
            if method == 'ensemble_variance':
                res = ensemble_uncertainty_map(model, feature_stack, scaler=scaler)
                mean_name, unc_name = '有利度均值图', '不确定性图(集成方差)'
            else:
                res = quantile_uncertainty_map(model, feature_stack, scaler=scaler)
                mean_name, unc_name = '有利度中位图', '不确定性图(分位数区间)'
        else:  # gaussian_process
            mlr = mw.ml_result
            if mlr.get('X_train') is None or mlr.get('y_train') is None:
                QMessageBox.warning(mw, "缺少训练数据",
                    "贝叶斯方法需要训练数据（X_train/y_train），当前结果缺失。")
                return
            try:
                res = bayesian_prospectivity_map(mlr['X_train'], mlr['y_train'],
                                                 feature_stack, scaler=scaler)
            except Exception as e:
                logger.exception("贝叶斯预测失败")
                QMessageBox.critical(mw, "贝叶斯预测失败", str(e))
                return
            mean_name, unc_name = '贝叶斯有利度图', '贝叶斯不确定性图'

        self.main_window._add_layer(mean_name, 'index', res['mean'])
        self.main_window._add_layer(unc_name, 'index', res['uncertainty'])
        self.main_window.canvas.display_index(res['uncertainty'], title=unc_name)
        mw.ml_text.setText(
            f"方法: {res['method']}\n"
            f"有利度图: {mean_name}\n"
            f"不确定性图: {unc_name}\n"
            f"不确定性范围: [{np.nanmin(res['uncertainty']):.3f}, "
            f"{np.nanmax(res['uncertainty']):.3f}]")
        logger.info(f"不确定性量化完成: {res['method']}")

    # ---- 阶段2 创新：三维深部预测（体素） ----
    def run_volume_prediction(self, depth_top: float = -2000, depth_bottom: float = -6000,
                              n_layers: int = 8, resolution: Optional[float] = None):
        """沿深度方向用已训练模型（须含「深度」末特征）预测三维有利度体。"""
        mw = self.main_window
        if getattr(mw, 'ml_result', None) is None:
            QMessageBox.information(mw, '提示', '请先训练模型（ml_result 为空）')
            return
        if mw.rs_data is not None:
            H, W = mw.rs_data.shape
        else:
            grid = getattr(mw, 'evidence_grid', None)
            if grid is None:
                QMessageBox.information(mw, '提示', '请先加载遥感数据或证据层网格')
                return
            H, W = grid.shape

        selected = [item.text() for item in mw.combo_raster_features.selectedItems()]
        try:
            if selected:
                stack2d = self._stack_features(selected)
            else:
                layers = getattr(mw, 'evidence_layers', None) or {}
                if not layers:
                    QMessageBox.information(mw, '提示', '请先选择栅格特征或生成证据层')
                    return
                stack2d = np.stack(
                    [np.asarray(a, dtype=np.float32) for a in layers.values()], axis=-1)
            if stack2d.ndim != 3:
                raise ValueError("特征栈维度非法")
            n = stack2d.shape[-1]
        except Exception as e:
            logger.exception("准备体素特征失败")
            QMessageBox.critical(mw, "准备特征失败", str(e))
            return

        if resolution is None:
            grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
            resolution = getattr(grid, 'resolution', 500.0) if grid is not None else 500.0
        bounds = (0.0, 0.0, W * resolution, H * resolution)
        vg = make_volume_grid(bounds, resolution, depth_top, depth_bottom, n_layers)
        depth_values = vg.depth_values

        feature_dict = {f'feat_{i}': stack2d[:, :, i] for i in range(n)}
        vol_stack = build_volume_stack(feature_dict, depth_values, (H, W))

        model, scaler = _get_model_and_scaler(mw.ml_result)
        if model is None:
            QMessageBox.critical(mw, "错误", "无法从训练结果中提取模型")
            return
        nf = getattr(model, 'n_features_in_', None)
        if nf is not None and nf != n + 1:
            QMessageBox.warning(mw, "特征数不匹配",
                f"体素预测需要模型包含「深度」末特征（期望 {n + 1} 个特征），\n"
                f"但当前模型训练于 {nf} 个特征。\n"
                "请用含「深度」列为末列的特征重新训练模型后再做深部预测。")
            return

        try:
            vol = volume_predict_map(model, vol_stack, depth_values,
                                     scaler=scaler, depth_feature=True)
        except Exception as e:
            logger.exception("体素预测失败")
            QMessageBox.critical(mw, "体素预测失败", str(e))
            return

        maxp, argmax = volume_max_projection(vol)
        mw.last_volume = {
            'volume': vol, 'depth_values': depth_values,
            'max_proj': maxp, 'argmax': argmax,
        }
        self.main_window._add_layer('深部最大有利度投影图', 'index', maxp)
        self.main_window.canvas.display_index(maxp, title='深部最大有利度投影图')
        fig = plot_volume_slices(vol, depth_values, max_proj=maxp,
                                 title='三维深部有利度预测')
        mw.last_volume_fig = fig
        self._show_figure_dialog(fig, title='三维深部有利度预测')
        mw.ml_text.setText(
            f"三维深部预测完成\n深度层 {n_layers} 层（{depth_top} ~ {depth_bottom} m）\n"
            f"最大投影有利度范围 [{np.nanmin(maxp):.3f}, {np.nanmax(maxp):.3f}]")
        logger.info("三维深部预测完成")

    # ---- 阶段2 创新：重磁位场变换（深部证据层） ----
    def run_potential_field(self, op: str, field: np.ndarray,
                            height: float = 500.0, alpha: float = 0.02,
                            inc: float = 45.0, dec: float = 0.0):
        """对二维位场应用变换（VDR/向上/向下延拓/化极/倾角导数），结果作为深部证据层。"""
        mw = self.main_window
        arr = np.asarray(field, dtype=np.float64)
        if arr.ndim != 2:
            QMessageBox.information(mw, '提示', '位场图层必须为二维数组')
            return
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        try:
            if op == 'vdr':
                out = vertical_derivative(arr, grid=grid, order=1)
                title = '垂向导数(VDR)'
            elif op == 'upward':
                out = upward_continue(arr, grid=grid, height=abs(height))
                title = f'向上延拓({height:.0f}m)'
            elif op == 'downward':
                out = downward_continue(arr, grid=grid, height=abs(height), alpha=alpha)
                title = f'向下延拓({height:.0f}m)'
            elif op == 'rtp':
                out = reduce_to_pole(arr, grid=grid, inc=inc, dec=dec)
                title = '磁法化极(RTP)'
            elif op == 'tdr':
                out = tilt_derivative(arr, grid=grid)
                title = '倾角导数(TDR)'
            else:
                QMessageBox.information(mw, '提示', f'未知位场变换: {op}')
                return
        except Exception as e:
            logger.exception("位场变换失败")
            QMessageBox.critical(mw, "位场变换失败", str(e))
            return

        layer_name = f'位场_{title}'
        self.main_window._add_layer(layer_name, 'index', out)
        self.main_window.canvas.display_index(out, title=layer_name)
        fig = plot_potential(out, title=title)
        mw.last_potential_field = {'op': op, 'result': out, 'title': title}
        mw.last_potential_fig = fig
        self._show_figure_dialog(fig, title=title)
        mw.ml_text.setText(f"位场变换完成：{title}\n输出图层：{layer_name}")
        logger.info(f"位场变换完成: {op}")

    # ---- 阶段2 锦上添花：GIS 叠置分析 ----
    def run_gis_overlay(self, op: str, gdf_a, gdf_b,
                        unit_col: str = 'unit', value_col: Optional[str] = None):
        """矢量叠置 / 专属性分析：intersection/union/clip/exclusivity。"""
        mw = self.main_window
        try:
            if op == 'exclusivity':
                result = exclusivity_table(gdf_a, gdf_b, unit_col=unit_col,
                                           value_col=value_col)
                title = '地质体专属性分析'
            elif op == 'intersection':
                result = gis_overlay(gdf_a, gdf_b, how='intersection')
                title = '交集叠置'
            elif op == 'union':
                result = gis_overlay(gdf_a, gdf_b, how='union')
                title = '并集叠置'
            elif op == 'clip':
                result = gis_clip(gdf_a, gdf_b)
                title = '裁剪'
            else:
                QMessageBox.information(mw, '提示', f'未知 GIS 操作: {op}')
                return
        except Exception as e:
            logger.exception("GIS 叠置失败")
            QMessageBox.critical(mw, "GIS 叠置失败", str(e))
            return

        mw.last_gis_overlay = {'op': op, 'result': result, 'title': title}
        if hasattr(result, 'geometry'):  # GeoDataFrame 结果
            fig = plot_overlay(result, title=title)
            mw.last_gis_fig = fig
            self._show_figure_dialog(fig, title=title)
            mw.ml_text.setText(f"GIS 叠置完成：{title}\n要素数 {len(result)}")
        else:  # 专属性表（dict）
            mw.last_gis_fig = None
            lines = [f"GIS 分析完成：{title}", f"单元数列：{len(result)}"]
            for u, rec in result.items():
                lines.append(f"  {u}: 矿点 {rec.get('count')} 个, "
                             f"占比 {rec.get('proportion', 0):.3f}")
            mw.ml_text.setText('\n'.join(lines))
        logger.info(f"GIS 叠置完成: {op}")

    # ---- 工作流复现 / 项目配置持久化（锦上添花） ----
    def collect_project_config(self) -> Dict:
        """从当前会话状态收集可复现的项目配置。"""
        mw = self.main_window
        cfg = default_project_config()
        cfg['study_area'] = getattr(mw, 'study_area', None) or '未命名研究区'
        grid = getattr(mw, 'evidence_grid', None) or getattr(mw, 'deposit_grid', None)
        if grid is not None:
            cfg['crs'] = getattr(grid, 'crs', cfg['crs'])
            cfg['resolution'] = getattr(grid, 'resolution', cfg['resolution'])
        # 证据层角色（三位一体）
        roles = getattr(mw, 'trinity_roles', None) or {}
        catw = getattr(mw, 'trinity_category_weights', None) or {}
        layers = getattr(mw, 'evidence_layers', None) or {}
        cfg['evidence_layers'] = {
            name: {'role': roles.get(name, 'marker'),
                   'weight': 1.0} for name in layers.keys()}
        cfg['trinity_category_weights'] = dict(catw)
        # 模型信息
        mlr = getattr(mw, 'ml_result', None)
        if mlr is not None:
            cfg['model'] = {
                'model_key': mlr.get('model_key'),
                'model_params': mlr.get('model_params', {}),
            }
        # 采样 / 靶区 / 验证结论
        ns = getattr(mw, 'negative_sample_info', None)
        if ns is not None:
            cfg['sampling'] = {
                'strategy': ns.get('strategy', 'background'),
                'n_neg': ns.get('n_neg'),
                'exclude_radius': 3.0,
            }
        tgs = getattr(mw, 'last_targets', None)
        if tgs:
            cfg['targeting']['threshold'] = 0.70
        iv = getattr(mw, 'last_independent_validation', None)
        if iv is not None:
            cfg['validation'] = {
                'overall_auc': iv.get('overall_auc'),
                'leakage_ratio': iv.get('spatial_block', {}).get('mean'),
            }
        cfg['notes'] = getattr(mw, 'report_notes', None) or ''
        return cfg

    def save_project_config(self, path: str) -> str:
        """收集配置并写入 JSON。"""
        cfg = self.collect_project_config()
        return save_project(path, cfg)

    def apply_project_config(self, config: Dict):
        """把加载的项目配置恢复到会话状态（用于换研究区重跑）。"""
        mw = self.main_window
        if not isinstance(config, dict):
            raise ValueError("项目配置必须是 dict")
        mw.study_area = config.get('study_area', '未命名研究区')
        roles = {name: spec.get('role', 'marker')
                 for name, spec in config.get('evidence_layers', {}).items()}
        mw.trinity_roles = roles
        mw.trinity_category_weights = config.get('trinity_category_weights', {})
        mw.report_notes = config.get('notes', '')
        tgt = config.get('targeting', {})
        mw._project_targeting = {
            'threshold': tgt.get('threshold', 0.70),
            'min_area_px': tgt.get('min_area_px', 10),
            'method': tgt.get('method', 'mean_prob'),
        }
        return config

    def load_project_config(self, path: str) -> Dict:
        """读取项目配置并恢复到会话状态，返回配置。"""
        cfg = load_project(path)
        self.apply_project_config(cfg)
        mw = self.main_window
        mw.ml_text.setText(f"已加载项目配置：{cfg.get('study_area', '')}\n"
                           f"证据层 {len(cfg.get('evidence_layers', {}))} 个")
        logger.info(f"项目配置已加载: {path}")
        return cfg

    # ---- 阶段2深化：多模型集成 / 后验校准 / 敏感性分析 ----
    def run_ensemble(self, model_keys: Optional[List[str]] = None):
        """多模型集成：多个基学习器概率图软投票，输出均值图 + 分歧图。"""
        mw = self.main_window
        if mw.geochem_df is None:
            QMessageBox.information(mw, "提示", "请先加载地球化学数据")
            return
        if mw.rs_data is None:
            QMessageBox.information(mw, "提示", "请先加载遥感数据以生成集成概率图")
            return
        features, label, coords_cols = self._collect_data()
        if not self._validate_input(features, label):
            return
        selected = [item.text() for item in mw.combo_raster_features.selectedItems()]
        if not selected:
            QMessageBox.information(mw, "提示", "请在「栅格特征」中选择与训练特征数量一致的图层")
            return
        if len(selected) != len(features):
            QMessageBox.information(mw, "提示",
                f"训练特征 {len(features)} 个，已选 {len(selected)} 个，数量需一致")
            return
        try:
            feature_stack = self._stack_features(selected)
        except Exception as e:
            logger.exception("准备集成特征失败")
            QMessageBox.critical(mw, "准备特征失败", str(e))
            return
        if model_keys is None:
            model_keys = ['random_forest', 'gradient_boosting', 'logistic_regression']
        tuning_config = mw.ml_tuning_widget.get_config()
        mw._run_in_worker(
            self._ensemble_worker, self._on_ensemble_done,
            "正在训练多模型集成...",
            mw.geochem_df, features, label, coords_cols, feature_stack,
            model_keys, tuning_config.get('scaler'), tuning_config.get('use_smote', False), 42)

    @staticmethod
    def _ensemble_worker(df, features, label, coords_cols, feature_stack,
                         model_keys, scaler, use_smote, random_state=42):
        from ...core.ml.prospectivity import train_prospectivity, prospectivity_map
        probas = []
        for key in model_keys:
            res = train_prospectivity(df, features, label, model_key=key,
                                      coords_cols=coords_cols, scaler=scaler,
                                      use_smote=use_smote, random_state=random_state)
            model, scaler_i = _get_model_and_scaler(res)
            probas.append(prospectivity_map(model, feature_stack, scaler=scaler_i))
        mean = np.nanmean(probas, axis=0)
        std = np.nanstd(probas, axis=0)
        return {'mean': mean, 'std': std, 'model_keys': list(model_keys),
                'per_model': [np.asarray(p) for p in probas]}

    def _on_ensemble_done(self, result):
        mw = self.main_window
        mw.last_ensemble = result
        self.main_window._add_layer('集成有利度图(均值)', 'index', result['mean'])
        self.main_window._add_layer('集成分歧图(标准差)', 'index', result['std'])
        self.main_window.canvas.display_index(result['mean'], title='集成有利度图(均值)')
        mw.ml_text.setText(
            "多模型集成（软投票）\n"
            f"模型: {', '.join(result['model_keys'])}\n"
            f"集成均值范围: [{np.nanmin(result['mean']):.3f}, {np.nanmax(result['mean']):.3f}]\n"
            f"分歧(标准差)范围: [{np.nanmin(result['std']):.3f}, {np.nanmax(result['std']):.3f}]\n"
            "分歧大处 = 模型不确定 / 证据不足区")
        logger.info("多模型集成完成")

    def run_calibration(self):
        """后验概率校准：用 CalibratedClassifierCV 校准有利度概率并对比校准曲线。"""
        mw = self.main_window
        mlr = getattr(mw, 'ml_result', None)
        if mlr is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        if mlr.get('X_train') is None or mlr.get('y_train') is None:
            QMessageBox.warning(mw, "数据缺失", "训练结果缺少 X_train/y_train，无法校准")
            return
        model, _ = _get_model_and_scaler(mlr)
        mw._run_in_worker(
            self._calibration_worker, self._on_calibration_done,
            "正在做概率校准...", model,
            np.asarray(mlr['X_train']), np.asarray(mlr['y_train']), 'isotonic', 5)

    @staticmethod
    def _calibration_worker(model, X, y, method, cv):
        return calibrate_classifier(model, X, y, method=method, cv=cv)

    def _on_calibration_done(self, result):
        mw = self.main_window
        mw.last_calibration = result
        try:
            fig = plot_calibration(result)
            self._show_figure_dialog(fig, title="概率校准")
        except Exception as e:
            logger.exception("绘制校准图失败")
        mw.ml_text.setText(
            "后验概率校准\n"
            f"方法: {result['method']} (CV={result['cv']})\n"
            f"Brier(原始):   {result['brier_raw']:.4f}\n"
            f"Brier(校准):   {result['brier_cal']:.4f}\n"
            f"改善:          {result['brier_raw'] - result['brier_cal']:+.4f}")
        logger.info("概率校准完成")

    def run_sensitivity(self):
        """敏感性分析：基于置换重要性量化各特征对模型判别(AUC)的贡献。"""
        mw = self.main_window
        mlr = getattr(mw, 'ml_result', None)
        if mlr is None:
            QMessageBox.information(mw, "提示", "请先训练模型")
            return
        if mlr.get('X_train') is None or mlr.get('feature_cols') is None:
            QMessageBox.warning(mw, "数据缺失", "训练结果缺少 X_train/feature_cols")
            return
        model, _ = _get_model_and_scaler(mlr)
        mw._run_in_worker(
            self._sensitivity_worker, self._on_sensitivity_done,
            "正在计算敏感性...", model,
            np.asarray(mlr['X_train']), np.asarray(mlr['y_train']),
            mlr['feature_cols'], 'roc_auc', 10, 42)

    @staticmethod
    def _sensitivity_worker(model, X, y, feature_cols, scoring, n_repeats, random_state):
        return permutation_sensitivity(model, X, y, feature_cols,
                                       scoring=scoring, n_repeats=n_repeats,
                                       random_state=random_state)

    def _on_sensitivity_done(self, result):
        mw = self.main_window
        mw.last_sensitivity = result
        try:
            fig = plot_sensitivity(result)
            self._show_figure_dialog(fig, title="敏感性分析")
        except Exception as e:
            logger.exception("绘制敏感性图失败")
        top = list(result['sensitivity'].items())[:10]
        mw.ml_text.setText(
            "特征敏感性（置换重要性）\n" + "\n".join(f"  {k}: {v:.4f}" for k, v in top))
        logger.info("敏感性分析完成")
