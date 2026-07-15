# -*- coding: utf-8 -*-
"""
地球化学业务控制器
"""

import logging

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QDialog, QVBoxLayout, QTableWidget, QTableWidgetItem

from ...config.config import APP_CONFIG
from ...core.io.csv_io import load_csv
from ...core.geochem.grade import grade_analysis
from ...core.geochem.harker import harker_diagram
from ...core.geochem.ree import ree_pattern, REE_STANDARDIZATIONS
from ...core.geochem.spider import spider_diagram
from ...core.geochem.cipw import cipw_norm, saturation_index
from ...core.geochem.tectonic import (
    nb_y_discrimination,
    rb_yb_ta_discrimination,
    ta_yb_discrimination,
)
from ...core.geochem.anomaly import (
    element_anomaly_stats,
    enrichment_factor,
    correlation_matrix,
)

logger = logging.getLogger('rs_geology')


def _show_plot_nonblocking():
    """在非 Agg 后端下显示 matplotlib 窗口，测试环境下静默跳过。"""
    import matplotlib.pyplot as plt
    if plt.get_backend().lower() != 'agg':
        _show_plot_nonblocking()


class GeochemController:
    def __init__(self, main_window):
        self.main_window = main_window

    # ---- 数据 ----
    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self.main_window, "加载地球化学数据", APP_CONFIG['default_data_dir'],
            "CSV/Excel (*.csv *.xlsx *.xls)")
        if not path:
            return
        try:
            if path.endswith('.csv'):
                self.main_window.geochem_df = load_csv(path)
            else:
                self.main_window.geochem_df = pd.read_excel(path)
            cols = list(self.main_window.geochem_df.columns)
            self.main_window.combo_grade_col.clear()
            self.main_window.combo_grade_col.addItems(cols)
            self.main_window.combo_ml_features.clear()
            self.main_window.combo_ml_features.addItems(cols)
            self.main_window.combo_ml_label.clear()
            self.main_window.combo_ml_label.addItems(cols)
            logger.info(f"已加载地球化学数据: {path}")
        except Exception as e:
            QMessageBox.critical(self.main_window, "加载失败", str(e))

    # ---- 可视化 ----
    def plot_harker(self):
        if self.main_window.geochem_df is None:
            return
        data = harker_diagram(self.main_window.geochem_df)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 5))
        if 'MgO' in data['y_series']:
            s = data['y_series']['MgO']
            plt.scatter(s['x'], s['y'], c='b', alpha=0.6)
            plt.xlabel('SiO2')
            plt.ylabel('MgO')
            plt.title('Harker 图 (SiO2-MgO)')
        plt.tight_layout()
        _show_plot_nonblocking()

    def plot_ree(self):
        if self.main_window.geochem_df is None:
            return
        std_name = self.main_window.combo_ree_std.currentText()
        result = ree_pattern(self.main_window.geochem_df, std_name=std_name)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        x = range(len(result['elements']))
        for row in result['normalized'][:10]:
            plt.plot(x, row, alpha=0.5)
        plt.xticks(x, result['elements'])
        plt.ylabel('球粒陨石标准化')
        plt.title(f'REE 配分图 ({std_name})')
        plt.yscale('log')
        plt.tight_layout()
        _show_plot_nonblocking()

    def plot_spider(self):
        if self.main_window.geochem_df is None:
            return
        result = spider_diagram(self.main_window.geochem_df)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        x = range(len(result['elements']))
        for row in result['normalized'][:5]:
            plt.plot(x, row, alpha=0.6)
        plt.xticks(x, result['elements'], rotation=45)
        plt.ylabel('原始地幔标准化')
        plt.title('微量元素蛛网图')
        plt.yscale('log')
        plt.tight_layout()
        _show_plot_nonblocking()

    # ---- 统计 ----
    def grade_stats(self):
        if self.main_window.geochem_df is None:
            return
        col = self.main_window.combo_grade_col.currentText()
        stats = grade_analysis(self.main_window.geochem_df, col)
        text = f"列 {col} 统计:\n"
        for k, v in stats.items():
            if isinstance(v, dict):
                continue
            text += f"  {k}: {v}\n"
        QMessageBox.information(self.main_window, "品位统计", text)

    def run_anomaly_stats(self):
        if self.main_window.geochem_df is None:
            return
        cols = self.main_window.geochem_df.select_dtypes(include=[np.number]).columns.tolist()
        if not cols:
            QMessageBox.information(self.main_window, "提示", "无可用于异常统计的数值列")
            return
        try:
            stats = element_anomaly_stats(self.main_window.geochem_df, cols, method='mean_std', n_std=2.0)
            text = "元素异常统计（均值+2倍标准差）:\n"
            for _, row in stats.iterrows():
                text += (
                    f"{row['element']}: count={row['count']}, mean={row['mean']:.3f}, "
                    f"std={row['std']:.3f}, threshold={row['threshold']:.3f}, "
                    f"anomaly={row['anomaly_count']} ({row['anomaly_ratio']*100:.1f}%)\n"
                )
            self.main_window._result_cache['元素异常统计'] = stats
            QMessageBox.information(self.main_window, "元素异常统计", text)
        except Exception as e:
            logger.exception("元素异常统计失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_correlation_matrix(self):
        if self.main_window.geochem_df is None:
            return
        cols = self.main_window.geochem_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(cols) < 2:
            QMessageBox.information(self.main_window, "提示", "至少需要两列数值数据")
            return
        try:
            corr = correlation_matrix(self.main_window.geochem_df, cols)
            self.main_window._result_cache['元素相关矩阵'] = corr
            self._show_dataframe_table(corr, "元素相关矩阵")
        except Exception as e:
            logger.exception("相关矩阵计算失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_enrichment_factor(self):
        if self.main_window.geochem_df is None:
            return
        cols = self.main_window.geochem_df.select_dtypes(include=[np.number]).columns.tolist()
        if not cols:
            return
        # 以 Al2O3 为归一化项，其余数值列为元素
        normalize_col = 'Al2O3' if 'Al2O3' in cols else None
        element_cols = [c for c in cols if c != normalize_col]
        try:
            ef = enrichment_factor(self.main_window.geochem_df, element_cols, normalize_col=normalize_col)
            self.main_window._result_cache['富集系数'] = ef
            self._show_dataframe_table(ef.head(20), "富集系数（前20行）")
        except Exception as e:
            logger.exception("富集系数计算失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    # ---- 岩石地球化学 ----
    def run_cipw(self):
        if self.main_window.geochem_df is None:
            return
        required = {'SiO2', 'TiO2', 'Al2O3', 'Fe2O3', 'FeO', 'MgO', 'CaO', 'Na2O', 'K2O', 'P2O5'}
        missing = required - set(self.main_window.geochem_df.columns)
        if missing:
            QMessageBox.information(
                self.main_window, "提示",
                f"缺少 CIPW 计算所需氧化物列: {', '.join(sorted(missing))}")
            return
        try:
            norm = cipw_norm(self.main_window.geochem_df)
            si = saturation_index(self.main_window.geochem_df)
            self.main_window._result_cache['CIPW标准矿物'] = norm
            self.main_window._result_cache['饱和指数'] = si
            summary = "CIPW 标准矿物（平均 wt%）:\n"
            for col in norm.columns:
                summary += f"  {col}: {norm[col].mean():.2f}\n"
            summary += f"\n分异指数 DI: {si['DI'].mean():.2f}"
            QMessageBox.information(self.main_window, "CIPW 标准矿物", summary)
        except Exception as e:
            logger.exception("CIPW 计算失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_nb_y(self):
        if self.main_window.geochem_df is None:
            return
        if 'Nb' not in self.main_window.geochem_df.columns or 'Y' not in self.main_window.geochem_df.columns:
            QMessageBox.information(self.main_window, "提示", "需要 Nb 和 Y 两列数据")
            return
        try:
            result = nb_y_discrimination(self.main_window.geochem_df)
            self._plot_discrimination(result, 'Nb', 'Y', "Nb-Y 构造判别")
        except Exception as e:
            logger.exception("Nb-Y 判别失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_rb_yb_ta(self):
        if self.main_window.geochem_df is None:
            return
        if not {'Rb', 'Yb', 'Ta'}.issubset(self.main_window.geochem_df.columns):
            QMessageBox.information(self.main_window, "提示", "需要 Rb、Yb、Ta 三列数据")
            return
        try:
            result = rb_yb_ta_discrimination(self.main_window.geochem_df)
            self._plot_discrimination(result, 'Yb_Ta', 'Rb', "Rb-(Yb+Ta) 构造判别")
        except Exception as e:
            logger.exception("Rb-Yb+Ta 判别失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_ta_yb(self):
        if self.main_window.geochem_df is None:
            return
        if 'Ta' not in self.main_window.geochem_df.columns or 'Yb' not in self.main_window.geochem_df.columns:
            QMessageBox.information(self.main_window, "提示", "需要 Ta 和 Yb 两列数据")
            return
        try:
            result = ta_yb_discrimination(self.main_window.geochem_df)
            self._plot_discrimination(result, 'Yb', 'Ta', "Ta-Yb 构造判别")
        except Exception as e:
            logger.exception("Ta-Yb 判别失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def _plot_discrimination(self, result, x_key, y_key, title):
        import matplotlib.pyplot as plt
        x = result[x_key]
        y = result[y_key]
        labels = result.get('labels', None)
        plt.figure(figsize=(6, 5))
        if labels is not None:
            for lab in np.unique(labels):
                mask = labels == lab
                plt.scatter(x[mask], y[mask], label=lab, alpha=0.7)
            plt.legend()
        else:
            plt.scatter(x, y, alpha=0.7)
        plt.xlabel(x_key)
        plt.ylabel(y_key)
        plt.title(title)
        plt.yscale('log')
        plt.xscale('log')
        plt.tight_layout()
        _show_plot_nonblocking()

    def _show_dataframe_table(self, df, title):
        dlg = QDialog(self.main_window)
        dlg.setWindowTitle(title)
        dlg.resize(600, 400)
        layout = QVBoxLayout(dlg)
        table = QTableWidget()
        table.setColumnCount(len(df.columns))
        table.setRowCount(len(df))
        table.setHorizontalHeaderLabels([str(c) for c in df.columns])
        for i, (_, row) in enumerate(df.iterrows()):
            for j, val in enumerate(row):
                item = QTableWidgetItem(f"{val:.4f}" if isinstance(val, (int, float)) else str(val))
                table.setItem(i, j, item)
        layout.addWidget(table)
        dlg.exec_()
