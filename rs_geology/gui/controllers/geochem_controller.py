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
    ca_multifractal_classify,
    r_type_factor_analysis,
    r_type_cluster,
    pathfinder_combinations,
)

# 常见坐标列名（用于识别化探表中的空间位置字段，供下游栅格化使用）
_COORD_PATTERNS = ('x', 'y', 'lon', 'lat', 'east', 'north', '经度', '纬度', '东', '北', 'jingdu', 'weidu')

logger = logging.getLogger('rs_geology')


def _show_plot_nonblocking():
    """在非 Agg 后端下显示 matplotlib 窗口，测试环境下静默跳过。"""
    import matplotlib.pyplot as plt
    if plt.get_backend().lower() != 'agg':
        plt.show(block=False)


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
            df = self.main_window.geochem_df
            cols = list(df.columns)
            self.main_window.combo_grade_col.clear()
            self.main_window.combo_grade_col.addItems(cols)
            self.main_window.combo_ml_features.clear()
            self.main_window.combo_ml_features.addItems(cols)
            self.main_window.combo_ml_label.clear()
            self.main_window.combo_ml_label.addItems(cols)
            # 识别坐标列，供下游矢量→栅格证据层使用
            self.main_window.geochem_coords = self._detect_coord_cols(df)
            logger.info(f"已加载地球化学数据: {path}, 坐标列: {self.main_window.geochem_coords}")
        except Exception as e:
            QMessageBox.critical(self.main_window, "加载失败", str(e))

    @staticmethod
    def _detect_coord_cols(df: pd.DataFrame) -> dict:
        """识别化探表中的 X/Y（或经纬度）坐标列，返回 {'x':..,'y':..}。"""
        found = {}
        lower = [str(c).lower() for c in df.columns]
        for axis, keys in (('x', ('x', 'lon', 'east', 'jingdu', '经度', '东')),
                           ('y', ('y', 'lat', 'north', 'weidu', '纬度', '北'))):
            for c, lc in zip(df.columns, lower):
                if any(k in lc for k in keys):
                    found[axis] = c
                    break
        return found

    def geochem_overview(self):
        """数据概览：样本数、元素列数、坐标列、各元素简要统计。"""
        if self.main_window.geochem_df is None:
            return
        df = self.main_window.geochem_df
        num = df.select_dtypes(include=[np.number]).columns.tolist()
        coords = getattr(self.main_window, 'geochem_coords', {})
        text = (f"样本数: {len(df)}\n"
                f"数值列数: {len(num)}\n"
                f"坐标列: {coords if coords else '未识别'}\n\n"
                "元素列（前 12）:\n  " + ", ".join(num[:12]))
        if len(num) > 12:
            text += f" …（共 {len(num)} 个）"
        QMessageBox.information(self.main_window, "数据概览", text)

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

    # ---- 异常下限（多重分形 / 稳健 / 衬值）----
    def _numeric_cols(self):
        df = self.main_window.geochem_df
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # 仅保留含正值的列（异常下限方法需要 >0）
        cols = [c for c in cols if pd.to_numeric(df[c], errors='coerce').dropna().gt(0).any()]
        return cols

    def run_ca_anomaly(self):
        if self.main_window.geochem_df is None:
            return
        cols = self._numeric_cols()
        if len(cols) < 1:
            QMessageBox.information(self.main_window, "提示", "无可用数值列（需含正值）")
            return
        try:
            df = self.main_window.geochem_df
            sid = 'sample_id' if 'sample_id' in df.columns else None
            rows = []
            details = []  # 逐样点分类明细，供下游栅格化
            plot_element = None
            plot_series = None
            for col in cols:
                s = pd.to_numeric(df[col], errors='coerce')
                if s.dropna().size < 10:
                    continue
                res = ca_multifractal_classify(s.values)  # 与 df 行对齐（NaN→-1）
                thr = res['thresholds']  # [0, breaks..., max]
                anomaly_limit = float(thr[-2]) if len(thr) >= 2 else float(thr[-1])
                rows.append({
                    'element': col,
                    'anomaly_limit': anomaly_limit,
                    'n_background': int(res['counts'][0]),
                    'n_transition': int(res['counts'][1]),
                    'n_anomaly': int(res['counts'][-1]),
                })
                det = pd.DataFrame({
                    'element': col,
                    'value': s.values,
                    'class': res['classes'],  # 0 背景 / 1 过渡 / 2 异常 / -1 无效
                })
                if sid:
                    det.insert(0, 'sample_id', df[sid].values)
                else:
                    det.insert(0, 'row', df.index.values)
                details.append(det)
                if plot_element is None and res['counts'][-1] > 0:
                    plot_element, plot_series = col, s.dropna().values
            stats = pd.DataFrame(rows)
            self.main_window._result_cache['C-A多重分形异常'] = stats
            if details:
                self.main_window._result_cache['C-A分类明细'] = pd.concat(details, ignore_index=True)
            text = "C-A 多重分形异常分级（背景 / 过渡 / 异常）:\n"
            for _, r in stats.iterrows():
                text += (f"{r['element']}: 异常下限={r['anomaly_limit']:.4f}, "
                         f"异常点={int(r['n_anomaly'])} (背景{int(r['n_background'])}, 过渡{int(r['n_transition'])})\n")
            QMessageBox.information(self.main_window, "C-A 多重分形异常", text)
            if plot_series is not None:
                self._plot_ca(plot_element, plot_series)
        except Exception as e:
            logger.exception("C-A 异常提取失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def _plot_ca(self, element, series):
        """绘制 C-A 多重分形模型：log(含量) – log(累计面积) 散点 + 分段拟合线 + 断点。"""
        import matplotlib.pyplot as plt
        vals = np.sort(series[np.isfinite(series) & (series > 0)])
        if vals.size < 10:
            return
        log_c = np.log10(vals)
        area = np.arange(1, len(vals) + 1)[::-1]
        log_a = np.log10(area.astype(float))
        res = ca_multifractal_classify(vals, n_breaks=2)
        breaks = res['thresholds'][1:-1]  # 内部断点值
        breaks_idx = [int(np.searchsorted(vals, b, side='right')) for b in breaks]
        seg = [0] + breaks_idx + [len(vals)]

        plt.figure(figsize=(6, 5))
        plt.scatter(log_c, log_a, s=6, c='steelblue', alpha=0.6, label='样本')
        for a, b in zip(seg[:-1], seg[1:]):
            if b - a >= 2:
                coef = np.polyfit(log_c[a:b], log_a[a:b], 1)
                xs = log_c[a:b]
                plt.plot(xs, np.polyval(coef, xs), 'r-', lw=1.5)
        for b in breaks:
            plt.axvline(np.log10(b), color='green', ls='--', lw=1)
        plt.xlabel('log10(含量)')
        plt.ylabel('log10(累计面积)')
        plt.title(f'C-A 多重分形模型 · {element}')
        plt.legend(loc='upper right')
        plt.tight_layout()
        _show_plot_nonblocking()

    def run_pathfinder(self):
        """一键输出探途元素组合（R 型因子分析 + R 型聚类综合建议）。"""
        if self.main_window.geochem_df is None:
            return
        cols = self._numeric_cols()
        if len(cols) < 3:
            QMessageBox.information(self.main_window, "提示", "探途元素组合至少需要 3 个数值列")
            return
        try:
            res = pathfinder_combinations(self.main_window.geochem_df, cols)
            self.main_window._result_cache['探途元素组合'] = res['combinations']
            text = "探途元素组合建议（因子载荷 |r|>0.5 的元素）:\n"
            for f, info in res['combinations'].items():
                text += f"  {f}: {', '.join(info['elements']) if info['elements'] else '(无强载荷)'}\n"
            text += "\nR 型聚类分组:\n"
            for cid in sorted(res['cluster']['clusters'].keys()):
                text += f"  簇 {cid}: {', '.join(res['cluster']['clusters'][cid])}\n"
            QMessageBox.information(self.main_window, "探途元素组合", text)
        except Exception as e:
            logger.exception("探途元素组合失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def export_ca_classification(self):
        """将逐样点 C-A 异常分类明细导出为 CSV（供下游矢量→栅格证据层使用）。"""
        detail = self.main_window._result_cache.get('C-A分类明细')
        if detail is None:
            QMessageBox.information(self.main_window, "提示", "请先运行 C-A 多重分形异常提取")
            return
        path, _ = QFileDialog.getSaveFileName(
            self.main_window, "导出异常分类明细", "ca_classification.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            detail.to_csv(path, index=False)
            QMessageBox.information(self.main_window, "导出成功", f"已保存: {path}")
        except Exception as e:
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_robust_anomaly(self):
        if self.main_window.geochem_df is None:
            return
        cols = self._numeric_cols()
        if not cols:
            QMessageBox.information(self.main_window, "提示", "无可用数值列")
            return
        try:
            stats = element_anomaly_stats(self.main_window.geochem_df, cols, method='robust')
            self.main_window._result_cache['稳健统计异常'] = stats
            text = "稳健统计异常下限（中位数 + 2×1.4826×MAD）:\n"
            for _, row in stats.iterrows():
                text += (f"{row['element']}: 异常下限={row['threshold']:.4f}, "
                         f"异常点={int(row['anomaly_count'])} ({row['anomaly_ratio']*100:.1f}%)\n")
            QMessageBox.information(self.main_window, "稳健统计异常", text)
        except Exception as e:
            logger.exception("稳健统计异常失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_contrast_anomaly(self):
        if self.main_window.geochem_df is None:
            return
        cols = self._numeric_cols()
        if not cols:
            QMessageBox.information(self.main_window, "提示", "无可用数值列")
            return
        try:
            stats = element_anomaly_stats(self.main_window.geochem_df, cols, method='contrast')
            self.main_window._result_cache['衬值法异常'] = stats
            text = "衬值法异常下限（中位数背景 × 1.5）:\n"
            for _, row in stats.iterrows():
                text += (f"{row['element']}: 异常下限={row['threshold']:.4f}, "
                         f"异常点={int(row['anomaly_count'])} ({row['anomaly_ratio']*100:.1f}%)\n")
            QMessageBox.information(self.main_window, "衬值法异常", text)
        except Exception as e:
            logger.exception("衬值法异常失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    # ---- 元素组合（R 型因子分析 / 聚类）----
    def run_r_factor(self):
        if self.main_window.geochem_df is None:
            return
        cols = self._numeric_cols()
        if len(cols) < 3:
            QMessageBox.information(self.main_window, "提示", "R 型因子分析至少需要 3 个数值列")
            return
        try:
            res = r_type_factor_analysis(self.main_window.geochem_df, cols)
            self.main_window._result_cache['R型因子分析-载荷'] = res['loadings']
            self._show_dataframe_table(res['loadings'].round(3), "R 型因子载荷（Varimax 旋转）")
            text = (f"提取因子数: {res['n_factors']}\n"
                    f"累计方差贡献: {res['cum_ratio'][-1]*100:.1f}%\n\n"
                    "探途元素组合（载荷绝对值 > 0.5）:\n")
            for f, elems in res['factor_elements'].items():
                text += f"  {f}: {', '.join(elems) if elems else '(无强载荷元素)'}\n"
            QMessageBox.information(self.main_window, "R 型因子分析", text)
        except Exception as e:
            logger.exception("R 型因子分析失败")
            QMessageBox.critical(self.main_window, "失败", str(e))

    def run_r_cluster(self):
        if self.main_window.geochem_df is None:
            return
        cols = self._numeric_cols()
        if len(cols) < 3:
            QMessageBox.information(self.main_window, "提示", "R 型聚类至少需要 3 个数值列")
            return
        try:
            res = r_type_cluster(self.main_window.geochem_df, cols, n_clusters=3)
            self.main_window._result_cache['R型聚类'] = res['clusters']
            text = "R 型聚类（基于相关系数距离的元素组合）:\n"
            for cid in sorted(res['clusters'].keys()):
                text += f"  簇 {cid}: {', '.join(res['clusters'][cid])}\n"
            QMessageBox.information(self.main_window, "R 型聚类", text)
        except Exception as e:
            logger.exception("R 型聚类失败")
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
