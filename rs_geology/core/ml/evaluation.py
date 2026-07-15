# -*- coding: utf-8 -*-
"""
机器学习模型评估可视化

- ROC 曲线、PR 曲线
- 混淆矩阵
- 特征重要性
- 学习曲线
- 多模型对比
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _set_chinese_font():
    """设置中文字体，避免标签乱码。"""
    import platform
    system = platform.system()
    if system == 'Darwin':
        plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'Heiti TC']
    elif system == 'Windows':
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    else:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


_set_chinese_font()


def plot_roc_curve(result: Dict, ax=None):
    """绘制 ROC 曲线。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure

    roc = result.get('metrics', {}).get('roc_curve')
    auc = result.get('metrics', {}).get('roc_auc', np.nan)
    if roc is None:
        ax.text(0.5, 0.5, '无 ROC 数据', ha='center', va='center')
        return fig

    fpr, tpr, _ = roc
    label = f"{result.get('model_name', 'Model')} (AUC={auc:.3f})"
    ax.plot(fpr, tpr, lw=2, label=label)
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    return fig


def plot_pr_curve(result: Dict, ax=None):
    """绘制 Precision-Recall 曲线。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure

    pr = result.get('metrics', {}).get('pr_curve')
    auc = result.get('metrics', {}).get('pr_auc', np.nan)
    if pr is None:
        ax.text(0.5, 0.5, '无 PR 数据', ha='center', va='center')
        return fig

    precision, recall, _ = pr
    label = f"{result.get('model_name', 'Model')} (AP={auc:.3f})"
    ax.plot(recall, precision, lw=2, label=label)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    return fig


def plot_confusion_matrix(result: Dict, ax=None, cmap='Blues'):
    """绘制混淆矩阵热力图。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.5, 4))
    else:
        fig = ax.figure

    cm = result.get('metrics', {}).get('confusion_matrix')
    if cm is None:
        ax.text(0.5, 0.5, '无混淆矩阵', ha='center', va='center')
        return fig

    cm = np.array(cm)
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    classes = np.unique(np.concatenate([result.get('y_test', []), result.get('y_pred', [])]))
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           xlabel='Predicted label',
           ylabel='True label',
           title='Confusion Matrix')

    # 标注数值
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    return fig


def plot_feature_importance(result: Dict, top_n: int = 15, ax=None):
    """绘制特征重要性水平柱状图。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    importance = result.get('feature_importance', {})
    if not importance:
        ax.text(0.5, 0.5, '该模型无可视化特征重要性', ha='center', va='center')
        return fig

    df = pd.DataFrame({'feature': list(importance.keys()), 'importance': list(importance.values())})
    df = df.sort_values('importance', ascending=True).tail(top_n)

    ax.barh(df['feature'], df['importance'], color='steelblue')
    ax.set_xlabel('Importance')
    ax.set_title('Feature Importance')
    ax.grid(True, axis='x', alpha=0.3)
    return fig


def plot_learning_curve(model, X: np.ndarray, y: np.ndarray,
                        cv: int = 5, scoring: str = 'roc_auc',
                        train_sizes: np.ndarray = None,
                        ax=None, n_jobs: int = -1):
    """绘制学习曲线。"""
    from sklearn.model_selection import learning_curve

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure

    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 5)

    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv, scoring=scoring,
        train_sizes=train_sizes, n_jobs=n_jobs,
        shuffle=True, random_state=42
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    ax.plot(train_sizes, train_mean, 'o-', color='tab:blue', label='Training score')
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='tab:blue')
    ax.plot(train_sizes, test_mean, 'o-', color='tab:orange', label='Validation score')
    ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='tab:orange')

    ax.set_xlabel('Training examples')
    ax.set_ylabel(f'Score ({scoring})')
    ax.set_title('Learning Curve')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    return fig


def plot_model_comparison(results: List[Dict], metric: str = 'roc_auc', ax=None):
    """对比多个模型的某一项评估指标。"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure

    names = [r.get('model_name', f'Model {i}') for i, r in enumerate(results)]
    values = [r.get('metrics', {}).get(metric, np.nan) for r in results]

    colors = ['tab:green' if not np.isnan(v) else 'tab:gray' for v in values]
    ax.bar(names, values, color=colors)
    ax.set_ylabel(metric.upper())
    ax.set_title(f'Model Comparison ({metric.upper()})')
    ax.set_ylim(bottom=0.0 if all(v >= 0 for v in values if not np.isnan(v)) else None)
    for i, v in enumerate(values):
        if not np.isnan(v):
            ax.text(i, v, f'{v:.3f}', ha='center', va='bottom')
    ax.grid(True, axis='y', alpha=0.3)
    return fig


def make_evaluation_figure(result: Dict, include_learning_curve: bool = False) -> plt.Figure:
    """
    生成一个 2x2 的综合评估图：ROC、PR、混淆矩阵、特征重要性。
    如果 include_learning_curve 为 True，则扩展为 2x3。
    """
    if include_learning_curve:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes = axes.flatten()
    plot_roc_curve(result, ax=axes[0])
    plot_pr_curve(result, ax=axes[1])
    plot_confusion_matrix(result, ax=axes[2])
    plot_feature_importance(result, ax=axes[3])

    if include_learning_curve:
        model = result.get('model')
        X_train = result.get('X_train')
        y_train = result.get('y_train')
        if model is not None and X_train is not None and y_train is not None:
            plot_learning_curve(model, X_train, y_train, ax=axes[4])
        else:
            axes[4].text(0.5, 0.5, '无学习曲线数据', ha='center', va='center')
        axes[5].axis('off')

    fig.tight_layout()
    return fig


def metrics_to_dataframe(results: List[Dict]) -> pd.DataFrame:
    """把多个模型的结果整理成对比表格。"""
    rows = []
    for r in results:
        metrics = r.get('metrics', {})
        rows.append({
            'model': r.get('model_name', 'Unknown'),
            'model_key': r.get('model_key', ''),
            'accuracy': metrics.get('accuracy', np.nan),
            'precision': metrics.get('precision', np.nan),
            'recall': metrics.get('recall', np.nan),
            'f1': metrics.get('f1', np.nan),
            'roc_auc': metrics.get('roc_auc', np.nan),
            'pr_auc': metrics.get('pr_auc', np.nan),
            'balanced_accuracy': metrics.get('balanced_accuracy', np.nan),
            'cohen_kappa': metrics.get('cohen_kappa', np.nan),
            'matthews_corrcoef': metrics.get('matthews_corrcoef', np.nan),
        })
    return pd.DataFrame(rows)
