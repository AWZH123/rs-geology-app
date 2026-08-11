# -*- coding: utf-8 -*-
"""
全局配置与主题管理
支持浅色/深色主题切换，所有 UI 颜色自动派生。
"""

import os
import json
import logging
import logging.config
from pathlib import Path


# ---------- 颜色工具 ----------
def _hex_to_rgb(hex_color):
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(*rgb)


def _luminance(hex_color):
    r, g, b = _hex_to_rgb(hex_color)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255


def _is_light(hex_color, threshold=0.5):
    return _luminance(hex_color) >= threshold


def _auto_text_on(bg_color):
    return '#1a1a1a' if _is_light(bg_color) else '#ffffff'


def _auto_label_on(bg_color):
    return '#333333' if _is_light(bg_color) else '#dddddd'


def _auto_border_on(bg_color):
    lum = _luminance(bg_color)
    if lum < 0.3:
        return '#555555'
    elif lum < 0.5:
        return '#666666'
    elif lum < 0.7:
        return '#999999'
    return '#aaaaaa'


def _auto_selected_on(bg_color):
    return '#2c6fb0' if _is_light(bg_color) else '#4a90d9'


def _auto_hover_on(bg_color):
    r, g, b = _hex_to_rgb(bg_color)
    if _luminance(bg_color) < 0.5:
        return _rgb_to_hex((min(r + 25, 255), min(g + 25, 255), min(b + 25, 255)))
    return _rgb_to_hex((max(r - 25, 0), max(g - 25, 0), max(b - 25, 0)))


# ---------- 默认基础配色 ----------
_BASE_COLORS = {
    'bg_main': '#f5f5f5',
    'bg_panel': '#e8e8e8',
    'bg_widget': '#ffffff',
    'bg_button': '#ffffff',
    'accent': '#2c6fb0',
}

_DARK_COLORS = {
    'bg_main': '#2b2b2b',
    'bg_panel': '#3c3c3c',
    'bg_widget': '#454545',
    'bg_button': '#4a4a4a',
    'accent': '#4a90d9',
}


def _build_ui_config(base=None):
    if base is None:
        theme = APP_CONFIG.get('theme', 'light') if 'APP_CONFIG' in globals() else 'light'
        base = _DARK_COLORS.copy() if theme == 'dark' else _BASE_COLORS.copy()
    bg_main = base['bg_main']
    bg_panel = base['bg_panel']
    bg_widget = base['bg_widget']
    bg_button = base['bg_button']
    accent = base['accent']

    return {
        'font_family': 'PingFang SC',
        'font_size_normal': 11,
        'font_size_small': 10,
        'font_size_title': 13,

        'bg_main': bg_main,
        'bg_panel': bg_panel,
        'bg_widget': bg_widget,
        'bg_button': bg_button,
        'bg_button_hover': _auto_hover_on(bg_button),
        'bg_selected': _auto_selected_on(bg_main),

        'text_normal': _auto_text_on(bg_widget),
        'text_label': _auto_label_on(bg_main),
        'text_group': _auto_label_on(bg_main),
        'text_placeholder': _auto_label_on(bg_main),
        'text_disabled': '#666666',
        'text_menu': _auto_text_on(bg_panel),

        'border_color': _auto_border_on(bg_widget),
        'border_focus': accent,
        'accent': accent,

        'combo_min_width': 200,
        'combo_small_width': 70,
        'spin_min_width': 100,
        'button_min_width': 80,
        'button_min_height': 28,
        'list_widget_height': 160,
        'label_min_height': 22,

        'padding_h': 8,
        'padding_v': 5,
        'spacing': 8,
        'group_margin_top': 14,
        'group_padding': 10,
    }


# ---------- 应用配置 ----------
_APP_DEFAULTS = {
    'theme': 'light',
    'recent_files': [],
    'max_recent_files': 10,
    'default_data_dir': str(Path.home()),
    'default_export_dir': str(Path.home()),
    'language': 'zh_CN',
    'enable_logging': True,
    'log_level': 'INFO',
    'log_file': 'rs_geology.log',
    'max_cache_mb': 512,
    'default_figure_dpi': 150,
    'enable_multicore': True,
}


 # ---------- 加载/保存用户配置 ----------
# 优先使用当前工作目录下的 .rs_geology，便于沙箱/无权限环境；
# 若不可写再回退到用户主目录。
def _resolve_config_dir() -> Path:
    candidates = [Path.cwd() / '.rs_geology', Path.home() / '.rs_geology']
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            test_file = candidate / '.write_test'
            with open(test_file, 'a', encoding='utf-8'):
                pass
            try:
                test_file.unlink(missing_ok=True)
            except (OSError, SystemExit):
                # 受限/沙箱环境下删除自检临时文件可能被安全拦截；
                # 这只是清理动作，不应影响配置目录解析
                pass
            return candidate
        except (PermissionError, OSError):
            continue
    # 若全部不可写，则返回 cwd 下的目录，由后续调用自行处理异常
    return candidates[0]


_CONFIG_DIR = _resolve_config_dir()
_CONFIG_FILE = _CONFIG_DIR / 'settings.json'


def _load_user_config():
    if _CONFIG_FILE.exists():
        try:
            with open(_CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_user_config(cfg):
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(_CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


_USER_CONFIG = _load_user_config()
APP_CONFIG = {**_APP_DEFAULTS, **_USER_CONFIG}
UI_CONFIG = _build_ui_config()


def reload_config():
    global APP_CONFIG, UI_CONFIG
    APP_CONFIG = {**_APP_DEFAULTS, **_load_user_config()}
    UI_CONFIG = _build_ui_config()
    LOG_CONFIG['handlers']['file']['filename'] = str(_CONFIG_DIR / APP_CONFIG.get('log_file', 'rs_geology.log'))
    LOG_CONFIG['loggers']['rs_geology']['level'] = APP_CONFIG.get('log_level', 'INFO')
    setup_logging()


def save_config():
    _save_user_config(APP_CONFIG)


# ---------- 日志配置 ----------
LOG_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'level': 'INFO',
            'formatter': 'standard',
        },
        'file': {
            'class': 'logging.FileHandler',
            'filename': str(_CONFIG_DIR / APP_CONFIG.get('log_file', 'rs_geology.log')),
            'level': 'DEBUG',
            'formatter': 'standard',
            'encoding': 'utf-8',
        },
    },
    'loggers': {
        'rs_geology': {
            'level': APP_CONFIG.get('log_level', 'INFO'),
            'handlers': ['console', 'file'],
            'propagate': False,
        },
    },
}


def setup_logging():
    import copy
    log_dir = _CONFIG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(LOG_CONFIG)
    try:
        # 预测试日志文件是否可写
        test_path = log_dir / APP_CONFIG.get('log_file', 'rs_geology.log')
        with open(test_path, 'a', encoding='utf-8'):
            pass
        logging.config.dictConfig(config)
    except (PermissionError, OSError):
        # 无权限时仅使用控制台日志
        config['handlers'] = {
            'console': config['handlers']['console']
        }
        config['loggers']['rs_geology']['handlers'] = ['console']
        logging.config.dictConfig(config)
        logging.getLogger('rs_geology').warning("日志文件无写入权限，已切换为控制台日志")
