# -*- coding: utf-8 -*-
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest

from rs_geology.config import config as cfg_module


def test_default_export_dir_exists():
    assert 'default_export_dir' in cfg_module.APP_CONFIG
    assert 'default_data_dir' in cfg_module.APP_CONFIG


def test_ui_config_has_required_keys():
    required = ['bg_main', 'bg_panel', 'bg_widget', 'accent', 'text_normal', 'border_color']
    for key in required:
        assert key in cfg_module.UI_CONFIG


def test_theme_switch(tmp_path, monkeypatch):
    # 避免污染真实配置
    monkeypatch.setattr(cfg_module, '_CONFIG_FILE', tmp_path / 'settings.json')
    old_theme = cfg_module.APP_CONFIG.get('theme')
    cfg_module.APP_CONFIG['theme'] = 'dark'
    cfg_module.save_config()
    cfg_module.reload_config()
    assert cfg_module.APP_CONFIG['theme'] == 'dark'
    assert cfg_module.UI_CONFIG['bg_main'] == '#2b2b2b'
    # 恢复
    cfg_module.APP_CONFIG['theme'] = old_theme or 'light'
    cfg_module.save_config()
    cfg_module.reload_config()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
