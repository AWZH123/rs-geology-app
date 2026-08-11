# -*- coding: utf-8 -*-
"""批次②：任务向导对话框测试（轻量，避免实例化 QWidget）。"""

import types
import matplotlib
matplotlib.use('Agg')
from unittest import mock

import pytest


def _make_dialog(template_key='comprehensive_prediction_trinity', sample=True, out='outputs/_wiztest'):
    from rs_geology.gui.widgets.wizard_dialog import WizardDialog

    class _Combo:
        def __init__(self, key):
            self._k = key
        def currentData(self):
            return self._k

    class _Edit:
        def __init__(self, v):
            self._v = v
        def text(self):
            return self._v

    class _Radio:
        def __init__(self, checked):
            self._c = checked
        def isChecked(self):
            return self._c

    dlg = WizardDialog.__new__(WizardDialog)
    dlg.combo_template = _Combo(template_key)
    dlg.edit_out = _Edit(out)
    dlg.edit_folder = _Edit('')
    dlg.radio_sample = _Radio(sample)
    dlg.radio_folder = _Radio(not sample)
    dlg.main_window = None
    dlg.text_log = types.SimpleNamespace(append=lambda *a, **k: None)
    return dlg


def test_wizard_trinity_template_runs():
    dlg = _make_dialog('comprehensive_prediction_trinity', sample=True)
    calls = {}
    import rs_geology.gui.widgets.wizard_dialog as wmod
    orig_build = wmod.build_workflow

    def fake_build(name, inputs=None):
        calls['template'] = name
        calls['inputs'] = inputs
        wf = orig_build(name, inputs)
        wf.run = lambda progress_callback=None: types.SimpleNamespace(variables={'trinity_map': None})
        calls['wf'] = wf
        return wf

    with mock.patch.object(wmod, 'build_workflow', fake_build):
        dlg._run()
    assert calls['template'] == 'comprehensive_prediction_trinity'
    assert calls['inputs']['output_dir'] == 'outputs/_wiztest'
    # trinity 模板用示例数据但不应触发 sample 生成（走 load_simulated）
    assert 'folder' not in calls['wf'].inputs


def test_wizard_injects_sample_folder_for_non_trinity():
    import pathlib
    dlg = _make_dialog('hydrothermal_alteration', sample=True, out='outputs/_wiztest2')
    calls = {}
    import rs_geology.gui.widgets.wizard_dialog as wmod
    orig_build = wmod.build_workflow

    def fake_build(name, inputs=None):
        wf = orig_build(name, inputs)
        wf.run = lambda progress_callback=None: types.SimpleNamespace(variables={})
        calls['wf'] = wf
        return wf

    with mock.patch.object(wmod, 'build_workflow', fake_build), \
         mock.patch('rs_geology.core.sample_data.generate_sample_data_package',
                    return_value={'raster': pathlib.Path('/fake/sample_landsat.tif')}), \
         mock.patch('rs_geology.gui.widgets.wizard_dialog.QMessageBox.critical'):
        dlg._run()
    assert calls['wf'].inputs.get('folder') == '/fake'
