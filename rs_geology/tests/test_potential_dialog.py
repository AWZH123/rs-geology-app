# -*- coding: utf-8 -*-
import types
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.potential_dialog import PotentialFieldDialog
from rs_geology.core.geophysics.potential import vertical_derivative, tilt_derivative


class MockMainWindow:
    def __init__(self):
        self.evidence_layers = {
            'mag_field': np.random.default_rng(2).normal(size=(24, 24)),
        }
        self.evidence_grid = types.SimpleNamespace(resolution=250.0)
        self.deposit_grid = None
        self.deposit_points = None
        self.deposit_mask = None
        self.ml_text = types.SimpleNamespace(setText=lambda *a, **k: None)
        self.canvas = types.SimpleNamespace(display_index=lambda *a, **k: None)
        self.ml_controller = None
        self.last_potential_field = None
        self.last_potential_fig = None

    def _add_layer(self, *a, **k):
        pass

    class _Combo:
        def selectedItems(self):
            return []
    combo_raster_features = _Combo()


@pytest.fixture
def mw():
    m = MockMainWindow()
    m.ml_controller = MLController(m)
    m.ml_controller._show_figure_dialog = lambda fig, title='': setattr(m, 'last_potential_fig', fig) or fig
    return m


def test_controller_run_potential_vdr(mw):
    arr = mw.evidence_layers['mag_field']
    mw.ml_controller.run_potential_field('vdr', arr, height=300.0)
    assert mw.last_potential_field is not None
    assert mw.last_potential_field['op'] == 'vdr'
    assert mw.last_potential_field['result'].shape == (24, 24)
    assert mw.last_potential_fig is not None


def test_controller_run_potential_tdr(mw):
    arr = mw.evidence_layers['mag_field']
    mw.ml_controller.run_potential_field('tdr', arr)
    assert mw.last_potential_field['op'] == 'tdr'


def test_potential_dialog_opens_and_runs(mw):
    dlg = PotentialFieldDialog(mw)
    assert dlg.windowTitle() == '重磁位场变换'
    dlg.combo_op.setCurrentText('垂向导数(VDR)')
    dlg.spin_h.setValue(300)
    dlg._run()
    assert mw.last_potential_field is not None
    assert mw.last_potential_field['op'] == 'vdr'
