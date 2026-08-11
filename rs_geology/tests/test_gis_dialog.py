# -*- coding: utf-8 -*-
import types
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

geopandas = pytest.importorskip('geopandas')
import geopandas as gpd
from shapely.geometry import Polygon, Point
from PyQt5.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from rs_geology.gui.controllers.ml_controller import MLController
from rs_geology.gui.widgets.gis_dialog import GisOverlayDialog


def _units():
    return gpd.GeoDataFrame({
        'unit': ['A', 'B'],
        'geometry': [
            Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
            Polygon([(5, 0), (10, 0), (10, 5), (5, 5)]),
        ],
    })


def _minerals():
    return gpd.GeoDataFrame({
        'id': list(range(5)),
        'val': [0.8, 0.3, 0.9, 0.5, 0.6],
        'geometry': [Point(x, y) for x, y in [(2, 2), (3, 4), (7, 1), (9, 4), (6, 2)]],
    })


class MockMainWindow:
    def __init__(self):
        self.vector_layers = {'units': _units(), 'minerals': _minerals()}
        self.ml_text = types.SimpleNamespace(setText=lambda *a, **k: None)
        self.canvas = types.SimpleNamespace(display_index=lambda *a, **k: None)
        self.ml_controller = None
        self.last_gis_overlay = None
        self.last_gis_fig = None

    def _add_layer(self, *a, **k):
        pass


@pytest.fixture
def mw():
    m = MockMainWindow()
    m.ml_controller = MLController(m)
    m.ml_controller._show_figure_dialog = lambda fig, title='': setattr(m, 'last_gis_fig', fig) or fig
    return m


def test_controller_gis_exclusivity(mw):
    mw.ml_controller.run_gis_overlay('exclusivity', mw.vector_layers['units'],
                                    mw.vector_layers['minerals'], unit_col='unit', value_col='val')
    assert mw.last_gis_overlay is not None
    assert mw.last_gis_overlay['op'] == 'exclusivity'
    res = mw.last_gis_overlay['result']
    assert res['A']['count'] == 2 and res['B']['count'] == 3


def test_controller_gis_intersection(mw):
    mw.ml_controller.run_gis_overlay('intersection', mw.vector_layers['units'],
                                    mw.vector_layers['minerals'])
    assert mw.last_gis_overlay['op'] == 'intersection'
    assert hasattr(mw.last_gis_overlay['result'], 'geometry')


def test_gis_dialog_opens_and_runs(mw):
    dlg = GisOverlayDialog(mw)
    assert dlg.windowTitle() == 'GIS 叠置分析'
    dlg.combo_a.setCurrentText('units')
    dlg.combo_b.setCurrentText('minerals')
    dlg.combo_op.setCurrentText('专属性分析（A=单元, B=矿点）')
    dlg._run()
    assert mw.last_gis_overlay is not None
    assert mw.last_gis_overlay['op'] == 'exclusivity'
