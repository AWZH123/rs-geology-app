# -*- coding: utf-8 -*-
import numpy as np

from rs_geology.core.ml.trinity import (
    trinity_roles_default, categorize_evidence, validate_trinity_roles,
    weighted_trinity_map, plot_trinity, ROLE_KEYS, GEOLOGICAL_BODY,
    STRUCTURAL_PLANE, MINERALIZATION_MARKER,
)


def _layers():
    rng = np.random.RandomState(0)
    return {
        '侵入岩体': rng.rand(10, 10),
        '断裂密度': rng.rand(10, 10),
        '羟基蚀变': rng.rand(10, 10),
        '铁染异常': rng.rand(10, 10),
    }


def test_default_roles():
    roles = trinity_roles_default(list(_layers().keys()))
    assert roles['侵入岩体'] == GEOLOGICAL_BODY
    assert roles['断裂密度'] == STRUCTURAL_PLANE
    assert roles['羟基蚀变'] == MINERALIZATION_MARKER


def test_categorize():
    layers = _layers()
    roles = trinity_roles_default(list(layers.keys()))
    cat = categorize_evidence(layers, roles)
    assert set(cat[GEOLOGICAL_BODY]) == {'侵入岩体'}
    assert set(cat[STRUCTURAL_PLANE]) == {'断裂密度'}


def test_validate_missing():
    assert validate_trinity_roles(['a', 'b'], {}) == ['a', 'b']
    assert validate_trinity_roles(['a'], {'a': GEOLOGICAL_BODY}) == []


def test_weighted_map_range_shape():
    layers = _layers()
    roles = trinity_roles_default(list(layers.keys()))
    res = weighted_trinity_map(layers, roles)
    m = res['trinity_map']
    assert m.shape == (10, 10)
    assert m.min() >= 0.0 and m.max() <= 1.0
    assert res['info']['n_layers'] == 4
    assert res['info']['n_body'] == 1
    assert set(res['category_maps'].keys()) == set(ROLE_KEYS)


def test_plot_returns_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.figure
    import matplotlib.pyplot as plt
    layers = _layers()
    roles = trinity_roles_default(list(layers.keys()))
    res = weighted_trinity_map(layers, roles)
    fig = plot_trinity(res)
    assert isinstance(fig, matplotlib.figure.Figure)
    plt.close(fig)
