# -*- coding: utf-8 -*-
"""自定义矿物指数插件测试：表达式校验 + 固化/热加载/删除 + 复位。"""
import json
from pathlib import Path

import pytest

from rs_geology.core.rs_algorithms.indices import IndexLibrary


@pytest.fixture(autouse=True)
def _isolate_plugin_dir(tmp_path, monkeypatch):
    """把用户插件目录重定向到临时目录，并复位内置指数，避免污染真实环境。"""
    monkeypatch.setattr(IndexLibrary, 'get_user_plugin_dir',
                        classmethod(lambda cls: Path(tmp_path)))
    IndexLibrary.reset_builtins()
    yield
    IndexLibrary.reset_builtins()


# ---------------------------------------------------------------- 词表
def test_band_vocab_present():
    for src in ['Landsat 8/9 OLI', 'Landsat 7 ETM+', 'Landsat 5 TM',
                'Sentinel-2 MSI', 'ASTER', 'WorldView']:
        assert src in IndexLibrary.BAND_VOCAB
        assert len(IndexLibrary.BAND_VOCAB[src]) > 0
    # ASTER 应覆盖 B1..B14
    assert set(IndexLibrary.BAND_VOCAB['ASTER']) >= {f'B{i}' for i in range(1, 15)}
    # Sentinel-2 含 B8A
    assert 'B8A' in IndexLibrary.BAND_VOCAB['Sentinel-2 MSI']


# ---------------------------------------------------------------- 校验
def test_validate_ok_simple():
    d = IndexLibrary.validate_index_expr('B4 / B3', source='Landsat 8/9 OLI')
    assert d['ok'] is True
    assert set(d['referenced_bands']) == {'B3', 'B4'}


def test_validate_ok_functions():
    d = IndexLibrary.validate_index_expr('sqrt(B5 / B4)', source='ASTER')
    assert d['ok'] is True
    assert set(d['referenced_bands']) == {'B4', 'B5'}


def test_validate_ok_no_source_loose():
    # 不指定 source 时仅宽松校验 B<数字>
    d = IndexLibrary.validate_index_expr('(B5 + B7) / B6')
    assert d['ok'] is True


def test_validate_bad_band_for_source():
    # B2 属于 ASTER 词表（ASTER 有 B1..B14），但 B99 不在
    d = IndexLibrary.validate_index_expr('B4 / B99', source='ASTER')
    assert d['ok'] is False
    assert 'B99' in d['error']


def test_validate_syntax_error():
    d = IndexLibrary.validate_index_expr('B4 /', source='ASTER')
    assert d['ok'] is False
    assert '语法' in d['error']


def test_validate_disallowed_func():
    d = IndexLibrary.validate_index_expr('__import__("os")', source=None)
    assert d['ok'] is False
    assert '白名单' in d['error']


def test_validate_disallowed_subscript():
    d = IndexLibrary.validate_index_expr('B4[0] / B3', source=None)
    assert d['ok'] is False


def test_validate_no_band():
    d = IndexLibrary.validate_index_expr('1 + 2', source=None)
    assert d['ok'] is False
    assert '未引用' in d['error']


def test_validate_whitespace_trimmed():
    d = IndexLibrary.validate_index_expr('  B6 / B4  ', source='ASTER')
    assert d['ok'] is True


# ---------------------------------------------------------------- 固化/加载
def test_write_and_hotload():
    p = IndexLibrary.write_plugin_index(
        'study_alunite', 'B6 / B4', '研究区明矾石', 'desc', ['ASTER'])
    assert p.exists()
    data = json.loads(p.read_text(encoding='utf-8'))
    assert data['study_alunite']['expr'] == 'B6 / B4'

    # 写入后内存尚未加载，需 reload
    assert IndexLibrary.get_def('study_alunite') is None
    IndexLibrary.reload_plugins(reset=True)
    assert IndexLibrary.get_def('study_alunite')['expr'] == 'B6 / B4'
    # 出现在 ASTER 列表中
    assert any(k == 'study_alunite' for k, _, _ in IndexLibrary.list_indices('ASTER'))


def test_overwrite_guard():
    IndexLibrary.write_plugin_index('p', 'B6 / B4', '', '', ['ASTER'])
    # 不覆盖应报错
    with pytest.raises(ValueError):
        IndexLibrary.write_plugin_index('p', 'B6 / B5', '', '', ['ASTER'], overwrite=False)
    # 覆盖应成功
    IndexLibrary.write_plugin_index('p', 'B6 / B5', '', '', ['ASTER'], overwrite=True)
    IndexLibrary.reload_plugins(reset=True)
    assert IndexLibrary.get_def('p')['expr'] == 'B6 / B5'


def test_validate_rejects_on_write():
    with pytest.raises(ValueError):
        IndexLibrary.write_plugin_index('bad', 'B4 / B99', '', '', ['ASTER'])


def test_list_plugin_indices():
    IndexLibrary.write_plugin_index('a', 'B6 / B4', '', '', ['ASTER'])
    IndexLibrary.write_plugin_index('b', 'B7 / B6', '', '', ['ASTER'])
    lst = IndexLibrary.list_plugin_indices()
    keys = {k for k, _, _ in lst}
    assert keys == {'a', 'b'}


def test_remove_plugin_index():
    IndexLibrary.write_plugin_index('p', 'B6 / B4', '', '', ['ASTER'])
    IndexLibrary.reload_plugins(reset=True)
    assert IndexLibrary.get_def('p') is not None
    ok = IndexLibrary.remove_plugin_index('p')
    assert ok is True
    # 内存同步复位
    assert IndexLibrary.get_def('p') is None
    assert not any(k == 'p' for k, _, _ in IndexLibrary.list_indices('ASTER'))


def test_remove_nonexistent():
    assert IndexLibrary.remove_plugin_index('nope') is False


# ---------------------------------------------------------------- 复位
def test_reset_builtins():
    # 注册一个运行时指数，再复位应清除
    IndexLibrary.register_index('runtime_x', 'B4 / B3', 'x')
    assert IndexLibrary.get_def('runtime_x') is not None
    IndexLibrary.reset_builtins()
    assert IndexLibrary.get_def('runtime_x') is None
    # 内置仍在
    assert IndexLibrary.get_def('ndvi') is not None


def test_reload_with_reset_clears_stale():
    IndexLibrary.write_plugin_index('p', 'B6 / B4', '', '', ['ASTER'])
    IndexLibrary.reload_plugins(reset=True)
    assert IndexLibrary.get_def('p') is not None
    # 删除文件后 reset 重载，内存应无 p
    for f in Path(IndexLibrary.get_user_plugin_dir()).glob('*.json'):
        f.unlink()
    IndexLibrary.reload_plugins(reset=True)
    assert IndexLibrary.get_def('p') is None
