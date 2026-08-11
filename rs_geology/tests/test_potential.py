# -*- coding: utf-8 -*-
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest


def _gaussian_bump(shape=(40, 40), center=(20, 20), sigma=2.0, amp=1.0):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = (xx - center[1]) ** 2 + (yy - center[0]) ** 2
    return amp * np.exp(-d2 / (2 * sigma ** 2))


def test_vertical_derivative_of_horizontal_ramp_is_zero():
    from rs_geology.core.geophysics.potential import vertical_derivative
    H, W = 32, 32
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    # 周期场（在边界无跳变，FFT 精确），z 方向为常数 → 垂直导数应≈0
    field = np.sin(2 * np.pi * xx / W) * np.sin(2 * np.pi * yy / H)
    vdr = vertical_derivative(field, grid=None, order=1)
    assert np.abs(vdr).max() < 1e-6


def test_upward_continue_smooths():
    from rs_geology.core.geophysics.potential import upward_continue
    field = _gaussian_bump(sigma=1.5)
    up = upward_continue(field, grid=None, height=300.0)
    assert up.shape == field.shape
    # 向上延拓压制高频：方差应减小
    assert np.std(up) < np.std(field)
    # 能量守恒（均值附近）大致保持
    assert abs(np.mean(up) - np.mean(field)) < 0.1


def test_reduce_to_pole_identity_at_vertical():
    from rs_geology.core.geophysics.potential import reduce_to_pole
    field = _gaussian_bump(center=(15, 15), sigma=3.0)
    rtp = reduce_to_pole(field, grid=None, inc=90.0, dec=0.0, mag_inc=90.0, mag_dec=0.0)
    # 垂直磁化下 RTP 应近似恒等
    assert np.allclose(rtp, field, atol=1e-6)


def test_tilt_derivative_range():
    from rs_geology.core.geophysics.potential import tilt_derivative
    field = _gaussian_bump(center=(20, 20), sigma=3.0)
    tdr = tilt_derivative(field, grid=None)
    assert tdr.shape == field.shape
    assert tdr.min() >= -90.0 - 1e-6
    assert tdr.max() <= 90.0 + 1e-6
    # 中心（接触带/极大值）附近 TDR 接近 0
    assert abs(tdr[20, 20]) < 15.0


def test_downward_continue_roundtrip():
    from rs_geology.core.geophysics.potential import upward_continue, downward_continue
    field = _gaussian_bump(center=(20, 20), sigma=6.0)
    # 高度以像素为单位（dx=1），取较小值避免波数溢出
    up = upward_continue(field, grid=None, height=2.0)
    back = downward_continue(up, grid=None, height=2.0, alpha=0.02)
    err = np.mean(np.abs(back - field))
    assert err < 0.3 * np.max(np.abs(field))
