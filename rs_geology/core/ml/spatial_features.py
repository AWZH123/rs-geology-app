# -*- coding: utf-8 -*-
"""
多尺度空间特征工程
- 到点/线/多边形的距离
- 缓冲区二值图
- 局部密度图
- 用于成矿预测的特征构建
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger('rs_geology')


def _coords_to_pixels(coords: np.ndarray, transform) -> np.ndarray:
    """将地理坐标转为像素坐标（列，行）。"""
    import rasterio.transform
    cols, rows = rasterio.transform.rowcol(transform, coords[:, 0], coords[:, 1])
    return np.column_stack([cols, rows])


def distance_transform_from_mask(mask: np.ndarray, pixel_size: float = 1.0) -> np.ndarray:
    """
    对二值掩膜计算距离变换。
    mask: True/1 表示特征所在位置
    返回每个像元到最近特征的距离（与 mask 同单位）。
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        raise ImportError("距离变换需要 scipy")

    binary = np.isfinite(mask) & (mask > 0)
    dist = distance_transform_edt(~binary)
    return dist * pixel_size


def rasterize_points(coords: np.ndarray, shape: Tuple[int, int],
                     transform=None) -> np.ndarray:
    """将点坐标栅格化为二值图。"""
    raster = np.zeros(shape, dtype=np.uint8)
    if coords.size == 0:
        return raster
    if transform is not None:
        pixels = _coords_to_pixels(coords, transform)
    else:
        pixels = coords.astype(int)
    cols = pixels[:, 0]
    rows = pixels[:, 1]
    valid = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    raster[rows[valid], cols[valid]] = 1
    return raster


def rasterize_lines(lines: List[np.ndarray], shape: Tuple[int, int],
                    transform=None) -> np.ndarray:
    """
    将线段列表栅格化为二值图。
    lines: 每条线为 Nx2 坐标数组
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("线段栅格化需要 opencv-python")

    raster = np.zeros(shape, dtype=np.uint8)
    for line in lines:
        if transform is not None:
            pixels = _coords_to_pixels(line, transform)
        else:
            pixels = line.astype(int)
        for i in range(len(pixels) - 1):
            p1 = tuple(pixels[i])
            p2 = tuple(pixels[i + 1])
            cv2.line(raster, p1, p2, 1, thickness=1)
    return raster


def point_density(coords: np.ndarray, shape: Tuple[int, int],
                  radius: float, transform=None,
                  normalize: bool = True) -> np.ndarray:
    """
    计算点要素的局部密度图。
    radius: 搜索半径（像素单位，若 transform 提供则为地理单位）
    normalize: 是否除以圆面积得到点密度
    """
    raster = rasterize_points(coords, shape, transform)
    try:
        from scipy.ndimage import uniform_filter
    except ImportError:
        raise ImportError("密度计算需要 scipy")

    if transform is not None:
        # 将地理半径转为像素半径（近似取平均分辨率）
        pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
        radius_px = int(radius / pixel_size)
    else:
        radius_px = int(radius)

    radius_px = max(1, radius_px)
    kernel_size = 2 * radius_px + 1
    density = uniform_filter(raster.astype(np.float32), size=kernel_size, mode='constant')
    if normalize:
        circle_area = np.pi * radius_px * radius_px
        density = density / max(circle_area, 1)
    return density


def line_density(lines: List[np.ndarray], shape: Tuple[int, int],
                 radius: float, transform=None,
                 normalize: bool = True) -> np.ndarray:
    """计算线要素的局部密度图。"""
    raster = rasterize_lines(lines, shape, transform)
    try:
        from scipy.ndimage import uniform_filter
    except ImportError:
        raise ImportError("密度计算需要 scipy")

    if transform is not None:
        pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
        radius_px = int(radius / pixel_size)
    else:
        radius_px = int(radius)

    radius_px = max(1, radius_px)
    kernel_size = 2 * radius_px + 1
    density = uniform_filter(raster.astype(np.float32), size=kernel_size, mode='constant')
    if normalize:
        circle_area = np.pi * radius_px * radius_px
        density = density / max(circle_area, 1)
    return density


def buffer_zone(coords_or_mask: Union[np.ndarray, List[np.ndarray]],
                shape: Tuple[int, int],
                radius: float,
                transform=None,
                geometry_type: str = 'points') -> np.ndarray:
    """
    生成缓冲区二值图。
    geometry_type: 'points', 'lines', 'mask'
    radius: 缓冲半径（地理单位或像素单位）
    """
    if geometry_type == 'mask':
        mask = coords_or_mask
    elif geometry_type == 'points':
        mask = rasterize_points(coords_or_mask, shape, transform)
    elif geometry_type == 'lines':
        mask = rasterize_lines(coords_or_mask, shape, transform)
    else:
        raise ValueError(f"未知几何类型: {geometry_type}")

    try:
        from scipy.ndimage import binary_dilation
    except ImportError:
        raise ImportError("缓冲区计算需要 scipy")

    if transform is not None:
        pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
        radius_px = int(radius / pixel_size)
    else:
        radius_px = int(radius)

    radius_px = max(1, radius_px)
    # 创建圆形结构元
    y, x = np.ogrid[-radius_px:radius_px+1, -radius_px:radius_px+1]
    structure = x * x + y * y <= radius_px * radius_px
    return binary_dilation(mask > 0, structure=structure).astype(np.uint8)


def distance_to_features(coords_or_mask: Union[np.ndarray, List[np.ndarray]],
                         shape: Tuple[int, int],
                         transform=None,
                         geometry_type: str = 'points',
                         pixel_size: float = 1.0) -> np.ndarray:
    """
    计算到最近特征的距离图。
    geometry_type: 'points', 'lines', 'mask'
    """
    if geometry_type == 'mask':
        mask = coords_or_mask
    elif geometry_type == 'points':
        mask = rasterize_points(coords_or_mask, shape, transform)
    elif geometry_type == 'lines':
        mask = rasterize_lines(coords_or_mask, shape, transform)
    else:
        raise ValueError(f"未知几何类型: {geometry_type}")

    if transform is not None:
        pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
    return distance_transform_from_mask(mask, pixel_size)


def build_spatial_feature_stack(shape: Tuple[int, int],
                                transform=None,
                                features: List[Dict] = None) -> Dict[str, np.ndarray]:
    """
    根据配置批量生成空间特征图层。
    features 配置示例：
    [
      {'name': 'dist_to_fault', 'type': 'distance', 'geometry_type': 'lines', 'data': lines},
      {'name': 'fault_density_1km', 'type': 'density', 'geometry_type': 'lines', 'data': lines, 'radius': 1000},
      {'name': 'intrusion_buffer', 'type': 'buffer', 'geometry_type': 'mask', 'data': mask, 'radius': 2000},
    ]
    """
    if features is None:
        features = []
    stack = {}
    for cfg in features:
        name = cfg['name']
        ftype = cfg['type']
        geom_type = cfg.get('geometry_type', 'points')
        data = cfg['data']
        radius = cfg.get('radius', 1.0)

        if ftype == 'distance':
            stack[name] = distance_to_features(data, shape, transform, geom_type)
        elif ftype == 'density':
            if geom_type == 'points':
                stack[name] = point_density(data, shape, radius, transform)
            elif geom_type == 'lines':
                stack[name] = line_density(data, shape, radius, transform)
            else:
                raise ValueError(f"密度计算不支持几何类型: {geom_type}")
        elif ftype == 'buffer':
            stack[name] = buffer_zone(data, shape, radius, transform, geom_type)
        else:
            raise ValueError(f"未知特征类型: {ftype}")
        logger.info(f"空间特征 {name} 生成完成")
    return stack
