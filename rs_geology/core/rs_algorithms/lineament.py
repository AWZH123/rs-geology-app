# -*- coding: utf-8 -*-
"""
线性构造提取
- 边缘检测 + 骨架化
- Hough 变换提取线段
- 方位角统计与玫瑰图
"""

import numpy as np
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger('rs_geology')


def lineament_extraction(rs_data, band: Optional[str] = None, method: str = 'canny',
                         low_threshold: float = 0.05, high_threshold: float = 0.15,
                         sigma: float = 1.0) -> np.ndarray:
    """
    提取线性构造二值图。
    返回单像素宽的骨架图。band 为空时按 SWIR1 语义自动选择。
    """
    try:
        from scipy import ndimage
        from skimage import feature, morphology
    except ImportError:
        raise ImportError("需要 scipy 和 scikit-image")

    band = band or rs_data.find_band_by_role('swir1') or 'B6'
    img = rs_data.require_band(band)
    img = (img - img.min()) / (img.max() - img.min() + 1e-9)

    if method == 'canny':
        edges = feature.canny(img, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold)
    elif method == 'sobel':
        edges = ndimage.sobel(img)
        edges = edges > np.percentile(np.abs(edges), 95)
    elif method == 'prewitt':
        edges = ndimage.prewitt(img)
        edges = edges > np.percentile(np.abs(edges), 95)
    else:
        raise ValueError(f"不支持的边缘检测方法: {method}")

    skeleton = morphology.skeletonize(edges)
    return skeleton.astype(np.uint8)


def extract_line_segments(skeleton: np.ndarray, min_length: int = 20,
                          line_gap: int = 10, angle_resolution: float = 1.0) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    从骨架图中用概率 Hough 变换提取线段。
    返回 [((r1, c1), (r2, c2)), ...]
    """
    try:
        from skimage.transform import probabilistic_hough_line
    except ImportError:
        raise ImportError("需要 scikit-image")

    lines = probabilistic_hough_line(skeleton, threshold=10, line_length=min_length, line_gap=line_gap)
    # probabilistic_hough_line 返回 ((c1, r1), (c2, r2))，需要转回 (r, c)
    return [((p1[1], p1[0]), (p2[1], p2[0])) for p1, p2 in lines]


def lineament_azimuth(lines: List[Tuple[Tuple[float, float], Tuple[float, float]]]) -> List[float]:
    """计算每条线段的方位角（0-180）。"""
    azimuths = []
    for (r1, c1), (r2, c2) in lines:
        dx = c2 - c1
        dy = r2 - r1
        angle = np.degrees(np.arctan2(dy, dx))
        if angle < 0:
            angle += 180
        azimuths.append(angle)
    return azimuths


def lineament_to_geodataframe(lines: List[Tuple[Tuple[float, float], Tuple[float, float]]],
                              transform=None, crs=None):
    """将线段转为 GeoDataFrame。"""
    try:
        import geopandas as gpd
        import shapely.geometry as geom
    except ImportError:
        raise ImportError("需要 geopandas 和 shapely")

    features = []
    for (r1, c1), (r2, c2) in lines:
        if transform is not None:
            x1, y1 = transform * (c1, r1)
            x2, y2 = transform * (c2, r2)
        else:
            x1, y1, x2, y2 = c1, r1, c2, r2
        line = geom.LineString([(x1, y1), (x2, y2)])
        features.append({'geometry': line, 'azimuth': lineament_azimuth([((r1, c1), (r2, c2))])[0], 'length': line.length})
    return gpd.GeoDataFrame(features, crs=crs)
