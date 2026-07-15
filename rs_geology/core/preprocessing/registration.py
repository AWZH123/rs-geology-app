# -*- coding: utf-8 -*-
"""
图像配准、重投影与统一分辨率
- 多波段数据统一到同一 CRS、分辨率和范围
- 基于特征的自动配准（ORB）
- 重采样到统一形状
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger('rs_geology')


def build_common_profile(profiles: List[dict], resolution: Optional[Tuple[float, float]] = None) -> dict:
    """
    从多个 profile 中推导公共 profile。
    默认选择最大范围（union）、指定或最粗分辨率。
    """
    import rasterio
    from rasterio import Affine
    from rasterio.crs import CRS

    if not profiles:
        raise ValueError("profile 列表为空")

    # 统一 CRS：以第一个为准
    dst_crs = profiles[0].get('crs') or CRS.from_epsg(4326)

    # 计算所有边界并集（在目标 CRS 下）
    bounds_list = []
    for p in profiles:
        crs = p.get('crs') or dst_crs
        transform = p['transform']
        width = p['width']
        height = p['height']
        left, top = transform * (0, 0)
        right, bottom = transform * (width, height)
        bounds = rasterio.warp.transform_bounds(crs, dst_crs, left, bottom, right, top)
        bounds_list.append(bounds)

    union = (
        min(b[0] for b in bounds_list),
        min(b[1] for b in bounds_list),
        max(b[2] for b in bounds_list),
        max(b[3] for b in bounds_list),
    )

    if resolution is None:
        # 使用最粗分辨率（最大像元尺寸），避免重采样放大噪声
        res_list = []
        for p in profiles:
            t = p['transform']
            res_list.append((abs(t.a), abs(t.e)))
        resolution = (max(r[0] for r in res_list), max(r[1] for r in res_list))

    dst_transform = Affine.translation(union[0], union[3]) * Affine.scale(resolution[0], -resolution[1])
    dst_width = max(1, int(np.ceil((union[2] - union[0]) / resolution[0])))
    dst_height = max(1, int(np.ceil((union[3] - union[1]) / resolution[1])))

    profile = profiles[0].copy()
    profile.update({
        'crs': dst_crs,
        'transform': dst_transform,
        'width': dst_width,
        'height': dst_height,
    })
    return profile


def reproject_band_to_profile(src_arr: np.ndarray, src_profile: dict, dst_profile: dict,
                               resampling=None) -> np.ndarray:
    """将单波段数组重投影到目标 profile。"""
    import rasterio
    from rasterio.warp import reproject, Resampling
    if resampling is None:
        resampling = Resampling.bilinear
    dst_arr = np.empty((dst_profile['height'], dst_profile['width']), dtype=np.float32)
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_profile['transform'],
        src_crs=src_profile.get('crs'),
        dst_transform=dst_profile['transform'],
        dst_crs=dst_profile.get('crs'),
        resampling=resampling,
    )
    return dst_arr


def unify_bands_resolution(rs_data, resolution: Optional[Tuple[float, float]] = None,
                            target_crs=None) -> 'RemoteSensingData':
    """
    将 RemoteSensingData 所有波段统一到同一 CRS 和分辨率。
    常用于 Sentinel-2 10m/20m 波段对齐。
    """
    from ..io.rs_data import RemoteSensingData, BandSet, BandInfo
    from rasterio.warp import Resampling

    profiles = [rs_data.profile] * len(rs_data.names)
    dst_profile = build_common_profile(profiles, resolution=resolution)
    if target_crs is not None:
        dst_profile['crs'] = target_crs

    new_bands = {}
    new_infos = {}
    for name, arr in rs_data.bands.items():
        info = rs_data.infos.get(name)
        # 分类/掩膜波段用最近邻，反射率用双线性
        if info and ('class' in name.lower() or 'mask' in name.lower() or 'scl' in name.lower()):
            resampling = Resampling.nearest
        else:
            resampling = Resampling.bilinear
        new_bands[name] = reproject_band_to_profile(arr, rs_data.profile, dst_profile, resampling)
        new_infos[name] = info or BandInfo(name=name)

    bandset = BandSet(bands=new_bands, infos=new_infos, profile=dst_profile,
                      metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_unified')
    new_rs.record_correction('unify_resolution', {
        'resolution': resolution,
        'crs': str(dst_profile.get('crs')),
        'width': dst_profile['width'],
        'height': dst_profile['height'],
    })
    logger.info(f"统一分辨率完成: {dst_profile['width']}x{dst_profile['height']}, "
                f"分辨率 {dst_profile['transform'].a:.2f}x{abs(dst_profile['transform'].e):.2f}")
    return new_rs


def _detect_features(arr: np.ndarray, n_features: int = 500):
    """使用 ORB 检测特征点和描述子。"""
    try:
        import cv2
    except ImportError:
        raise ImportError("自动配准需要 opencv-python: pip install opencv-python")

    img = ((arr - np.nanmin(arr)) / (np.nanmax(arr) - np.nanmin(arr) + 1e-9) * 255).astype(np.uint8)
    orb = cv2.ORB_create(nfeatures=n_features)
    kp, des = orb.detectAndCompute(img, None)
    return kp, des


def _match_features(des1, des2, ratio_thresh: float = 0.75):
    """BFMatcher + Lowe 比率测试匹配特征。"""
    try:
        import cv2
    except ImportError:
        raise ImportError("自动配准需要 opencv-python")

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m_n in matches:
        if len(m_n) == 2 and m_n[0].distance < ratio_thresh * m_n[1].distance:
            good.append(m_n[0])
    return good


def estimate_affine_transform(src_arr: np.ndarray, ref_arr: np.ndarray,
                              n_features: int = 500,
                              ratio_thresh: float = 0.75,
                              min_matches: int = 10) -> Optional[np.ndarray]:
    """
    估计从 src 到 ref 的仿射变换矩阵（2x3）。
    返回 None 表示匹配失败。
    """
    kp1, des1 = _detect_features(src_arr, n_features)
    kp2, des2 = _detect_features(ref_arr, n_features)
    if des1 is None or des2 is None:
        return None
    matches = _match_features(des1, des2, ratio_thresh)
    if len(matches) < min_matches:
        logger.warning(f"匹配点数量不足: {len(matches)} < {min_matches}")
        return None

    try:
        import cv2
    except ImportError:
        raise

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC,
                                              ransacReprojThreshold=3.0)
    if M is None or (inliers is not None and inliers.sum() < min_matches):
        logger.warning("仿射变换估计失败或内点过少")
        return None
    logger.info(f"仿射变换估计成功，内点数: {int(inliers.sum()) if inliers is not None else len(matches)}")
    return M


def warp_array(src_arr: np.ndarray, transform_matrix: np.ndarray,
               output_shape: Tuple[int, int]) -> np.ndarray:
    """用仿射变换矩阵变换数组。"""
    try:
        import cv2
    except ImportError:
        raise ImportError("自动配准需要 opencv-python")

    img = ((src_arr - np.nanmin(src_arr)) / (np.nanmax(src_arr) - np.nanmin(src_arr) + 1e-9) * 255).astype(np.uint8)
    warped = cv2.warpAffine(img, transform_matrix, (output_shape[1], output_shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0)
    return warped.astype(np.float32)


def auto_coregister(rs_data, ref_band_name: Optional[str] = None,
                    band_names: Optional[List[str]] = None,
                    n_features: int = 500,
                    min_matches: int = 10) -> 'RemoteSensingData':
    """
    基于 ORB 特征自动配准指定波段到参考波段。
    返回新的 RemoteSensingData。
    """
    from ..io.rs_data import RemoteSensingData, BandSet, BandInfo

    if ref_band_name is None:
        ref_band_name = rs_data.find_band_by_role('nir') or rs_data.names[0]
    band_names = band_names or rs_data.names

    ref_arr = rs_data.require_band(ref_band_name)
    M = None
    new_bands = {ref_band_name: ref_arr.copy()}
    for name in band_names:
        if name == ref_band_name:
            continue
        arr = rs_data.require_band(name)
        M_band = estimate_affine_transform(arr, ref_arr, n_features=n_features, min_matches=min_matches)
        if M_band is None:
            logger.warning(f"波段 {name} 自动配准失败，保留原数组")
            new_bands[name] = arr.copy()
        else:
            new_bands[name] = warp_array(arr, M_band, ref_arr.shape)
            if M is None:
                M = M_band

    bandset = BandSet(bands=new_bands, infos=rs_data.infos.copy(),
                      profile=rs_data.profile.copy(), metadata=rs_data.metadata.copy())
    new_rs = RemoteSensingData(bandset, source=rs_data.source + '_coregistered')
    new_rs.record_correction('auto_coregister', {
        'ref_band': ref_band_name,
        'bands': band_names,
        'n_features': n_features,
    })
    return new_rs
