# -*- coding: utf-8 -*-
"""
遥感数据统一接口 (重构版)
============================
- 不强制固定 6 波段，按波长/名称管理波段
- 支持分块读取、重投影、辐射定标前置
- 统一的 profile，便于导出 GeoTIFF
"""

import os
import re
import json
import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union, Callable

logger = logging.getLogger('rs_geology')


# ---------- 波段元数据 ----------
@dataclass
class BandInfo:
    name: str                      # 波段名，如 'B4', 'red', 'swir1'
    wavelength: Optional[float] = None  # 中心波长，单位 nm
    width: Optional[float] = None       # 波段宽度，单位 nm
    description: str = ''
    units: str = ''


# ---------- 波段集合 ----------
@dataclass
class BandSet:
    """保存同尺寸、同投影的一组波段数组和元数据。"""
    bands: Dict[str, np.ndarray] = field(default_factory=dict)
    infos: Dict[str, BandInfo] = field(default_factory=dict)
    profile: Dict = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.bands:
            return
        shapes = [arr.shape for arr in self.bands.values()]
        if len(set(shapes)) != 1:
            raise ValueError(f"波段形状不一致: {set(shapes)}")

    @property
    def shape(self) -> Tuple[int, int]:
        if not self.bands:
            return (0, 0)
        return next(iter(self.bands.values())).shape

    @property
    def names(self) -> List[str]:
        return list(self.bands.keys())

    def get_band(self, name: str) -> np.ndarray:
        if name not in self.bands:
            raise KeyError(f"波段 {name} 不存在，可用: {self.names}")
        return self.bands[name]

    def add_band(self, name: str, arr: np.ndarray, info: Optional[BandInfo] = None):
        if self.bands and arr.shape != self.shape:
            raise ValueError(f"新波段形状 {arr.shape} 与现有 {self.shape} 不一致")
        self.bands[name] = arr
        self.infos[name] = info or BandInfo(name=name)

    def subset(self, names: List[str]) -> 'BandSet':
        return BandSet(
            bands={n: self.bands[n] for n in names if n in self.bands},
            infos={n: self.infos[n] for n in names if n in self.infos},
            profile=self.profile.copy(),
            metadata=self.metadata.copy(),
        )

    def stack(self, names: Optional[List[str]] = None) -> np.ndarray:
        names = names or self.names
        return np.stack([self.bands[n] for n in names], axis=0)


# ---------- 常用卫星波段定义 ----------
LANDSAT8_BANDS = {
    'B2': BandInfo('B2', 482, 60, '蓝 Blue', 'nm'),
    'B3': BandInfo('B3', 561, 57, '绿 Green', 'nm'),
    'B4': BandInfo('B4', 654, 37, '红 Red', 'nm'),
    'B5': BandInfo('B5', 865, 28, '近红外 NIR', 'nm'),
    'B6': BandInfo('B6', 1609, 85, '短波红外1 SWIR1', 'nm'),
    'B7': BandInfo('B7', 2201, 186, '短波红外2 SWIR2', 'nm'),
}

LANDSAT7_BANDS = {
    'B1': BandInfo('B1', 479, 61, '蓝 Blue', 'nm'),
    'B2': BandInfo('B2', 561, 57, '绿 Green', 'nm'),
    'B3': BandInfo('B3', 661, 41, '红 Red', 'nm'),
    'B4': BandInfo('B4', 835, 30, '近红外 NIR', 'nm'),
    'B5': BandInfo('B5', 1649, 95, '短波红外1 SWIR1', 'nm'),
    'B7': BandInfo('B7', 2207, 206, '短波红外2 SWIR2', 'nm'),
}

SENTINEL2_BANDS = {
    'B2': BandInfo('B2', 493, 66, '蓝 Blue', 'nm'),
    'B3': BandInfo('B3', 560, 36, '绿 Green', 'nm'),
    'B4': BandInfo('B4', 665, 31, '红 Red', 'nm'),
    'B5': BandInfo('B5', 704, 15, '红边1 Red Edge 1', 'nm'),
    'B6': BandInfo('B6', 741, 15, '红边2 Red Edge 2', 'nm'),
    'B7': BandInfo('B7', 783, 20, '红边3 Red Edge 3', 'nm'),
    'B8': BandInfo('B8', 833, 106, '近红外 NIR', 'nm'),
    'B8A': BandInfo('B8A', 865, 21, '窄近红外 NIR Narrow', 'nm'),
    'B11': BandInfo('B11', 1614, 91, '短波红外1 SWIR1', 'nm'),
    'B12': BandInfo('B12', 2202, 175, '短波红外2 SWIR2', 'nm'),
}

ASTER_BANDS = {
    'B1': BandInfo('B1', 560, 80, '绿 Nadir', 'nm'),
    'B2': BandInfo('B2', 660, 80, '红 Nadir', 'nm'),
    'B3N': BandInfo('B3N', 820, 80, '近红外 Nadir', 'nm'),
    'B3B': BandInfo('B3B', 820, 80, '近红外 Backward', 'nm'),
    'B4': BandInfo('B4', 1650, 100, 'SWIR1', 'nm'),
    'B5': BandInfo('B5', 2165, 70, 'SWIR2', 'nm'),
    'B6': BandInfo('B6', 2205, 70, 'SWIR3', 'nm'),
    'B7': BandInfo('B7', 2260, 70, 'SWIR4', 'nm'),
    'B8': BandInfo('B8', 2330, 70, 'SWIR5', 'nm'),
    'B9': BandInfo('B9', 2395, 90, 'SWIR6', 'nm'),
}

GAOFEN1_BANDS = {
    'B1': BandInfo('B1', 485, 70, '蓝 Blue', 'nm'),
    'B2': BandInfo('B2', 555, 50, '绿 Green', 'nm'),
    'B3': BandInfo('B3', 660, 60, '红 Red', 'nm'),
    'B4': BandInfo('B4', 830, 80, '近红外 NIR', 'nm'),
}

GAOFEN2_BANDS = {
    'B1': BandInfo('B1', 485, 70, '蓝 Blue', 'nm'),
    'B2': BandInfo('B2', 555, 50, '绿 Green', 'nm'),
    'B3': BandInfo('B3', 660, 60, '红 Red', 'nm'),
    'B4': BandInfo('B4', 830, 80, '近红外 NIR', 'nm'),
}

GAOFEN6_BANDS = {
    'B1': BandInfo('B1', 485, 70, '蓝 Blue', 'nm'),
    'B2': BandInfo('B2', 555, 50, '绿 Green', 'nm'),
    'B3': BandInfo('B3', 660, 60, '红 Red', 'nm'),
    'B4': BandInfo('B4', 830, 80, '近红外 NIR', 'nm'),
    'B5': BandInfo('B5', 710, 40, '红边1 Red Edge', 'nm'),
    'B6': BandInfo('B6', 750, 40, '红边2 Red Edge', 'nm'),
    'B7': BandInfo('B7', 950, 50, '紫短波', 'nm'),
    'B8': BandInfo('B8', 1640, 90, '短波红外1 SWIR1', 'nm'),
}

WORLDVIEW3_BANDS = {
    'B1': BandInfo('B1', 425, 40, '海岸 Coastal', 'nm'),
    'B2': BandInfo('B2', 480, 55, '蓝 Blue', 'nm'),
    'B3': BandInfo('B3', 545, 40, '绿 Green', 'nm'),
    'B4': BandInfo('B4', 608, 50, '黄 Yellow', 'nm'),
    'B5': BandInfo('B5', 660, 50, '红 Red', 'nm'),
    'B6': BandInfo('B6', 725, 40, '红边 Red Edge', 'nm'),
    'B7': BandInfo('B7', 832, 90, '近红外 NIR', 'nm'),
}

SATELLITE_PRESETS = {
    'Landsat 8/9 OLI': {
        'bands': LANDSAT8_BANDS,
        'file_pattern': '*_B{band}.TIF',
        'note': '蓝绿红NIR SWIR1 SWIR2',
    },
    'Landsat 7 ETM+': {
        'bands': LANDSAT7_BANDS,
        'file_pattern': '*_B{band}.TIF',
        'note': 'B1-B5/B7 对应蓝/绿/红/NIR/SWIR1/SWIR2',
    },
    'Landsat 5 TM': {
        'bands': LANDSAT7_BANDS,
        'file_pattern': '*_B{band}.TIF',
        'note': 'B1-B5/B7 对应蓝/绿/红/NIR/SWIR1/SWIR2',
    },
    'Sentinel-2 MSI': {
        'bands': SENTINEL2_BANDS,
        'file_pattern': '*_B{band:02d}.jp2',
        'note': '10m/20m 多分辨率，需重采样对齐',
    },
    'ASTER': {
        'bands': ASTER_BANDS,
        'file_pattern': 'AST_{band:02d}.tif',
        'note': 'VNIR+SWIR 14波段，B3N/B3B 可选',
    },
    'GF-1 PMS': {
        'bands': GAOFEN1_BANDS,
        'file_pattern': '*-B{band}.tiff',
        'note': '高分一号四波段蓝/绿/红/近红外',
    },
    'GF-2 PMS': {
        'bands': GAOFEN2_BANDS,
        'file_pattern': '*-B{band}.tiff',
        'note': '高分二号四波段蓝/绿/红/近红外',
    },
    'GF-6 WFV/PMS': {
        'bands': GAOFEN6_BANDS,
        'file_pattern': '*-B{band}.tiff',
        'note': '高分六号八波段含红边与短波红外',
    },
    'WorldView-3': {
        'bands': WORLDVIEW3_BANDS,
        'file_pattern': '*_{band}.tif',
        'note': 'WorldView-3 多光谱海岸/蓝/绿/黄/红/红边/近红外',
    },
}


def _has_rasterio():
    try:
        import rasterio
        return True
    except ImportError:
        return False


def _read_with_rasterio(path: Union[str, Path], band_idx: int = 1):
    import rasterio
    with rasterio.open(path) as src:
        data = src.read(band_idx).astype(np.float32)
        profile = src.profile.copy()
        tags = src.tags(band_idx)
        meta = {
            'crs': src.crs,
            'transform': src.transform,
            'width': src.width,
            'height': src.height,
            'count': src.count,
            'bounds': src.bounds,
            'resolution': src.res,
        }
    return data, profile, meta, tags


def _read_envi_header(hdr_path: Path):
    with open(hdr_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read().lower()

    def get_int(key):
        m = re.search(rf'{key}\s*=\s*(\d+)', text)
        return int(m.group(1)) if m else None

    def get_str(key):
        m = re.search(rf'{key}\s*=\s*\{{([^}}]+)\}}', text, re.DOTALL)
        if m:
            return [x.strip() for x in m.group(1).split(',')]
        m = re.search(rf'{key}\s*=\s*([^\n]+)', text)
        return m.group(1).strip() if m else None

    samples = get_int('samples')
    lines = get_int('lines')
    bands_count = get_int('bands')
    interleave = get_str('interleave') or 'bsq'
    dtype_match = re.search(r'data type\s*=\s*(\d+)', text)
    data_type = int(dtype_match.group(1)) if dtype_match else 4

    envi_dtype = {
        1: np.uint8, 2: np.int16, 3: np.int32, 4: np.float32,
        5: np.float64, 12: np.uint16, 13: np.uint32,
    }
    dtype = envi_dtype.get(data_type, np.float32)

    wavelengths = []
    wl_text = get_str('wavelength')
    if wl_text:
        wavelengths = [float(x) for x in wl_text]

    band_names = get_str('band names') or []
    return samples, lines, bands_count, interleave, dtype, wavelengths, band_names


def _read_envi_data(dat_path: Path, samples, lines, bands_count, interleave, dtype):
    data = np.fromfile(str(dat_path), dtype=dtype)
    interleave = interleave.strip().lower()
    if interleave == 'bsq':
        data = data.reshape(bands_count, lines, samples)
        return {f'b{i + 1}': data[i].astype(np.float32) for i in range(bands_count)}
    elif interleave == 'bil':
        data = data.reshape(lines, bands_count, samples).transpose(1, 0, 2)
        return {f'b{i + 1}': data[i].astype(np.float32) for i in range(bands_count)}
    elif interleave == 'bip':
        data = data.reshape(lines, samples, bands_count).transpose(2, 0, 1)
        return {f'b{i + 1}': data[i].astype(np.float32) for i in range(bands_count)}
    raise ValueError(f"不支持的 ENVI interleave: {interleave}")


# ---------- 主类 ----------
class RemoteSensingData:
    """统一遥感数据源，管理 BandSet、投影、波长信息。"""

    def __init__(self, bandset: BandSet, source: str = 'unknown'):
        self.bandset = bandset
        self.source = source
        self._correction_history = []
        self._qa_band = None
        self._scl_band = None
        self._cloud_mask = None

    # ---- 属性代理 ----
    @property
    def bands(self) -> Dict[str, np.ndarray]:
        return self.bandset.bands

    @property
    def infos(self) -> Dict[str, BandInfo]:
        return self.bandset.infos

    @property
    def names(self) -> List[str]:
        return self.bandset.names

    @property
    def shape(self) -> Tuple[int, int]:
        return self.bandset.shape

    @property
    def profile(self) -> Dict:
        return self.bandset.profile

    @property
    def metadata(self) -> Dict:
        meta = self.bandset.metadata.copy()
        meta['source'] = self.source
        meta['bands'] = self.names
        meta['shape'] = self.shape
        meta['correction_history'] = self._correction_history
        meta['has_qa_band'] = self._qa_band is not None
        meta['has_scl_band'] = self._scl_band is not None
        meta['has_cloud_mask'] = self._cloud_mask is not None
        return meta

    # ---- 云掩膜 ----
    def set_qa_band(self, qa_band: np.ndarray):
        self._qa_band = qa_band

    def set_scl_band(self, scl_band: np.ndarray):
        self._scl_band = scl_band

    def get_cloud_mask(self, **kwargs) -> Optional[np.ndarray]:
        """
        根据已加载的 QA_PIXEL 或 SCL 波段生成云掩膜。
        True 表示可用/无云，False 表示被掩膜。
        """
        if self._cloud_mask is not None and not kwargs:
            return self._cloud_mask
        if self._qa_band is not None:
            from ..preprocessing.cloud_mask import landsat_qa_mask
            return landsat_qa_mask(self._qa_band, **kwargs)
        if self._scl_band is not None:
            from ..preprocessing.cloud_mask import sentinel2_scl_mask
            return sentinel2_scl_mask(self._scl_band, **kwargs)
        return None

    def apply_cloud_mask(self, **kwargs) -> 'RemoteSensingData':
        """应用云掩膜，返回新的 RemoteSensingData。"""
        from ..preprocessing.cloud_mask import apply_mask, cloud_mask_summary
        mask = self.get_cloud_mask(**kwargs)
        if mask is None:
            raise RuntimeError("当前数据未加载 QA_PIXEL 或 SCL 波段，无法应用云掩膜")
        new_rs = apply_mask(self, mask)
        new_rs._cloud_mask = mask.copy()
        new_rs._qa_band = self._qa_band
        new_rs._scl_band = self._scl_band
        new_rs.record_correction('apply_cloud_mask', cloud_mask_summary(mask))
        return new_rs

    # ---- 构造通用 profile ----
    def build_profile(self, count: int = 1, dtype=None, **kwargs) -> Dict:
        if dtype is None:
            dtype = np.float32
        profile = self.profile.copy()
        profile.update({
            'driver': 'GTiff',
            'height': self.shape[0],
            'width': self.shape[1],
            'count': count,
            'dtype': dtype,
            'compress': 'lzw',
            'tiled': True,
            'blockxsize': 256,
            'blockysize': 256,
        })
        profile.update(kwargs)
        return profile

    # ---- 波段查找 ----
    def find_band_by_wavelength(self, target_nm: float, tol_nm: float = 30) -> Optional[str]:
        best, diff = None, 1e9
        for name, info in self.infos.items():
            if info.wavelength is None:
                continue
            d = abs(info.wavelength - target_nm)
            if d < diff and d <= tol_nm:
                diff = d
                best = name
        return best

    def require_band(self, name: str) -> np.ndarray:
        return self.bandset.get_band(name)

    def get_wavelength(self, name: str) -> Optional[float]:
        info = self.infos.get(name)
        return info.wavelength if info else None

    def find_band_by_role(self, role: str) -> Optional[str]:
        """
        按语义角色查找波段，例如 'red'、'nir'、'swir1'。
        优先按中心波长范围匹配，其次按常见波段名回退。
        """
        role = role.lower().strip()
        ranges = {
            'coastal': (400, 450),
            'blue': (450, 515),
            'green': (515, 590),
            'yellow': (590, 620),
            'red': (620, 700),
            'red_edge': (700, 760),
            'nir': (760, 900),
            'narrow_nir': (850, 880),
            'swir1': (1500, 1750),
            'swir2': (2000, 2400),
            'swir3': (2400, 2500),
        }
        # 1. 波长范围匹配
        if role in ranges:
            lo, hi = ranges[role]
            candidates = []
            for name, info in self.infos.items():
                if info.wavelength is None:
                    continue
                if lo <= info.wavelength <= hi:
                    candidates.append((name, info.wavelength))
            if candidates:
                # 取波长最接近范围中值的波段
                mid = (lo + hi) / 2
                candidates.sort(key=lambda x: abs(x[1] - mid))
                return candidates[0][0]

        # 2. 常见名称回退
        name_patterns = {
            'coastal': ['coastal', 'b1'],
            'blue': ['blue', 'b2'],
            'green': ['green', 'b3'],
            'yellow': ['yellow', 'b4'],
            'red': ['red', 'b4'],
            'red_edge': ['red_edge', 'b5', 'b6', 'b7'],
            'nir': ['nir', 'b4', 'b5', 'b8'],
            'narrow_nir': ['b8a'],
            'swir1': ['swir1', 'swir', 'b6', 'b11'],
            'swir2': ['swir2', 'b7', 'b12'],
        }
        patterns = name_patterns.get(role, [role])
        for pattern in patterns:
            for name in self.names:
                if pattern.lower() in name.lower():
                    return name
        return None

    def require_band_by_role(self, role: str) -> np.ndarray:
        name = self.find_band_by_role(role)
        if name is None:
            raise KeyError(f"未找到角色为 '{role}' 的波段，可用: {self.names}")
        return self.require_band(name)

    # ---- 加载入口 ----
    @classmethod
    def from_folder(cls, folder: Union[str, Path], satellite_preset: Optional[str] = None):
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"文件夹不存在: {folder}")

        # 优先 ENVI
        hdrs = list(folder.glob('*.hdr')) + list(folder.rglob('*.hdr'))
        for hdr in hdrs:
            dat = hdr.with_suffix('.dat')
            img = hdr.with_suffix('.img')
            if dat.exists() or img.exists():
                return cls.from_envi(hdr)

        # Landsat MTL
        mtl = list(folder.glob('*MTL*.txt'))
        if mtl:
            return cls.from_landsat(folder)

        # ASTER
        if any((folder / p).exists() for p in ['AST_L1T']):
            return cls.from_aster(folder)

        # Sentinel-2
        if list(folder.rglob('MTD_MSIL*.xml')) or list(folder.rglob('*B0[2-7]*.jp2')):
            return cls.from_sentinel2(folder)

        # 多波段栅格
        multi_exts = ['.tif', '.TIF', '.tiff', '.img', '.bil']
        for ext in multi_exts:
            for f in folder.glob(f'*{ext}'):
                try:
                    return cls.from_multiband_file(f, satellite_preset=satellite_preset)
                except Exception as e:
                    logger.debug(f"尝试多波段文件 {f} 失败: {e}")

        # 单波段集合
        return cls.from_band_files_folder(folder)

    @classmethod
    def from_landsat(cls, folder: Union[str, Path]):
        folder = Path(folder)
        logger.info(f"加载 Landsat 数据: {folder}")

        # 从 MTL 文件识别传感器，决定波段定义
        mtl_files = list(folder.glob('*MTL*.txt'))
        spacecraft = None
        if mtl_files:
            try:
                text = mtl_files[0].read_text(encoding='utf-8', errors='ignore')
                m = re.search(r'SPACECRAFT_ID\s*=\s*"([^"]+)"', text)
                if m:
                    spacecraft = m.group(1)
            except Exception:
                pass

        if spacecraft in ('LANDSAT_8', 'LANDSAT_9'):
            band_defs = LANDSAT8_BANDS
            source = 'Landsat 8/9 OLI'
        elif spacecraft == 'LANDSAT_7':
            band_defs = LANDSAT7_BANDS
            source = 'Landsat 7 ETM+'
        elif spacecraft == 'LANDSAT_5':
            band_defs = LANDSAT7_BANDS
            source = 'Landsat 5 TM'
        else:
            # 无 MTL 时按现有文件推断：有 B2 为 L8/9，否则按 L5/7 处理
            b2_files = list(folder.glob('*_B2.TIF')) + list(folder.glob('*_B2.tif'))
            if b2_files:
                band_defs = LANDSAT8_BANDS
                source = 'Landsat 8/9 OLI'
            else:
                band_defs = LANDSAT7_BANDS
                source = 'Landsat 5/7 TM/ETM+'

        band_files = {}
        infos = {}
        profile = None
        meta = {}
        for name, info in band_defs.items():
            matches = (list(folder.glob(f'*_{name}.TIF')) +
                       list(folder.glob(f'*_{name}.tif')) +
                       list(folder.glob(f'*_{name.lower()}.tif')))
            if not matches:
                continue
            data, prof, m, _ = _read_with_rasterio(matches[0])
            band_files[name] = data
            infos[name] = info
            if profile is None:
                profile = prof
                meta = m
        if not band_files:
            raise FileNotFoundError(f"未在 {folder} 找到 Landsat 波段文件")
        bandset = BandSet(bands=band_files, infos=infos, profile=profile, metadata=meta)
        rs = cls(bandset, source=source)

        # 尝试加载 QA_PIXEL 波段
        qa_path = None
        for pattern in ['*_QA_PIXEL.TIF', '*_QA_PIXEL.tif', '*_PIXEL_QA.TIF', '*_PIXEL_QA.tif']:
            matches = list(folder.glob(pattern)) + list(folder.rglob(pattern))
            if matches:
                qa_path = matches[0]
                break
        if qa_path:
            try:
                qa_data, _, _, _ = _read_with_rasterio(qa_path)
                rs.set_qa_band(qa_data.astype(np.uint16))
                logger.info(f"已加载 Landsat QA_PIXEL: {qa_path}")
            except Exception as e:
                logger.warning(f"加载 QA_PIXEL 失败: {e}")
        return rs

    @classmethod
    def from_sentinel2(cls, folder: Union[str, Path]):
        folder = Path(folder)
        logger.info(f"加载 Sentinel-2 数据: {folder}")
        import rasterio
        from ..preprocessing.resample import reproject_match

        band_files = {}
        infos = {}
        profile = None
        ref_data = None
        ref_name = None

        for name, info in SENTINEL2_BANDS.items():
            num = name[1:].replace('A', '8A') if name == 'B8A' else name[1:]
            matches = list(folder.rglob(f'*B{num}.jp2'))
            if not matches:
                continue
            data, prof, m, _ = _read_with_rasterio(matches[0])
            if profile is None:
                profile = prof
                ref_data = data
                ref_name = name
            else:
                data = reproject_match(data, prof, profile)
            band_files[name] = data
            infos[name] = info

        if not band_files:
            raise FileNotFoundError(f"未在 {folder} 找到 Sentinel-2 波段文件")
        bandset = BandSet(bands=band_files, infos=infos, profile=profile,
                          metadata={'source': 'Sentinel-2', 'folder': str(folder)})
        rs = cls(bandset, source='Sentinel-2 MSI')

        # 尝试加载 SCL 波段，并重采样到参考分辨率
        scl_matches = list(folder.rglob('*SCL*.jp2')) + list(folder.rglob('*SCL*.tif')) + list(folder.rglob('*SCL*.TIF'))
        if scl_matches:
            try:
                scl_data, scl_prof, _, _ = _read_with_rasterio(scl_matches[0])
                if scl_data.shape != (profile['height'], profile['width']):
                    from rasterio.warp import Resampling
                    scl_data = reproject_match(scl_data, scl_prof, profile, resampling=Resampling.nearest)
                rs.set_scl_band(scl_data.astype(np.uint8))
                logger.info(f"已加载 Sentinel-2 SCL: {scl_matches[0]}")
            except Exception as e:
                logger.warning(f"加载 SCL 失败: {e}")
        return rs

    @classmethod
    def from_multiband_file(cls, file_path: Union[str, Path],
                            satellite_preset: Optional[str] = None,
                            band_order: Optional[List[int]] = None,
                            band_names: Optional[List[str]] = None):
        import rasterio
        file_path = Path(file_path)
        if file_path.suffix.lower() == '.hdr':
            return cls.from_envi(file_path)

        logger.info(f"加载多波段文件: {file_path}")
        with rasterio.open(file_path) as src:
            total = src.count
            profile = src.profile.copy()
            meta = {
                'crs': src.crs, 'transform': src.transform,
                'width': src.width, 'height': src.height,
                'count': src.count, 'bounds': src.bounds,
            }

        preset_bands = None
        if satellite_preset and satellite_preset in SATELLITE_PRESETS:
            preset_bands = SATELLITE_PRESETS[satellite_preset]['bands']

        if band_order is None:
            if preset_bands:
                band_order = list(range(1, total + 1))
            else:
                band_order = list(range(1, min(total, 12) + 1))

        band_files = {}
        infos = {}
        with rasterio.open(file_path) as src:
            wavelengths = src.tags().get('wavelength', '').split(',') if 'wavelength' in src.tags() else []
            try:
                wavelengths = [float(w.strip()) for w in wavelengths if w.strip()]
            except ValueError:
                wavelengths = []

            descriptions = list(src.descriptions) if src.descriptions else None
            for i, idx in enumerate(band_order):
                if idx > total:
                    continue
                data = src.read(idx).astype(np.float32)
                if band_names and i < len(band_names):
                    name = band_names[i]
                elif preset_bands:
                    name = list(preset_bands.keys())[i] if i < len(preset_bands) else f'B{idx}'
                elif descriptions and descriptions[idx - 1]:
                    name = str(descriptions[idx - 1])
                else:
                    name = f'B{idx}'
                wl = wavelengths[idx - 1] if len(wavelengths) >= idx else None
                band_files[name] = data
                infos[name] = BandInfo(name=name, wavelength=wl)

        bandset = BandSet(bands=band_files, infos=infos, profile=profile, metadata=meta)
        src_name = satellite_preset or 'multiband'
        return cls(bandset, source=src_name)

    @classmethod
    def from_band_files(cls, file_dict: Dict[str, Union[str, Path]], note: str = '手动指定波段'):
        logger.info(f"加载单波段文件: {note}")
        band_files = {}
        infos = {}
        profile = None
        for name, path in file_dict.items():
            data, prof, m, tags = _read_with_rasterio(Path(path))
            band_files[name] = data
            wl = tags.get('wavelength')
            try:
                wl = float(wl) if wl else None
            except Exception:
                wl = None
            infos[name] = BandInfo(name=name, wavelength=wl)
            if profile is None:
                profile = prof
        bandset = BandSet(bands=band_files, infos=infos, profile=profile,
                          metadata={'source': 'band_files', 'files': {k: str(v) for k, v in file_dict.items()}})
        return cls(bandset, source='band_files')

    @classmethod
    def from_band_files_folder(cls, folder: Union[str, Path]):
        folder = Path(folder)
        logger.info(f"从文件夹自动匹配单波段文件: {folder}")
        tifs = list(folder.glob('*.tif')) + list(folder.glob('*.TIF')) + list(folder.glob('*.img'))
        if not tifs:
            raise FileNotFoundError(f"文件夹内未找到单波段栅格: {folder}")

        band_files = {}
        for f in tifs:
            # 按文件名中是否包含波段号匹配
            for name in ['B2', 'B3', 'B4', 'B5', 'B6', 'B7']:
                if name in f.name and name not in band_files:
                    band_files[name] = str(f)
        if not band_files:
            raise FileNotFoundError(f"无法按 B2~B7 匹配文件: {folder}")
        return cls.from_band_files(band_files)

    @classmethod
    def from_envi(cls, hdr_path: Union[str, Path]):
        hdr_path = Path(hdr_path)
        dat_path = hdr_path.with_suffix('.dat')
        if not dat_path.exists():
            dat_path = hdr_path.with_suffix('.img')
        if not dat_path.exists():
            base = str(hdr_path).replace('.hdr', '')
            dat_path = Path(base)
        if not dat_path.exists():
            raise FileNotFoundError(f"未找到 ENVI 数据文件: {dat_path}")

        samples, lines, bands_count, interleave, dtype, wavelengths, band_names = _read_envi_header(hdr_path)
        bands_dict = _read_envi_data(dat_path, samples, lines, bands_count, interleave, dtype)

        band_files = {}
        infos = {}
        for i, (key, data) in enumerate(bands_dict.items()):
            name = band_names[i] if i < len(band_names) else key
            wl = wavelengths[i] if i < len(wavelengths) else None
            band_files[name] = data
            infos[name] = BandInfo(name=name, wavelength=wl)

        profile = {
            'driver': 'GTiff',
            'height': lines,
            'width': samples,
            'count': bands_count,
            'dtype': np.float32,
            'crs': None,
            'transform': None,
        }
        bandset = BandSet(bands=band_files, infos=infos, profile=profile,
                          metadata={'source': 'ENVI', 'hdr': str(hdr_path), 'dat': str(dat_path)})
        return cls(bandset, source='ENVI')

    @classmethod
    def from_aster(cls, folder: Union[str, Path]):
        folder = Path(folder)
        logger.info(f"加载 ASTER 数据: {folder}")
        hdf_files = list(folder.glob('*.hdf')) + list(folder.rglob('*.hdf'))
        if hdf_files:
            return cls._from_aster_hdf(hdf_files[0])

        band_files = {}
        infos = {}
        profile = None
        files = list(folder.glob('AST_B*.tif')) + list(folder.rglob('AST_B*.tif'))
        mapping = {
            'B1': 'B1', 'B2': 'B2', 'B3N': 'B3N',
            'B4': 'B4', 'B5': 'B5', 'B6': 'B6',
            'B7': 'B7', 'B8': 'B8', 'B9': 'B9',
        }
        for ast_name, std_name in mapping.items():
            matches = [f for f in files if ast_name.lower() in f.name.lower()]
            if not matches:
                continue
            data, prof, m, _ = _read_with_rasterio(matches[0])
            band_files[std_name] = data
            infos[std_name] = ASTER_BANDS.get(std_name, BandInfo(name=std_name))
            if profile is None:
                profile = prof
        if not band_files:
            raise FileNotFoundError(f"未在 {folder} 找到 ASTER 波段文件")
        bandset = BandSet(bands=band_files, infos=infos, profile=profile,
                          metadata={'source': 'ASTER', 'folder': str(folder)})
        return cls(bandset, source='ASTER')

    @classmethod
    def _from_aster_hdf(cls, hdf_path: Path):
        from osgeo import gdal
        ds = gdal.Open(str(hdf_path))
        if ds is None:
            raise RuntimeError("GDAL 无法打开 HDF")
        sub_datasets = ds.GetSubDatasets()
        vnir_ds = None
        swir_ds = None
        for sd in sub_datasets:
            if 'VNIR' in sd[0].upper():
                vnir_ds = sd[0]
            elif 'SWIR' in sd[0].upper():
                swir_ds = sd[0]

        band_files = {}
        infos = {}
        if vnir_ds:
            vnir = gdal.Open(vnir_ds)
            for i, name in enumerate(['B1', 'B2', 'B3N'], 1):
                band_files[name] = vnir.GetRasterBand(i).ReadAsArray().astype(np.float32)
                infos[name] = ASTER_BANDS[name]
        if swir_ds:
            swir = gdal.Open(swir_ds)
            for i, name in enumerate(['B4', 'B5', 'B6', 'B7', 'B8', 'B9'], 1):
                band_files[name] = swir.GetRasterBand(i).ReadAsArray().astype(np.float32)
                infos[name] = ASTER_BANDS[name]
        # 统一重采样到最大尺寸
        from ..preprocessing.resample import resample_to_shape
        ref_shape = max((arr.shape for arr in band_files.values()), key=lambda s: s[0] * s[1])
        for name in list(band_files.keys()):
            if band_files[name].shape != ref_shape:
                band_files[name] = resample_to_shape(band_files[name], ref_shape)
        bandset = BandSet(bands=band_files, infos=infos, profile={'driver': 'GTiff', 'height': ref_shape[0], 'width': ref_shape[1]},
                          metadata={'source': 'ASTER_HDF', 'file': str(hdf_path)})
        return cls(bandset, source='ASTER_HDF')

    @classmethod
    def from_simulated(cls, size: int = 256):
        from ..rs_algorithms.simulation import generate_simulated_rs_data
        bands, truth, profile = generate_simulated_rs_data(size)
        infos = {name: LANDSAT8_BANDS.get(name, BandInfo(name=name)) for name in bands.keys()}
        bandset = BandSet(bands=bands, infos=infos, profile=profile,
                          metadata={'source': 'simulated', 'size': size, 'truth': truth})
        rs = cls(bandset, source='simulated')
        rs._truth = truth
        return rs

    # ---- 数据预处理快捷方法 ----
    def normalize_band(self, name: str, low_pct: float = 2, high_pct: Optional[float] = None) -> np.ndarray:
        arr = self.require_band(name).copy()
        if high_pct is None:
            high_pct = 100 - low_pct
        lo, hi = np.percentile(arr[arr == arr], [low_pct, high_pct])
        return np.clip((arr - lo) / (hi - lo + 1e-9), 0, 1)

    def record_correction(self, name: str, params: Optional[Dict] = None):
        self._correction_history.append({'name': name, 'params': params or {}})

    def info(self) -> str:
        lines = ["=== 遥感数据源信息 ==="]
        for k, v in self.metadata.items():
            if k in ['truth', 'bands', 'correction_history']:
                continue
            lines.append(f"  {k}: {v}")
        lines.append(f"  图像尺寸: {self.shape}")
        lines.append(f"  波段数: {len(self.names)}")
        for name in self.names:
            arr = self.bands[name]
            info = self.infos.get(name)
            wl = f"{info.wavelength:.1f}nm" if info and info.wavelength else '?'
            lines.append(f"    {name} (λ={wl}): min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f}")
        return "\n".join(lines)

    # ---- 导出 ----
    def export_band(self, data: np.ndarray, path: Union[str, Path],
                    band_name: str = 'band', dtype=None):
        """
        将数组导出为 GeoTIFF，复用当前数据的 profile。
        支持单波段 (H, W) 或多波段 (H, W, C)。
        """
        import rasterio
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if dtype is None:
            dtype = data.dtype

        if data.ndim == 2:
            profile = self.build_profile(count=1, dtype=dtype)
            with rasterio.open(path, 'w', **profile) as dst:
                dst.write(data.astype(dtype), 1)
                dst.update_tags(name=band_name)
        elif data.ndim == 3 and data.shape[-1] in (3, 4):
            # RGB / RGBA
            count = data.shape[-1]
            profile = self.build_profile(count=count, dtype=dtype)
            with rasterio.open(path, 'w', **profile) as dst:
                for i in range(count):
                    dst.write(data[..., i].astype(dtype), i + 1)
                dst.update_tags(name=band_name)
        else:
            raise ValueError(f"不支持的导出数据维度: {data.shape}")
        return path
