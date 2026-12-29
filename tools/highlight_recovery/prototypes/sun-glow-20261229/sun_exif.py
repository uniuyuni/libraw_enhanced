"""太陽の半径 r_sun の元になる EXIF（設計 6.1 節、段階 0）。RAW から exiftool で 1 回読む。値が無いものは None。"""
import json, math, subprocess
from dataclasses import dataclass

SUN_DEG = 0.267           # 太陽の見かけの半径（度）
DIAG_35 = 43.27           # 35 mm フルサイズの対角線 mm
_UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 1e-3}   # FocalPlaneResolutionUnit → 1 単位の mm


@dataclass
class SunExif:
    focal35_mm: float = None
    focal_mm: float = None
    fp_xres_px_per_mm: float = None
    aperture: float = None
    shutter_s: float = None
    iso: float = None


def read_exif(path):
    d = json.loads(subprocess.check_output(['exiftool', '-j', '-n', '-FocalLengthIn35mmFormat', '-FocalLength', '-FocalPlaneXResolution',
                                            '-FocalPlaneResolutionUnit', '-FNumber', '-ExposureTime', '-ISO', str(path)]))[0]
    def num(k):
        v = d.get(k)
        return v if isinstance(v, (int, float)) else None      # 'inf'・'undef' などの文字列は無いものとして扱う
    xr, u = num('FocalPlaneXResolution'), _UNIT_MM.get(d.get('FocalPlaneResolutionUnit'))
    return SunExif(num('FocalLengthIn35mmFormat'), num('FocalLength'), xr / u if xr and u else None,
                   num('FNumber'), num('ExposureTime'), num('ISO'))


def r_sun_px(exif, H, W):
    """太陽の半径 px。f35 があればそれ、無ければ 焦点距離×px/mm。どちらも無ければ None（白の枝は動かさない）。"""
    t = math.tan(math.radians(SUN_DEG))
    if exif.focal35_mm:
        return exif.focal35_mm * t * math.hypot(H, W) / DIAG_35
    if exif.focal_mm and exif.fp_xres_px_per_mm:
        return exif.focal_mm * t * exif.fp_xres_px_per_mm
    return None


def ev100(exif):
    return math.log2(exif.aperture ** 2 / exif.shutter_s) - math.log2(exif.iso / 100) if exif.aperture and exif.shutter_s and exif.iso else None
