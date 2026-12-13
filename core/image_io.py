import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tifffile

SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}


def load_microscope_image(path: str | Path) -> Tuple[np.ndarray, Dict]:
    """Load microscope image safely with Unicode/Korean paths and 16-bit TIFF support.

    Returns (img_bgr_uint8, metadata_dict).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {p}")

    ext = p.suffix.lower()
    if ext in {".tif", ".tiff"}:
        arr = tifffile.imread(str(p))
        orig_dtype = str(arr.dtype)
        if arr.ndim == 2:
            img_u8 = _to_uint8(arr)
            img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            img_u8 = _to_uint8(arr)
            img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
        else:
            raise ValueError(f"지원하지 않는 TIFF 차원입니다: {arr.shape}")
    else:
        raw_bytes = np.fromfile(str(p), dtype=np.uint8)
        img_raw = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if img_raw is None:
            raise ValueError(f"이미지를 디코딩할 수 없습니다: {p}")
        orig_dtype = str(img_raw.dtype)
        if img_raw.ndim == 2:
            img_bgr = cv2.cvtColor(_to_uint8(img_raw), cv2.COLOR_GRAY2BGR)
        elif img_raw.shape[2] == 4:
            img_bgr = _to_uint8(img_raw[:, :, :3])
        else:
            img_bgr = _to_uint8(img_raw)

    h, w = img_bgr.shape[:2]
    return img_bgr, {"width": int(w), "height": int(h), "orig_dtype": orig_dtype}


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    arr_f = arr.astype(np.float64)
    lo, hi = np.percentile(arr_f, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((arr_f - lo) / (hi - lo) * 255.0, 0, 255)
    return scaled.astype(np.uint8)


def parse_filename_metadata(filename: str) -> Dict[str, Optional[object]]:
    """Extract nominal magnification, U/L tag, and batch prefix from filename."""
    stem = Path(filename).stem

    # Magnification: _x200, _X1000, 50x, etc.
    mag: Optional[int] = None
    m_mag = re.search(r"(?:^|[_\-\s])[xX](\d+)(?:$|[_\-\s])", stem)
    if not m_mag:
        m_mag = re.search(r"(?:^|[_\-\s])(\d+)[xX](?:$|[_\-\s])", stem)
    if m_mag:
        mag = int(m_mag.group(1))

    # Upper/Lower tag (M10): _U_, _L_, _UPPER_, _LOWER_
    pos_tag: Optional[str] = None
    m_pos = re.search(r"(?:^|[_\-\s])(U|UPPER|TOP)(?:$|[_\-\s])", stem, re.IGNORECASE)
    if m_pos:
        pos_tag = "U"
    else:
        m_pos_l = re.search(r"(?:^|[_\-\s])(L|LOWER|BOT)(?:$|[_\-\s])", stem, re.IGNORECASE)
        if m_pos_l:
            pos_tag = "L"

    # Batch prefix: first token before '_'
    prefix = stem.split("_")[0] if "_" in stem else stem
    return {
        "magnification": mag,
        "position_tag": pos_tag,
        "batch_prefix": prefix,
    }


def list_images_in_directory(root_dir: str | Path, recursive: bool = True) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []
    iterator = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files)
