"""[SpicaV5] CT の PNG の読み書きと正規化（上流には無い。上流は NIfTI を nibabel で読み、モダリティごとの min-max で [-1, 1] にしていた）。

データの決まり（リポジトリ共通）: 1ch 16bit PNG、stored = HU + hu_offset（1400）。
正規化: HU を [hu_min, hu_max] に切ってから [-1, 1] へ（G の最後は Tanh なので、教師も同じ値域に入れる）。
"""
import os

import cv2
import numpy as np
import torch


def read_stored(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError('画像を読み込めません: %s' % path)
    if img.ndim != 2 or img.dtype != np.uint16:
        raise ValueError('1ch uint16 の PNG だけ対応です（shape=%s, dtype=%s）: %s' % (img.shape, img.dtype, path))
    return img


def write_png(path, arr):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    if not cv2.imwrite(str(path), arr):
        raise IOError('PNG を書き込めません: %s' % path)


def normalize(stored, opt):
    """uint16 (H, W) → float32 (H, W)、[-1, 1]。"""
    hu = stored.astype(np.float32) - opt.hu_offset
    hu = np.clip(hu, opt.hu_min, opt.hu_max)
    return (hu - opt.hu_min) / (opt.hu_max - opt.hu_min) * 2.0 - 1.0


def denormalize(norm, opt):
    """[-1, 1] の numpy (H, W) → uint16 の stored。"""
    n01 = np.clip((np.asarray(norm, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
    hu = n01 * (opt.hu_max - opt.hu_min) + opt.hu_min
    return np.clip(np.round(hu + opt.hu_offset), 0, 65535).astype(np.uint16)


def to_display(norm, opt, hu_lo, hu_hi):
    """[-1, 1] の tensor (..., H, W) → [0, 1] の表示用 tensor（HU の hu_lo〜hu_hi を黒〜白に）。"""
    hu = (norm.float().clamp(-1, 1) + 1.0) / 2.0 * (opt.hu_max - opt.hu_min) + opt.hu_min
    return ((hu - hu_lo) / (hu_hi - hu_lo)).clamp(0, 1)


def _is_png(entry):
    """PNG のファイルか。名前が . で始まるものは数えない（macOS が外付けディスクに作る ._<名前>.png は画像ではない）。"""
    return entry.is_file() and entry.name.lower().endswith('.png') and not entry.name.startswith('.')


def list_cases(root):
    """root/<case>/<slice>.png → {case: [slice のパス（名前順）]}。直下に PNG があるときは {'': [...]}。"""
    root = str(root)
    if not os.path.isdir(root):
        raise RuntimeError('フォルダがありません: %s' % root)
    out = {}
    flat = sorted(e.path for e in os.scandir(root) if _is_png(e))
    if flat:
        out[''] = flat
    for d in sorted((e for e in os.scandir(root) if e.is_dir() and not e.name.startswith('.')), key=lambda e: e.name):
        files = sorted(e.path for e in os.scandir(d.path) if _is_png(e))
        if files:
            out[d.name] = files
    return out


@torch.no_grad()
def super_resolve(netG, x, scale, tile_size):
    """clinical の 1 枚 x（1, 1, H, W、[-1, 1]）を G1 に通して（1, 1, H·scale, W·scale）を返す。FP32。

    tile_size 0: 1 枚を丸ごと通す（G1 は全部が畳み込みなので寸法を選ばない）。
    tile_size n: n×n に重なりなしで切り、1 枚ずつ（batch 1）通して並べ直す。上流 medicaltest.py のやり方（32×32 → 256×256 を並べる）。
    """
    if tile_size == 0:
        return netG(x).float()
    _, _, h, w = x.shape
    if h % tile_size or w % tile_size:
        raise ValueError('tile_size（%d）は画像の一辺（%d×%d）を割り切ること' % (tile_size, h, w))
    out = torch.empty(1, 1, h * scale, w * scale, dtype=torch.float32, device=x.device)
    for i in range(0, h, tile_size):
        for j in range(0, w, tile_size):
            y = netG(x[:, :, i:i + tile_size, j:j + tile_size]).float()
            out[:, :, i * scale:(i + tile_size) * scale, j * scale:(j + tile_size) * scale] = y
    return out
