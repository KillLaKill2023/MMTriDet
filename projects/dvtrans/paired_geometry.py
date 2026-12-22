"""DVTrans disk and network coordinates (width, height for sizes)."""

import numpy as np


def modalities(direction):
    if direction == 'ir_to_rgb':
        return 'ir', 'rgb'
    if direction == 'rgb_to_ir':
        return 'rgb', 'ir'
    raise ValueError(f'Unknown alignment direction: {direction!r}')


def homogeneous(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (2, 3) or not np.isfinite(m).all():
        raise ValueError('Expected a finite 2x3 DVTrans affine matrix')
    if abs(np.linalg.det(m[:, :2])) < 1e-12:
        raise ValueError('Singular DVTrans affine matrix')
    return np.vstack([m, [0., 0., 1.]])


def disk_affine(params, direction):
    src, ref = modalities(direction)
    return homogeneous(params[ref]['matrix']) @ np.linalg.inv(
        homogeneous(params[src]['matrix']))


def fit_size(size, bounds):
    w, h = size
    if min(w, h, *bounds) <= 0:
        raise ValueError('Image dimensions must be positive')
    r = min(bounds[0] / w, bounds[1] / h)
    return max(1, int(w * r + .5)), max(1, int(h * r + .5))


def pixel_map(original, resized, flip=None):
    """OpenCV resize uses pixel centers; MMRotate boxes use edge coordinates."""
    w, h = resized
    sx, sy = w / original[0], h / original[1]
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    if flip not in (None, 'horizontal', 'vertical', 'diagonal'):
        raise ValueError(f'Unknown flip: {flip}')
    fx = flip in ('horizontal', 'diagonal')
    fy = flip in ('vertical', 'diagonal')
    return np.array([[-1 if fx else 1, 0, w - 1 if fx else 0],
                     [0, -1 if fy else 1, h - 1 if fy else 0], [0, 0, 1]]) @ resize


def disk_pixel_map(original, canvas, resize_ratio=None):
    if len(original) != 2 or any(type(v) is not int or v <= 0 for v in original):
        raise ValueError(f'Invalid JSON output_size: {original!r}')
    if resize_ratio is None:
        if tuple(original) != tuple(canvas):
            raise ValueError(f'Image size {canvas} differs from JSON output_size {original}')
        return np.eye(3, dtype=np.float64)

    w, h = original
    cw, ch = canvas
    ratio = min(cw / w, ch / h)
    if (type(resize_ratio) not in (float, int) or not np.isfinite(resize_ratio)
            or resize_ratio <= 0 or not np.isclose(resize_ratio, ratio, rtol=1e-5, atol=0)):
        raise ValueError(f'Invalid resize_ratio {resize_ratio!r} for {original} -> {canvas}')

    nw, nh = round(w * ratio), round(h * ratio)
    if not (0 < nw <= cw and 0 < nh <= ch):
        raise ValueError(f'Invalid letterbox content size {(nw, nh)} for canvas {canvas}')
    left = round((cw - nw) / 2 - 0.1)
    top = round((ch - nh) / 2 - 0.1)
    transform = pixel_map(original, (nw, nh))
    transform[:2, 2] += (left, top)
    return transform


def network_affine(disk, source_map, target_map):
    return (target_map @ disk @ np.linalg.inv(source_map))[:2].astype(np.float32)
