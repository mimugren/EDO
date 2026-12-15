# 높이맵 특성 (픽셀 0.3125 mm, 높이 1 = 10 mm). 유동 방향 = x축(열)
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
P, HM = 20.0 / 64, 10.0
NAMES = ['volume_mm3', 'wetted_mm2', 'frontal_mm2', 'channel_width_mm']

def features(h):
    h = h.astype(np.float32); s = h > 0
    vol = h.sum() * HM * P * P
    hp = np.pad(h, 1)
    side = (np.abs(np.diff(hp, axis=0)).sum() + np.abs(np.diff(hp, axis=1)).sum()) * HM * P
    wet = s.sum() * P * P + side                       # 윗면 + 옆면
    front = h.max(axis=1).sum() * HM * P               # 각 y 위치에서 x 방향 최대 높이의 합
    air = ~s
    dt = ndi.distance_transform_edt(np.pad(air, 1, constant_values=1))[1:-1, 1:-1]
    sk = skeletonize(air)
    width = float((2 * dt[sk]).mean() * P) if sk.any() else 0.0
    return np.array([vol, wet, front, width], np.float32)

def thin_pixels(h):
    # 2x2 정사각형으로 열림 연산했을 때 사라지는 핀 픽셀 수 = 두께 2칸 미만 부분
    s = h > 0
    return int((s & ~ndi.binary_opening(s, structure=np.ones((2, 2)))).sum())

THIN_MIN_LEN = 8   # 두께 2칸 미만 부분이 8칸(약 2.5 mm) 이상 이어지면 제약 위반

def violation(h):
    s = h > 0
    t = s & ~ndi.binary_opening(s, structure=np.ones((2, 2)))
    lab, k = ndi.label(t, structure=np.ones((3, 3)))
    return int(k > 0 and np.bincount(lab.ravel())[1:].max() >= THIN_MIN_LEN)
