# 2.5차원 핀 높이맵 생성기: 64x64, 높이 0~1 (0~10 mm), 0.05 단위. 유동 방향 = x축(열 방향)
import numpy as np
R = 64
YY, XX = np.mgrid[0:R, 0:R].astype(np.float32)

def _band(cx, cy, ang, length, thick):
    # 중심 (cx, cy), 방향 ang(라디안), 길이 length, 두께 thick 인 직사각 띠
    ux, uy = np.cos(ang), np.sin(ang)
    dx, dy = XX - cx, YY - cy
    along = dx * ux + dy * uy
    across = -dx * uy + dy * ux
    return (np.abs(along) <= length / 2) & (np.abs(across) < thick / 2)

def _paint(h, mask, height):
    h[mask] = np.maximum(h[mask], height)

def straight(rng, h, thin):
    n = rng.integers(3, 13); ang = np.deg2rad(rng.uniform(-30, 30)); L = rng.uniform(30, 64)
    for y in np.linspace(4, R - 4, n):
        t = thin(rng); _paint(h, _band(rng.uniform(26, 38), y, ang, L, t), rng.uniform(0.3, 1.0))

def curved(rng, h, thin):
    n = rng.integers(3, 10); A = rng.uniform(2, 8); lam = rng.uniform(20, 70); ph = rng.uniform(0, 6.28)
    for y0 in np.linspace(5, R - 5, n):
        t = thin(rng); c = y0 + A * np.sin(2 * np.pi * XX / lam + ph)
        _paint(h, (np.abs(YY - c) < t / 2) & (XX >= rng.uniform(0, 10)) & (XX <= rng.uniform(54, 64)), rng.uniform(0.3, 1.0))

def pins(rng, h, thin):
    s = rng.uniform(5, 12); r = rng.uniform(0.6, min(4.0, 0.38 * s)); sq = rng.random() < 0.4; stag = rng.random() < 0.5
    hgt = rng.uniform(0.3, 1.0)
    for i, x in enumerate(np.arange(s / 2, R, s)):
        for y in np.arange(s / 2 + (s / 2 if stag and i % 2 else 0), R, s):
            m = (np.maximum(np.abs(XX - x), np.abs(YY - y)) < r) if sq else ((XX - x) ** 2 + (YY - y) ** 2 < r * r)
            _paint(h, m, hgt * rng.uniform(0.8, 1.0))

def branching(rng, h, thin):
    n = int(rng.integers(1, 4))
    ys = [rng.uniform(20, 44)] if n == 1 else np.linspace(10, R - 10, n)
    for y in ys:
        t = thin(rng); hgt = rng.uniform(0.4, 1.0)
        _paint(h, _band(32, y, 0.0, rng.uniform(40, 64), t), hgt)
        for x in np.arange(rng.uniform(4, 10), R, rng.uniform(6, 14)):
            a = np.deg2rad(rng.choice([-1, 1]) * rng.uniform(30, 75)); L = rng.uniform(6, 18)
            _paint(h, _band(x + np.cos(a) * L / 2, y + np.sin(a) * L / 2, a, L, thin(rng)), hgt * rng.uniform(0.6, 1.0))

def radial(rng, h, thin):
    k = rng.integers(6, 17); cx, cy = rng.uniform(24, 40, 2); r0 = rng.uniform(0, 8); L = rng.uniform(15, 30)
    for a in np.linspace(0, 2 * np.pi, k, endpoint=False) + rng.uniform(0, 1):
        _paint(h, _band(cx + np.cos(a) * (r0 + L / 2), cy + np.sin(a) * (r0 + L / 2), a, L, thin(rng)), rng.uniform(0.3, 1.0))

def broken(rng, h, thin):
    n = rng.integers(3, 11)
    for y in np.linspace(4, R - 4, n):
        t = thin(rng); hgt = rng.uniform(0.3, 1.0); x = rng.uniform(0, 6)
        while x < R:
            L = rng.uniform(5, 20); _paint(h, _band(x + L / 2, y, 0.0, L, t), hgt); x += L + rng.uniform(2, 8)

FAMILIES = [straight, curved, pins, branching, radial, broken]

def make(rng):
    h = np.zeros((R, R), np.float32)
    p_thin = rng.uniform(0, 0.35)                     # 이 형상에서 1칸 두께 요소가 나올 확률
    n_thin = [0]
    def thin(r):
        if r.random() < p_thin:
            n_thin[0] += 1
            return 1.0
        return r.uniform(2.0, 5.0)
    fams = [int(rng.integers(len(FAMILIES)))]
    if rng.random() < 0.5:                            # 두 계열 합치기
        fams.append(int(rng.integers(len(FAMILIES))))
    for f in fams:
        FAMILIES[f](rng, h, thin)
    if rng.random() < 0.3:                            # 원이나 띠로 깎기
        for _ in range(rng.integers(1, 4)):
            if rng.random() < 0.5:
                cx, cy, r = rng.uniform(0, R, 3)[0], rng.uniform(0, R), rng.uniform(3, 10)
                h[(XX - cx) ** 2 + (YY - cy) ** 2 < r * r] = 0
            else:
                h[_band(rng.uniform(0, R), rng.uniform(0, R), rng.uniform(0, 3.14), rng.uniform(10, 40), rng.uniform(2, 5))] = 0
    if rng.random() < 0.4:                            # 유동 방향 높이 경사
        a, b = rng.uniform(0.4, 1.0, 2)
        h *= (a + (b - a) * XX / (R - 1))
    h = np.round(h / 0.05) * 0.05
    h[h < 0.05] = 0
    return np.clip(h, 0, 1).astype(np.float32), fams, n_thin[0]
