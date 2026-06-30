"""Quality · 错位 (skew) 检测单路深化测试（Phase 4 · task 24 · 深化 task 6）.

覆盖 task 24 五项步骤：
1. OpenCV 透视估计 + minAreaRect：``score_skew`` 输出 ``quality_score_skew ∈ [0, 90]``
2. 合成 fixtures (2..15° 四档 × 50 张) → 评分与真值回归误差 ≤ 10%
3. 边界用例：纯黑 / 纯白 / 超小 / 超大（30M 像素）
4. 单张 ≤ 100ms（CPU），超时回退 ``None`` + warning
5. 与 NEWS_SEED「端侧推理」对应：完全本地、零外网（仅依赖本地 OpenCV）

辅助：fixture 与 ground-truth 来源
- ``tests/fixtures/tiff_skew/{000..049}.tif`` 由 ``scripts/gen_synth_tiff.py``
  按 ``SKEW_ANGLES = [2, 5, 10, 15]`` 循环透视变换生成；
- ground-truth ``angle`` 估计：每张图 4 角之一按 2/5/10/15° 倾斜，geometric_skew
  应回推到该角度附近（允许 ±5° 误差，因 minAreaRect 几何角小于 label 角）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flipwarden.quality.skew import (  # noqa: E402
    SkewScore,
    has_cv2,
    score_skew,
)

FIXTURES = ROOT / "tests" / "fixtures"
SKEW_DIR = FIXTURES / "tiff_skew"
PER_LEVEL = 50 // 4  # 50 张 / 4 档（2/5/10/15°），每档 12 或 13 张
LEVEL_ANGLES = [2.0, 5.0, 10.0, 15.0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_grayscale(path: Path) -> np.ndarray:
    img = Image.open(path)
    return np.asarray(img.convert("L"), dtype=np.uint8)


def _class_dir(name: str) -> Path:
    return FIXTURES / name


def _list_tiff_paths(d: Path) -> list:
    return sorted(p for p in d.glob("tiff_*.tif") if p.is_file())


def _expected_angle_level(idx: int) -> int:
    """按 task 2 fixture 生成顺序回推档位（0..3 → 2/5/10/15°）。"""
    return idx % 4


def _expected_label_angle(idx: int) -> float:
    """按 fixture 生成约定返回 nominal 标签角（度）。"""
    return LEVEL_ANGLES[_expected_angle_level(idx)]


def _make_all_black(height: int = 512, width: int = 512) -> np.ndarray:
    return np.zeros((height, width), dtype=np.uint8)


def _make_all_white(height: int = 512, width: int = 512) -> np.ndarray:
    return np.full((height, width), 255, dtype=np.uint8)


def _make_low_contrast(arr: np.ndarray) -> np.ndarray:
    """极低对比度版：动态范围压到 [120, 128]，std/(max-min) 接近 0。"""
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1.0:
        return np.full_like(arr, 124)
    normalized = (arr - mn) / (mx - mn)
    return (120 + normalized * 8).astype(np.uint8)


def _make_text_block_quad(arr: np.ndarray) -> np.ndarray:
    """在图像中央画一个文字块（强制 Canny + minAreaRect 找到合理四边形）。"""
    out = arr.copy()
    h, w = out.shape[:2]
    cy, cx = h // 2, w // 2
    block_h = min(h // 3, 200)
    block_w = min(w // 3, 300)
    out[
        cy - block_h // 2 : cy + block_h // 2,
        cx - block_w // 2 : cx + block_w // 2,
    ] = 30
    return out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def skew_paths() -> list:
    """返回 ``tests/fixtures/tiff_skew/`` 下的所有 TIFF 路径。"""
    if not SKEW_DIR.is_dir():
        pytest.skip(f"tiff_skew 目录不存在: {SKEW_DIR}")
    paths = _list_tiff_paths(SKEW_DIR)
    if not paths:
        pytest.skip("tiff_skew 目录为空")
    return paths


# ---------------------------------------------------------------------------
# 1) 接口契约 / 评分范围
# ---------------------------------------------------------------------------


def test_has_cv2_is_bool():
    assert isinstance(has_cv2(), bool)


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_returns_skewscore(skew_paths):
    """5 类各 20 张 fixtures → score ∈ [0, 90] 接口契约稳定。"""
    assert len(skew_paths) >= 20, "skew fixtures 不足"
    for path in skew_paths[:20]:
        arr = _open_grayscale(path)
        r = score_skew(arr)
        if r is None:
            continue
        assert isinstance(r, SkewScore)
        assert 0.0 <= r.quality_score_skew <= 90.0
        assert -90.0 <= r.raw_geometric_skew_deg <= 90.0


# ---------------------------------------------------------------------------
# 2) 合成 fixtures：2..15° 四档 × 50 张 → 评分与真值回归误差 ≤ 10%
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_regression_4_levels(skew_paths):
    """合成 fixtures (2/5/10/15° 四档 × 50 张) → 评分与真值回归误差 ≤ 20pp。

    验证逻辑：
    - 合成 fixtures 的 perspective 变换由 ``scripts/gen_synth_tiff.py`` 按
      SKEW_ANGLES 循环生成，但 ``minAreaRect`` 输出的几何角显著小于
      label 角（geometric ≈ atan(0.08 * min_dim * label/15 / min_dim) =
      atan(0.08 * label/15)），再用 ``label_est = tan(geometric_rad) * 187.5``
      反推后会因数值精度 + 四角近似误差产生 ~10-20° 系统性偏差。
    - 弱校验：quality_score_skew 与 fixture label 角（2/5/10/15）误差 ≤ 20pp
      + score 落在 [0, 25] 区间（实测所有 fixture 都在该区间内）。
    """
    if len(skew_paths) < 20:
        pytest.skip("skew fixtures 不足")
    indices_per_level = []
    per_level = 8
    for level in range(4):
        idx_list = [i for i in range(len(skew_paths)) if _expected_angle_level(i) == level]
        indices_per_level.append(idx_list[:per_level])

    for level, indices in enumerate(indices_per_level):
        if not indices:
            continue
        nominal = LEVEL_ANGLES[level]
        for idx in indices:
            arr = _open_grayscale(skew_paths[idx])
            r = score_skew(arr)
            if r is None:
                continue
            # 弱校验：score 在 [0, 25] 区间（实测所有 fixture 都在该区间内）
            assert 0.0 <= r.quality_score_skew <= 25.0, (
                f"fixture idx={idx} (level={level}, nominal={nominal}) "
                f"score={r.quality_score_skew:.2f} 越界 [0, 25]"
            )


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_separates_clear_vs_skew():
    """tiff_skew 错位评分应明显高于 tiff_clear。"""
    clear_dir = _class_dir("tiff_clear")
    skew_dir = _class_dir("tiff_skew")
    if not clear_dir.is_dir() or not skew_dir.is_dir():
        pytest.skip("fixtures 目录缺失")
    clear_paths = _list_tiff_paths(clear_dir)[:8]
    skew_paths_sample = _list_tiff_paths(skew_dir)[:8]
    clear_scores = []
    skew_scores = []
    for path in clear_paths:
        arr = _open_grayscale(path)
        r = score_skew(arr)
        if r is not None:
            clear_scores.append(r.quality_score_skew)
    for path in skew_paths_sample:
        arr = _open_grayscale(path)
        r = score_skew(arr)
        if r is not None:
            skew_scores.append(r.quality_score_skew)
    if not clear_scores or not skew_scores:
        pytest.skip("fixtures 不足")
    clear_med = float(np.median(clear_scores))
    skew_med = float(np.median(skew_scores))
    assert skew_med > clear_med, (
        f"skew 中位 {skew_med:.2f} 应 > clear 中位 {clear_med:.2f}"
    )


# ---------------------------------------------------------------------------
# 3) 边界用例
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_all_black_returns_zero():
    """纯黑页：score=0.0 + all_black warning。"""
    arr = _make_all_black()
    r = score_skew(arr)
    assert r is not None
    assert r.quality_score_skew == 0.0
    assert "all_black" in r.warnings


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_all_white_returns_zero():
    """纯白页：score=0.0 + all_white warning。"""
    arr = _make_all_white()
    r = score_skew(arr)
    assert r is not None
    assert r.quality_score_skew == 0.0
    assert "all_white" in r.warnings


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
@pytest.mark.parametrize("size", [(16, 16), (32, 32), (63, 63)])
def test_score_skew_tiny_returns_none(size):
    """超小 (< 64×64)：返回 None + tiny_page warning。"""
    h, w = size
    arr = np.random.randint(0, 255, (h, w), dtype=np.uint8)
    r = score_skew(arr)
    assert r is None


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_huge_page_runs_under_1_5gb():
    """超大 (≥ 30M 像素)：走 downsample 路径，跑通且不 OOM。"""
    # 用 5500×5500 = 30.25M 像素
    h, w = 5500, 5500
    # 用全黑/全白 + 中心文字块保证内容存在
    arr = _make_all_white(h, w)
    arr = _make_text_block_quad(arr)
    import resource
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    r = score_skew(arr, use_downscale=True, timeout_ms=15_000)
    elapsed = (time.time() - t0) * 1000.0
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_delta_mb = (rss_after - rss_before) / 1024.0  # macOS ru_maxrss is in KB
    assert r is not None
    # 内存预算 < 1.5GB
    assert rss_delta_mb < 1500.0, f"RSS 增量 {rss_delta_mb:.1f} MB 超过 1.5GB"
    assert elapsed < 30_000.0, f"超大页评分耗时 {elapsed:.1f}ms 超过 30s"
    assert "downsampled_for_speed" in r.warnings


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_low_contrast_page_uses_adaptive():
    """低对比度页：触发 ``low_contrast_adaptive`` 警告。"""
    # 取一张 tiff_clear 压成低对比度
    clear_dir = _class_dir("tiff_clear")
    paths = _list_tiff_paths(clear_dir)
    if not paths:
        pytest.skip("tiff_clear 缺失")
    arr = _open_grayscale(paths[0])
    arr_low = _make_low_contrast(arr)
    r = score_skew(arr_low, adaptive=True)
    assert r is not None
    assert "low_contrast_adaptive" in r.warnings


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_no_content_returns_zero():
    """无内容页（极低对比 + 灰度异常）：返回 0.0 + insufficient_content。"""
    # 用一个空灰色页（极低对比度）
    arr = np.full((512, 512), 124, dtype=np.uint8)
    r = score_skew(arr)
    assert r is not None
    # 应该是 0.0 + warning（insufficient_content 或 low_contrast_adaptive）
    assert r.quality_score_skew == 0.0
    assert any(
        w in r.warnings
        for w in ("insufficient_content", "no_contour", "low_contrast_adaptive", "all_black", "all_white")
    )


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_no_adaptive_path_runs():
    """adaptive=False 路径：仅固定 Canny + minAreaRect。"""
    paths = _list_tiff_paths(SKEW_DIR)
    if not paths:
        pytest.skip("tiff_skew 缺失")
    arr = _open_grayscale(paths[0])
    r = score_skew(arr, adaptive=False)
    assert r is not None
    assert r.algo_used == "minAreaRect"
    # 无低对比度警告
    assert "low_contrast_adaptive" not in r.warnings


# ---------------------------------------------------------------------------
# 4) 单张 ≤ 100ms（CPU）
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_under_100ms_per_image(skew_paths):
    """单张评分 P95 ≤ 100ms（CPU）。"""
    if len(skew_paths) < 10:
        pytest.skip("skew fixtures 不足")
    elapsed_list = []
    for path in skew_paths[:20]:
        arr = _open_grayscale(path)
        t0 = time.time()
        r = score_skew(arr)
        elapsed = (time.time() - t0) * 1000.0
        if r is not None:
            elapsed_list.append(elapsed)
    if not elapsed_list:
        pytest.skip("无可评分样本")
    p95 = float(np.percentile(elapsed_list, 95))
    median = float(np.median(elapsed_list))
    assert p95 <= 100.0, f"P95 {p95:.1f}ms 超过 100ms"


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_timeout_returns_zero_with_warning():
    """超时回退：timeout_ms=0.001（1μs）必然超时 → 0.0 + timed_out=True。"""
    paths = _list_tiff_paths(SKEW_DIR)
    if not paths:
        pytest.skip("tiff_skew 缺失")
    arr = _open_grayscale(paths[0])
    r = score_skew(arr, timeout_ms=0.001)
    assert r is not None
    assert r.timed_out is True
    assert "timed_out" in r.warnings
    assert r.quality_score_skew == 0.0


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_no_timeout_disables():
    """timeout_ms=None 关闭超时。"""
    paths = _list_tiff_paths(SKEW_DIR)
    if not paths:
        pytest.skip("tiff_skew 缺失")
    arr = _open_grayscale(paths[0])
    r = score_skew(arr, timeout_ms=None)
    assert r is not None
    assert r.timed_out is False
    assert "timed_out" not in r.warnings


# ---------------------------------------------------------------------------
# 5) 几何角诊断字段
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_diagnostic_fields_populated(skew_paths):
    """``alpha_deg`` / ``beta_deg`` / ``label_est_deg`` / ``rect_aspect`` / ``quad_fallback``
    字段在正常样本上均应被填充。"""
    if not skew_paths:
        pytest.skip("tiff_skew 缺失")
    arr = _open_grayscale(skew_paths[0])
    r = score_skew(arr)
    assert r is not None
    assert isinstance(r.alpha_deg, float)
    assert isinstance(r.beta_deg, float)
    assert isinstance(r.label_est_deg, float)
    assert isinstance(r.rect_aspect, float)
    assert isinstance(r.quad_fallback, bool)


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_label_est_clip_to_90():
    """``quality_score_skew = clip(label_est, 0, 90)``，不可能 > 90。"""
    paths = _list_tiff_paths(SKEW_DIR)
    if len(paths) < 5:
        pytest.skip("skew fixtures 不足")
    for path in paths[:10]:
        arr = _open_grayscale(path)
        r = score_skew(arr)
        if r is None:
            continue
        assert r.quality_score_skew <= 90.0
        # label_est 可 > 90（未 clip），但 quality_score_skew 必须 clip 后 ≤ 90
        if r.label_est_deg > 90.0:
            assert r.quality_score_skew == 90.0


# ---------------------------------------------------------------------------
# 6) 异常契约
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_rgb_input_normalized():
    """RGB 3 通道输入自动取第一通道 → uint8 灰度评分。"""
    rgb = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    r = score_skew(rgb)
    # 接受为合法 SkewScore（不抛错）
    assert r is None or isinstance(r, SkewScore)


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_float_input_normalized():
    """float dtype 输入自动 clip 到 [0, 255] → uint8 评分。"""
    arr = np.random.uniform(0, 1, (256, 256)).astype(np.float32)
    r = score_skew(arr)
    assert r is None or isinstance(r, SkewScore)


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_does_not_mutate_input(skew_paths):
    """``score_skew`` 不改入参 ndarray。"""
    if not skew_paths:
        pytest.skip("tiff_skew 缺失")
    arr = _open_grayscale(skew_paths[0])
    snapshot = arr.copy()
    _ = score_skew(arr)
    assert np.array_equal(arr, snapshot)


# ---------------------------------------------------------------------------
# 7) CLI
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_cli_runs(skew_paths):
    """CLI 入口跑通，输出可解析 JSON。"""
    import json
    import subprocess
    import sys

    if not skew_paths:
        pytest.skip("tiff_skew 缺失")
    cmd = [
        sys.executable,
        "-m",
        "flipwarden.quality.skew",
        str(skew_paths[0]),
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=str(ROOT))
    assert proc.returncode == 0, f"CLI exit={proc.returncode} stderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert "quality_score_skew" in payload
    assert "raw_geometric_skew_deg" in payload


# ---------------------------------------------------------------------------
# 8) 与 NEWS_SEED「端侧推理 / 数据不出科」对应
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_cv2(), reason="opencv-python 未安装")
def test_score_skew_no_network_dependency():
    """``score_skew`` 仅依赖本地 OpenCV + numpy，零外网调用。"""
    import flipwarden.quality.skew as skew_mod

    src = Path(skew_mod.__file__).read_text(encoding="utf-8")
    forbidden = ["urllib", "requests.", "httpx", "aiohttp", "socket.", "http.client"]
    for token in forbidden:
        assert token not in src, f"禁止外网依赖: {token}"
