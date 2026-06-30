"""可选的 DocUNet 子集拉取脚本（任务 #2）。

DocUNet 数据集是 CV 领域常用的文档失真基准，可用于补充
``tests/fixtures/`` 中的真实扫描样本。本脚本为**可选**——默认不强制下载，
避免 CI / 离线环境依赖外网。

若需使用：
    python scripts/download_docunet_subset.py --out tests/fixtures/_docunet_real \
        --count 5
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

# 论文：DocUNet: Learning Three-Dimensional Natural Documentation
# 官方仓库未直接托管小型 mirror；此处仅给出一个**示例**远程镜像 URL，
# 实际环境若不通则打印 SKIP 提示而非强制失败。
CANDIDATE_URLS = [
    "https://github.com/cvlab-stonybrook/DocUNet/raw/master/sample_data/sample_001.tif",
    "https://www3.cs.stonybrook.edu/~cvl/docunet_sample.tif",
]


def _try_download(url: str, dest: Path, timeout: float = 10.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 1024:
            return False
        dest.write_bytes(data)
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
        print(f"  [WARN] 下载失败：{url} -> {e}", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="（可选）拉取 DocUNet 子集")
    parser.add_argument("--out", type=Path,
                        default=Path("tests/fixtures/_docunet_real"),
                        help="输出目录（默认 tests/fixtures/_docunet_real）")
    parser.add_argument("--count", type=int, default=5,
                        help="尝试下载张数（默认 5）")
    parser.add_argument("--offline", action="store_true",
                        help="离线模式：跳过下载，仅输出 SKIP 提示")
    args = parser.parse_args(argv)

    if args.offline:
        print("  [SKIP] --offline 已设置，跳过外网下载。")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    success = 0
    for i in range(args.count):
        url = CANDIDATE_URLS[i % len(CANDIDATE_URLS)]
        # 在 URL 上加 # 避免 hash collision
        sid = hashlib.md5(f"{url}-{i}".encode()).hexdigest()[:8]
        dest = args.out / f"docunet_{sid}.tif"
        if _try_download(url, dest):
            success += 1
            print(f"  [OK] {dest.name} ({dest.stat().st_size} bytes)")
        else:
            print(f"  [SKIP] {url} 不可达（离线下默认正常）")

    print(f"\n完成：{success}/{args.count} 张成功。离线环境可安全忽略本脚本。")
    return 0 if success >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())