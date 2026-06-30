"""Anchor CLI · task 33/34 deepening of task 11.

提供 ``flipwarden anchor`` 子命令：

- ``flipwarden anchor list [--json]``           列出全部已注册的锚定后端（含元信息）
- ``flipwarden anchor show <name> [--json]``     显示某个后端的构造参数 + 实际可联通性
- ``flipwarden anchor test <name> [--root <hex>]`` 跑一次 happy-path 锚定（验证单一后端联通性）
- ``flipwarden anchor resolve <name>``          校验后端名是否合法（force='mock' 默认值语义）
- ``flipwarden anchor build --name <name> [--worm-dir <d>] [--endpoint <u>]``  工厂构造

CLI 参数 ``--anchor <name>`` 用于在 ``flipwarden eval`` 等子命令中覆盖
``rules/config.yaml`` 默认 ``ledger.anchor_backend = "mock"``；等价于
``force_default_anchor()`` 帮调用方先 resolve 一次。

设计要点
~~~~~~~~

- **零外网**：所有后端的实际锚定调用仅在 ``127.0.0.1`` 范围内（task 11
  ``_ensure_loopback`` 强约束）；HTTP 出站不通也不影响 mock 后端。
- **force='mock' 默认值**：任何 CLI 入口若未指定 ``--anchor``，一律回退
  ``ANCHOR_BACKEND_MOCK``（"mock"）— 与 NEWS_SEED「数据不出科」一致。
- **单入口**：每个子命令都是 standalone 函数，便于 pytest 直接 import + 测试。
- **结构化输出**：默认 human-readable；``--json`` 输出 JSON 便于脚本消费。
- **退出码**：0=成功；1=参数或运行时错误；2=后端不可用（fallback 失败）。

参数解析的根级钩子（_build_anchor_parser + _dispatch）由
``flipwarden/ledger/cli.py`` 的 ``build_anchor_parser`` / ``_cli_anchor_dispatch`` 暴露。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .anchor import (
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK,
    ANCHOR_BACKEND_MOCK_TSA,
    ANCHOR_BACKEND_NAMES,
    ANCHOR_BACKEND_RFC3161,
    ANCHOR_STATUS_FAILED,
    ANCHOR_STATUS_OK,
    AnchorBackend,
    AnchorError,
    AnchorReceipt,
    build,
    get,
    list_backends,
)
from .store import LedgerStore


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# 默认锚定根（与 sm3 输出等长 64 hex；便于 CLI 冒烟）
DEFAULT_TEST_ROOT = (
    "a" * 64  # 64-char hex，合法 merkle_root shape（具体语义不影响 anchor 调用）
)
DEFAULT_TEST_TIMESTAMP = "2026-06-30T12:00:00Z"
DEFAULT_TEST_NODE_COUNT = 1

# 端点默认值（loopback 唯一；与 task 11 锚点完全一致）
DEFAULT_RFC3161_ENDPOINT = "http://127.0.0.1:7790/rfc3161/tsa"
DEFAULT_JUDICIAL_ENDPOINT = "http://127.0.0.1:7791/judicial/store"


# ---------------------------------------------------------------------------
# 注册表 / 工厂辅助
# ---------------------------------------------------------------------------


def force_default_anchor(name: Optional[str] = None) -> str:
    """把 None / 非法 anchor name 强制回退到 ``ANCHOR_BACKEND_MOCK``。

    这是 ``force='mock'`` 默认值的统一入口；任何 CLI / API 入口都应先
    调一次本函数再交给 ``build(name, **kwargs)``。
    """
    if not name:
        return ANCHOR_BACKEND_MOCK
    if not isinstance(name, str):
        return ANCHOR_BACKEND_MOCK
    name = name.strip()
    if not name:
        return ANCHOR_BACKEND_MOCK
    if name not in ANCHOR_BACKEND_NAMES:
        return ANCHOR_BACKEND_MOCK
    return name


def _backend_kind_description(name: str) -> str:
    """后端中文简述（CLI 输出用）。"""
    return {
        ANCHOR_BACKEND_LOCALWORM: "本地只写一次目录（默认主路径，零外网）",
        ANCHOR_BACKEND_MOCK_TSA: "带可信时间戳的 mock TSA（零外网）",
        ANCHOR_BACKEND_RFC3161: "RFC 3161 TSA 协议 mock（HTTP 127.0.0.1 only）",
        ANCHOR_BACKEND_JUDICIAL: "司法链存证 mock（HTTP 127.0.0.1 only）",
        ANCHOR_BACKEND_MOCK: "MockTSA 别名（CLI 默认值，零外网）",
    }.get(name, "(未知后端)")


# ---------------------------------------------------------------------------
# 子命令入口
# ---------------------------------------------------------------------------


def build_anchor_parser(parent: argparse._SubParsersAction) -> None:
    """把 ``anchor`` 子命令挂到主解析器。"""
    p_anchor = parent.add_parser(
        "anchor", help="4 种锚定后端的查询 / 联通性 / 工厂构造入口"
    )
    anchor_sub = p_anchor.add_subparsers(dest="anchor_cmd", required=True)

    # ---- list -----------------------------------------------------------
    p_list = anchor_sub.add_parser("list", help="列出已注册锚定后端")
    p_list.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ---- show ------------------------------------------------------------
    p_show = anchor_sub.add_parser(
        "show", help="显示某个后端的元信息（构造参数 + 默认值）"
    )
    p_show.add_argument("name", help="后端名（worm / mock_tsa / rfc3161 / judicial / mock）")
    p_show.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ---- test ------------------------------------------------------------
    p_test = anchor_sub.add_parser(
        "test", help="跑一次 happy-path 锚定（验证单一后端联通性）"
    )
    p_test.add_argument(
        "name", help="后端名（worm / mock_tsa / rfc3161 / judicial / mock）"
    )
    p_test.add_argument(
        "--root",
        default=DEFAULT_TEST_ROOT,
        help=f"待锚定的 Merkle 根（64 hex，默认 {DEFAULT_TEST_ROOT[:8]}…）",
    )
    p_test.add_argument(
        "--timestamp",
        default=DEFAULT_TEST_TIMESTAMP,
        help=f"锚定时间戳（ISO 8601 UTC，默认 {DEFAULT_TEST_TIMESTAMP}）",
    )
    p_test.add_argument(
        "--node-count",
        type=int,
        default=DEFAULT_TEST_NODE_COUNT,
        help="批次节点数（默认 1）",
    )
    p_test.add_argument(
        "--worm-dir",
        default=None,
        help="LocalWORM 后端的目录（默认 ./data/worm）",
    )
    p_test.add_argument(
        "--endpoint",
        default=None,
        help="RFC3161TSA / JudicialChainMock 的 endpoint（默认 loopback 0 号端口）",
    )
    p_test.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ---- resolve ---------------------------------------------------------
    p_resolve = anchor_sub.add_parser(
        "resolve", help="校验后端名是否合法；非法 / None 强制回退 mock"
    )
    p_resolve.add_argument(
        "name", nargs="?", default=None, help="待校验的后端名（缺省视作空）"
    )
    p_resolve.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ---- build -----------------------------------------------------------
    p_build = anchor_sub.add_parser(
        "build", help="工厂构造：按名 + 构造参数实例化后端（不实际锚定）"
    )
    p_build.add_argument(
        "--name", required=True, help="后端名（worm / mock_tsa / rfc3161 / judicial / mock）"
    )
    p_build.add_argument(
        "--worm-dir", default=None, help="LocalWORM 后端的目录"
    )
    p_build.add_argument(
        "--endpoint", default=None, help="RFC3161TSA / JudicialChainMock 的 endpoint"
    )
    p_build.add_argument("--json", action="store_true", help="输出 JSON 格式")


# ---------------------------------------------------------------------------
# 工厂辅助
# ---------------------------------------------------------------------------


def _build_for_test(
    name: str,
    *,
    worm_dir: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> AnchorBackend:
    """把 CLI 参数映射到 ``build(name, **kwargs)``。"""
    name = force_default_anchor(name)
    if name == ANCHOR_BACKEND_LOCALWORM:
        if worm_dir is None:
            worm_dir = str(Path("data") / "worm")
        return build(name, worm_dir=Path(worm_dir))
    if name == ANCHOR_BACKEND_RFC3161:
        return build(name, endpoint=endpoint or DEFAULT_RFC3161_ENDPOINT)
    if name == ANCHOR_BACKEND_JUDICIAL:
        return build(name, endpoint=endpoint or DEFAULT_JUDICIAL_ENDPOINT)
    if name in (ANCHOR_BACKEND_MOCK, ANCHOR_BACKEND_MOCK_TSA):
        return build(name)
    raise ValueError(f"不支持的 anchor 后端：{name!r}")


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def _cli_anchor_list(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="flipwarden anchor list",
        description="列出已注册的锚定后端",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(list(argv))

    rows = []
    for n in list_backends():
        rows.append(
            {
                "name": n,
                "description": _backend_kind_description(n),
                "is_default": (n == ANCHOR_BACKEND_MOCK),
            }
        )
    if args.json:
        out = {
            "schema_version": "anchor_list/1",
            "count": len(rows),
            "backends": rows,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    print(f"# anchor list · {len(rows)} 个已注册后端（默认 = mock）")
    for r in rows:
        marker = " *" if r["is_default"] else "  "
        print(f"{marker} {r['name']:<10}  {r['description']}")
    return 0


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


def _cli_anchor_show(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="flipwarden anchor show",
        description="显示某个后端的元信息（构造参数 + 默认值）",
    )
    parser.add_argument("name", help="后端名")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(list(argv))

    name = args.name
    if name not in ANCHOR_BACKEND_NAMES:
        print(
            f"[error] unknown anchor backend: {name!r} (registered: {list_backends()})",
            file=sys.stderr,
        )
        return 1

    info: Dict[str, Any] = {
        "name": name,
        "description": _backend_kind_description(name),
        "is_default": (name == ANCHOR_BACKEND_MOCK),
        "default_construction": None,
        "outbound_channel": "127.0.0.1 only" if name in (
            ANCHOR_BACKEND_RFC3161,
            ANCHOR_BACKEND_JUDICIAL,
        ) else "zero-outbound (local only)",
    }
    if name == ANCHOR_BACKEND_LOCALWORM:
        info["default_construction"] = {
            "worm_dir": "<data_dir>/worm/<YYYY-MM-DD>/<root>.json",
        }
    elif name == ANCHOR_BACKEND_RFC3161:
        info["default_construction"] = {"endpoint": DEFAULT_RFC3161_ENDPOINT}
    elif name == ANCHOR_BACKEND_JUDICIAL:
        info["default_construction"] = {"endpoint": DEFAULT_JUDICIAL_ENDPOINT}
    elif name in (ANCHOR_BACKEND_MOCK, ANCHOR_BACKEND_MOCK_TSA):
        info["default_construction"] = {"secret": "case-flip-live-warden/mock-tsa"}

    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"# anchor show · {info['name']}")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return 0


# ---------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------


def _cli_anchor_test(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="flipwarden anchor test",
        description="跑一次 happy-path 锚定（验证单一后端联通性）",
    )
    parser.add_argument("name", help="后端名")
    parser.add_argument(
        "--root",
        default=DEFAULT_TEST_ROOT,
        help="待锚定的 Merkle 根（64 hex）",
    )
    parser.add_argument(
        "--timestamp", default=DEFAULT_TEST_TIMESTAMP, help="锚定时间戳（ISO 8601 UTC）"
    )
    parser.add_argument("--node-count", type=int, default=DEFAULT_TEST_NODE_COUNT)
    parser.add_argument("--worm-dir", default=None)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(list(argv))

    name = args.name
    if name not in ANCHOR_BACKEND_NAMES:
        print(
            f"[error] unknown anchor backend: {name!r} (registered: {list_backends()})",
            file=sys.stderr,
        )
        return 1
    if len(args.root) != 64 or any(c not in "0123456789abcdefABCDEF" for c in args.root):
        print(f"[error] --root must be 64 hex, got {args.root!r}", file=sys.stderr)
        return 1
    if args.node_count < 0:
        print(
            f"[error] --node-count must be >= 0, got {args.node_count}",
            file=sys.stderr,
        )
        return 1

    try:
        backend = _build_for_test(
            name, worm_dir=args.worm_dir, endpoint=args.endpoint
        )
    except (ValueError, TypeError) as exc:
        print(f"[error] failed to build anchor: {exc}", file=sys.stderr)
        return 1

    try:
        receipt: AnchorReceipt = backend.anchor(
            args.root, args.timestamp, node_count=args.node_count
        )
    except AnchorError as exc:  # 4xx/5xx 转换异常
        print(f"[error] anchor call failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        out = {
            "schema_version": "anchor_test/1",
            "backend": name,
            "request": {
                "merkle_root": args.root,
                "timestamp": args.timestamp,
                "node_count": args.node_count,
            },
            "receipt": receipt.to_dict(),
            "ok": receipt.status == ANCHOR_STATUS_OK,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if receipt.status == ANCHOR_STATUS_OK else 2

    if receipt.status == ANCHOR_STATUS_OK:
        print(f"# anchor test · {name} OK")
        print(f"  merkle_root   : {receipt.merkle_root}")
        print(f"  timestamp     : {receipt.timestamp}")
        print(f"  signature     : {receipt.signature[:32]}{'…' if len(receipt.signature) > 32 else ''}")
        print(f"  node_count    : {receipt.node_count}")
        print(f"  status        : {receipt.status}")
        if receipt.details:
            print(f"  details       : {receipt.details}")
        return 0
    print(f"# anchor test · {name} FAILED · status={receipt.status}")
    print(f"  details       : {receipt.details}")
    return 2


# ---------------------------------------------------------------------------
# resolve
# ---------------------------------------------------------------------------


def _cli_anchor_resolve(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="flipwarden anchor resolve",
        description="校验后端名是否合法；非法 / None 强制回退 mock（force='mock' 默认值语义）",
    )
    parser.add_argument(
        "name", nargs="?", default=None, help="待校验的后端名（缺省视作空）"
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(list(argv))

    requested = args.name
    resolved = force_default_anchor(requested)
    fell_back = (resolved == ANCHOR_BACKEND_MOCK) and (
        requested is None
        or not isinstance(requested, str)
        or requested.strip() == ""
        or requested not in ANCHOR_BACKEND_NAMES
    )

    info = {
        "requested": requested,
        "resolved": resolved,
        "fell_back_to_mock": fell_back,
        "is_default": (resolved == ANCHOR_BACKEND_MOCK),
    }
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"# anchor resolve")
    print(f"  requested          : {requested!r}")
    print(f"  resolved           : {resolved}")
    if fell_back:
        print(f"  (force='mock' 兜底 → ANCHOR_BACKEND_MOCK)")
    return 0


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _cli_anchor_build(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="flipwarden anchor build",
        description="工厂构造：按名 + 构造参数实例化后端（不实际锚定）",
    )
    parser.add_argument("--name", required=True, help="后端名")
    parser.add_argument("--worm-dir", default=None)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(list(argv))

    name = force_default_anchor(args.name)
    if name != args.name:
        print(
            f"[warn] --name {args.name!r} 非法或为空，已强制回退到 {name!r}",
            file=sys.stderr,
        )
    try:
        backend = _build_for_test(name, worm_dir=args.worm_dir, endpoint=args.endpoint)
    except (ValueError, TypeError) as exc:
        print(f"[error] build failed: {exc}", file=sys.stderr)
        return 1

    info = {
        "name": backend.name,
        "type": type(backend).__name__,
        "is_subclass_of_AnchorBackend": isinstance(backend, AnchorBackend),
    }
    # 收集构造参数（不依赖 backend 内部接口）
    if hasattr(backend, "worm_dir"):
        info["worm_dir"] = str(backend.worm_dir)
    if hasattr(backend, "endpoint"):
        info["endpoint"] = backend.endpoint
    if hasattr(backend, "secret"):
        info["secret"] = backend.secret
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"# anchor build · {info['name']} ({info['type']})")
    for k, v in info.items():
        if k in ("name", "type", "is_subclass_of_AnchorBackend"):
            continue
        print(f"  {k:<10} : {v}")
    return 0


# ---------------------------------------------------------------------------
# 主 dispatch
# ---------------------------------------------------------------------------


def _cli_anchor_dispatch(args: argparse.Namespace) -> int:
    if args.anchor_cmd == "list":
        argv = []
        if getattr(args, "json", False):
            argv.append("--json")
        return _cli_anchor_list(argv)
    if args.anchor_cmd == "show":
        argv = [args.name]
        if getattr(args, "json", False):
            argv.append("--json")
        return _cli_anchor_show(argv)
    if args.anchor_cmd == "test":
        argv = [args.name]
        if args.root:
            argv += ["--root", args.root]
        if args.timestamp:
            argv += ["--timestamp", args.timestamp]
        argv += ["--node-count", str(args.node_count)]
        if args.worm_dir:
            argv += ["--worm-dir", args.worm_dir]
        if args.endpoint:
            argv += ["--endpoint", args.endpoint]
        if getattr(args, "json", False):
            argv.append("--json")
        return _cli_anchor_test(argv)
    if args.anchor_cmd == "resolve":
        argv = [args.name] if args.name else []
        if getattr(args, "json", False):
            argv.append("--json")
        return _cli_anchor_resolve(argv)
    if args.anchor_cmd == "build":
        argv = ["--name", args.name]
        if args.worm_dir:
            argv += ["--worm-dir", args.worm_dir]
        if args.endpoint:
            argv += ["--endpoint", args.endpoint]
        if getattr(args, "json", False):
            argv.append("--json")
        return _cli_anchor_build(argv)
    print(f"[error] unknown anchor sub-command: {args.anchor_cmd}", file=sys.stderr)
    return 1


__all__ = [
    # 注册表辅助
    "force_default_anchor",
    # parser 入口
    "build_anchor_parser",
    # dispatch
    "_cli_anchor_dispatch",
    # 子命令实现（便于 pytest 直接测试）
    "_cli_anchor_list",
    "_cli_anchor_show",
    "_cli_anchor_test",
    "_cli_anchor_resolve",
    "_cli_anchor_build",
    # 常量
    "DEFAULT_TEST_ROOT",
    "DEFAULT_TEST_TIMESTAMP",
    "DEFAULT_TEST_NODE_COUNT",
    "DEFAULT_RFC3161_ENDPOINT",
    "DEFAULT_JUDICIAL_ENDPOINT",
]
