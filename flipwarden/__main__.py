"""flipwarden CLI · Phase 4 · task 8 入口。

注册子命令
~~~~~~~~~~

- ``flipwarden eval <tiff_path> [--rules <yaml>]``：对单张 TIFF 跑 4 路评分 + verdict 聚合
- ``flipwarden rules show [--rules <yaml>]``：打印当前规则阈值
- 后续 task（12/35/36/37）会追加 ``rules diff`` / ``rules signoff`` / ``ledger list`` / ``anchor test`` 等

设计要点
~~~~~~~~

- 主入口只做参数分发，具体逻辑在子模块的 ``_cli_*`` 函数里。
- 每个子命令都是 standalone 函数，便于 pytest 直接 import + 测试。
- 不引入 click/typer 等额外依赖，标准库 ``argparse`` 足够。
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flipwarden",
        description="病案翻拍现场实时留痕与质控盒 · Phase 4 调试 CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ---- eval --------------------------------------------------------
    p_eval = sub.add_parser(
        "eval",
        help="对单张 TIFF 跑模糊+缺角+错位+ONNX 4 路评分并产出 verdict",
    )
    p_eval.add_argument("tiff_path", help="TIFF 文件路径")
    p_eval.add_argument(
        "--rules",
        default=None,
        help="规则 YAML 路径；缺省走 rules/config.yaml → DEFAULT_RULES",
    )
    p_eval.add_argument(
        "--onnx-model",
        default=None,
        help="ONNX 模型路径（默认 mock fallback）",
    )
    p_eval.add_argument(
        "--anchor",
        default=None,
        help="锚定后端名（worm / mock_tsa / rfc3161 / judicial / mock）；"
        "覆盖 rules/config.yaml 的 ledger.anchor_backend 默认值；"
        "非法 / 缺省 → force='mock'",
    )
    p_eval.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ---- rules --------------------------------------------------------
    p_rules = sub.add_parser("rules", help="规则管理子命令")
    rules_sub = p_rules.add_subparsers(dest="rules_cmd", required=True)

    p_rules_show = rules_sub.add_parser("show", help="打印当前规则阈值")
    p_rules_show.add_argument(
        "--rules",
        default="rules/config.yaml",
        help="规则 YAML 路径",
    )

    p_rules_validate = rules_sub.add_parser(
        "validate", help="校验规则 YAML 字段类型（task 12/35 已贯通）"
    )
    p_rules_validate.add_argument("yaml_path", help="规则 YAML 路径")

    p_rules_diff = rules_sub.add_parser(
        "diff", help="字段级 diff（旧/新规则 YAML 路径）"
    )
    p_rules_diff.add_argument("old_yaml", help="旧规则 YAML 路径")
    p_rules_diff.add_argument("new_yaml", help="新规则 YAML 路径")
    p_rules_diff.add_argument("--json", action="store_true", help="输出 JSON 格式")

    p_rules_signoff = rules_sub.add_parser(
        "signoff", help="规则变更双签核（信息科 A + 信息科 B 必填）"
    )
    p_rules_signoff.add_argument("new_yaml", help="新规则 YAML 路径")
    p_rules_signoff.add_argument("--old", required=True, dest="old_yaml", help="旧规则 YAML 路径")
    p_rules_signoff.add_argument(
        "--by", nargs=2, required=True, help="两位签核人工号（必须不同）"
    )
    p_rules_signoff.add_argument("--note", required=True, help="变更理由 / 备注")
    p_rules_signoff.add_argument(
        "--data-dir", default="data", help="ledger 数据目录（默认 ./data）"
    )
    p_rules_signoff.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # ---- ledger -------------------------------------------------------
    # task 32 落地：``flipwarden ledger list`` / ``flipwarden ledger integrity-check``
    # task 34 深化：``flipwarden ledger anchor-switch record/list``
    from flipwarden.ledger.cli import build_ledger_list_parser  # noqa: E402

    build_ledger_list_parser(sub)
    # task 34：在 ledger 子命令下挂 anchor-switch
    from flipwarden.ledger.cli import build_anchor_switch_parser  # noqa: E402

    build_anchor_switch_parser(sub)

    # ---- anchor -------------------------------------------------------
    # task 33 深化：``flipwarden anchor list/show/test/resolve/build``
    from flipwarden.ledger.anchor_cli import build_anchor_parser  # noqa: E402

    build_anchor_parser(sub)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "eval":
        from flipwarden.quality.verdict import _cli_eval

        eval_argv = [args.tiff_path]
        if args.rules:
            eval_argv += ["--rules", args.rules]
        if args.onnx_model:
            eval_argv += ["--onnx-model", args.onnx_model]
        # task 33 深化：``--anchor <name>`` 覆盖 rules.yaml 默认值；
        # ``force='mock'`` 由 force_default_anchor() 在 CLI / API 一致处理
        if args.anchor:
            eval_argv += ["--anchor", args.anchor]
        if args.json:
            eval_argv.append("--json")
        return _cli_eval(eval_argv)

    if args.cmd == "rules":
        if args.rules_cmd == "show":
            from flipwarden.rules.config import _cli_rules_show

            return _cli_rules_show(["--rules", args.rules])
        if args.rules_cmd == "validate":
            from flipwarden.rules.config import _cli_rules_validate

            return _cli_rules_validate([args.yaml_path])
        if args.rules_cmd == "diff":
            from flipwarden.rules.diff import _cli_rules_diff

            argv_list = [args.old_yaml, args.new_yaml]
            if args.json:
                argv_list.append("--json")
            return _cli_rules_diff(argv_list)
        if args.rules_cmd == "signoff":
            from flipwarden.rules.signoff import _cli_rules_signoff

            argv_list = [
                args.new_yaml,
                "--old", args.old_yaml,
                "--by", args.by[0], args.by[1],
                "--note", args.note,
                "--data-dir", args.data_dir,
            ]
            if args.json:
                argv_list.append("--json")
            return _cli_rules_signoff(argv_list)

    if args.cmd == "ledger":
        from flipwarden.ledger.cli import _cli_ledger_dispatch

        return _cli_ledger_dispatch(args)

    if args.cmd == "anchor":
        from flipwarden.ledger.anchor_cli import _cli_anchor_dispatch

        return _cli_anchor_dispatch(args)

    if args.cmd == "anchor-switch":
        from flipwarden.ledger.anchor_events import _cli_anchor_switch_dispatch  # noqa: E402

        return _cli_anchor_switch_dispatch(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())