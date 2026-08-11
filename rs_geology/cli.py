# -*- coding: utf-8 -*-
"""
命令行接口 (CLI)
支持无头运行工作流、验证工作流、列出可用操作。

用法示例:
  python -m rs_geology workflow run workflow.json
  python -m rs_geology workflow validate workflow.json
  python -m rs_geology workflow ops
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from rs_geology.config.config import setup_logging
from rs_geology.core.workflow import Workflow, validate_workflow, list_available_ops

logger = logging.getLogger('rs_geology')


def _setup_log():
    setup_logging()


def cmd_workflow_run(args):
    wf = Workflow.load(args.workflow)
    logger.info(f"加载工作流: {wf.name}")

    def progress(current, total, name):
        print(f"[{current}/{total}] {name}")

    ctx = wf.run(progress_callback=progress)
    print(f"工作流执行完成，输出目录: {wf.output_dir}")
    return 0


def cmd_workflow_validate(args):
    with open(args.workflow, 'r', encoding='utf-8') as f:
        data = json.load(f)
    errors = validate_workflow(data)
    if errors:
        print("工作流校验失败:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("工作流校验通过")
    return 0


def cmd_workflow_ops(args):
    print("支持的操作:")
    for op in list_available_ops():
        print(f"  - {op}")
    return 0


def cmd_demo(args):
    from rs_geology.core.demo import run_demo
    result = run_demo(args.output, size=args.size)
    print("演示完成，产物：")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


def main(argv=None):
    _setup_log()
    parser = argparse.ArgumentParser(
        prog='rs_geology',
        description='遥感地质学专业软件命令行工具')
    subparsers = parser.add_subparsers(dest='command')

    # workflow 子命令
    wf_parser = subparsers.add_parser('workflow', help='工作流操作')
    wf_sub = wf_parser.add_subparsers(dest='wf_command')

    run_parser = wf_sub.add_parser('run', help='运行工作流')
    run_parser.add_argument('workflow', type=str, help='工作流 JSON 文件路径')
    run_parser.set_defaults(func=cmd_workflow_run)

    validate_parser = wf_sub.add_parser('validate', help='验证工作流')
    validate_parser.add_argument('workflow', type=str, help='工作流 JSON 文件路径')
    validate_parser.set_defaults(func=cmd_workflow_validate)

    ops_parser = wf_sub.add_parser('ops', help='列出支持的操作')
    ops_parser.set_defaults(func=cmd_workflow_ops)

    # demo 子命令
    demo_parser = subparsers.add_parser('demo', help='一键演示全流程（合成数据）')
    demo_parser.add_argument('--output', '-o', default='outputs/demo', help='输出目录')
    demo_parser.add_argument('--size', type=int, default=128, help='示例影像尺寸')
    demo_parser.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    if not getattr(args, 'func', None):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
