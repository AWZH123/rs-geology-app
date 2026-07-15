# -*- coding: utf-8 -*-
"""
批量处理队列
- 顺序执行多个工作流
- 进度跟踪与结果汇总
- 支持错误跳过或中断
"""

import logging
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .workflow import Workflow, WorkflowError

logger = logging.getLogger('rs_geology')


class BatchTask:
    """单个批处理任务。"""

    def __init__(self, name: str, workflow_dict: Dict, output_dir: str = '.'):
        self.name = name
        self.workflow_dict = workflow_dict
        self.output_dir = output_dir
        self.status = 'pending'  # pending, running, success, failed
        self.message = ''
        self.result = None


class BatchQueue:
    """批处理队列管理器。"""

    def __init__(self, on_progress: Optional[Callable] = None,
                 on_task_finished: Optional[Callable] = None):
        self.tasks: List[BatchTask] = []
        self.on_progress = on_progress
        self.on_task_finished = on_task_finished
        self._cancelled = False

    def add_task(self, name: str, workflow_dict: Dict, output_dir: str = '.') -> BatchTask:
        """添加工作流任务。"""
        task = BatchTask(name, workflow_dict, output_dir)
        self.tasks.append(task)
        return task

    def add_from_json(self, json_path: str, output_dir: str = '.') -> BatchTask:
        """从 JSON 文件加载工作流并添加为任务。"""
        path = Path(json_path)
        with open(path, 'r', encoding='utf-8') as f:
            wf = json.load(f)
        name = wf.get('name', path.stem)
        return self.add_task(name, wf, output_dir)

    def clear(self):
        """清空队列。"""
        self.tasks.clear()
        self._cancelled = False

    def cancel(self):
        """请求取消后续任务。"""
        self._cancelled = True

    def run(self) -> Dict:
        """
        顺序执行所有任务。
        返回汇总结果：{'total', 'success', 'failed', 'results'}。
        """
        summary = {'total': len(self.tasks), 'success': 0, 'failed': 0, 'results': []}

        for idx, task in enumerate(self.tasks):
            if self._cancelled:
                task.status = 'cancelled'
                task.message = '用户取消'
                continue

            task.status = 'running'
            self._emit_progress(idx, task)

            try:
                wf = Workflow.from_dict(task.workflow_dict)
                ctx = wf.run()
                task.status = 'success'
                task.message = '完成'
                task.result = {
                    'rs_data_shape': ctx.rs_data.shape if ctx.rs_data else None,
                    'outputs': ctx.outputs,
                }
                summary['success'] += 1
            except Exception as e:
                task.status = 'failed'
                task.message = str(e)
                logger.exception(f"批处理任务 {task.name} 失败")
                summary['failed'] += 1

            self._emit_progress(idx + 1, task)
            if self.on_task_finished:
                self.on_task_finished(idx, task)

        return summary

    def _emit_progress(self, completed: int, current_task: BatchTask):
        if self.on_progress:
            self.on_progress(completed, len(self.tasks), current_task)

    def to_summary_table(self) -> List[Dict]:
        """返回任务摘要列表。"""
        return [
            {
                'name': t.name,
                'status': t.status,
                'message': t.message,
            }
            for t in self.tasks
        ]
