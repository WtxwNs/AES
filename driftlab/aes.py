import json
from dataclasses import asdict
from pathlib import Path

import torch

from .control import Rule, Scheduler


class AES(Scheduler):
    def __init__(self, rule: Rule, device="cpu", learners=1):
        if learners <= 0:
            raise ValueError("并行策略数量必须为正数")
        if rule.mode == "auto" and (rule.boost or rule.initial_entropy != rule.final_entropy):
            raise ValueError("目标熵随时间变化的实验需使用 driftlab.sac.SAC")
        super().__init__([{"rule": asdict(rule)} for _ in range(learners)], device)
        self.rule = rule
        self.learners = learners

    @classmethod
    def from_results(cls, group, algorithm, device="cpu", learners=1,
                     path=Path(__file__).with_name("entropy_rules.json")):
        settings = json.loads(Path(path).read_text(encoding="utf-8"))
        config = settings[group][algorithm]
        return cls(Rule(**config["rule"]), device=device, learners=learners)

    @torch.no_grad()
    def forward(self, residuals, log_alpha=None, terminated=None):
        # 单条策略可直接传入整批 TD 误差，多条策略共用第一个维度进行并行计算。
        if residuals.numel() == 0:
            raise ValueError("TD 误差不能为空")
        if self.learners > 1 and (residuals.ndim < 2 or residuals.shape[0] != self.learners):
            raise ValueError("TD 误差的首个维度应等于并行策略数量")
        if (self.rule.mode == "auto") != (log_alpha is not None):
            raise ValueError("仅使用 SAC 自动温度的调度需要传入 log_alpha")
        if log_alpha is not None:
            log_alpha = log_alpha.reshape(self.learners, 1)
            if not self.relative:
                self.weight.copy_(log_alpha.exp())
        if self.survival:
            if terminated is None or terminated.dtype != torch.bool:
                raise ValueError("请传入自然终止的布尔标志")
            if self.learners > 1 and (terminated.ndim < 2 or terminated.shape[0] != self.learners):
                raise ValueError("终止标志的首个维度应等于并行策略数量")
            terminated = terminated.reshape(self.learners, -1)
        batch = residuals.reshape(self.learners, -1).float()
        return self.update(batch, log_alpha, terminated).flatten().clone()
