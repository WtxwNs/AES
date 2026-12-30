from dataclasses import asdict

import torch
from torch import nn

from .control import Scheduler
from .sac import target_entropy
from .variants.blend import Blend, blends
from .variants.explore import action_rules, scale_cooling
from .variants.feedback import Feedback, rules


SELECTED = {
    "sac": ("blend", "mixs1"),
    "ppo": ("balance", "px4"),
    "sql": ("hazard", "qh11"),
    "meow": ("recover", "mh13"),
}


def selected_rule(algorithm):
    _, label = SELECTED[algorithm]
    factory = {"sac": blends, "ppo": action_rules, "sql": rules, "meow": rules}[algorithm]
    return next(rule for rule in factory(algorithm) if rule.name == label)


class EntropySchedule(nn.Module):
    def __init__(self, algorithm, *, action_dim, device="cpu"):
        super().__init__()
        if algorithm not in SELECTED or not isinstance(action_dim, int) or action_dim < 1:
            raise ValueError((algorithm, action_dim))
        self.algorithm = algorithm
        self.action_dim = action_dim
        self.rule = selected_rule(algorithm)
        rows = [{"rule": asdict(self.rule)}]
        if algorithm == "ppo":
            self.controller = Scheduler(rows, device)
            scale_cooling(self.controller, rows, action_dim)
        elif algorithm == "sac":
            self.controller = Blend(rows, device)
            self.register_buffer("initial", self.controller.base.new_tensor([[self.rule.initial_entropy]]))
            self.register_buffer("final", self.controller.base.new_tensor([[self.rule.final_entropy]]))
        else:
            self.controller = Feedback(rows, device)

    @torch.no_grad()
    def forward(self, td_errors, *, terminated=None, log_alpha=None):
        # 每个实例管理一个学习器，双 Q 网络在同一批样本中提供两列 TD 误差。
        if not td_errors.ndim or not td_errors.numel():
            raise ValueError("请传入一批 TD 误差")
        if (self.algorithm == "sac") != (log_alpha is not None):
            raise ValueError("仅 SAC 需要传入当前的 log_alpha")
        errors = td_errors.detach().float().reshape(1, -1)
        if self.algorithm == "ppo":
            if terminated is not None:
                raise ValueError("PPO 只需要 TD 误差")
            value = self.controller.update(errors)
        else:
            if terminated is None or terminated.dtype != torch.bool or terminated.numel() != len(td_errors):
                raise ValueError("每条转移需要对应一个布尔类型的自然终止标志")
            done = terminated.reshape(1, -1)
            if self.algorithm == "sac":
                self.controller.observe_termination(done)
                value = self.controller.update(errors, log_alpha.reshape(1, 1))
            else:
                value = self.controller(errors, done)
        return value.reshape(()).clone()

    @torch.no_grad()
    def sac_target_entropy(self):
        if self.algorithm != "sac":
            raise ValueError("只有 SAC 使用目标熵")
        return target_entropy(self.controller, self.initial, self.final, self.action_dim).reshape(())
