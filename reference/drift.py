from __future__ import annotations

import math

import numpy as np

from .config import Run


def change_points(run: Run) -> tuple[int, ...]:
    width = run.task.steps // run.drift.segments
    return tuple(i * width for i in range(1, run.drift.segments))


class DriftSchedule:
    def __init__(self, run: Run):
        self.cfg = run.drift
        self.pattern = run.pattern
        self.horizon = run.task.steps
        self.toy = run.task.family == "toy"
        if self.toy:
            self.ranges = ((0.0, self.cfg.goal_distance), (0.0, self.cfg.goal_distance))
        elif run.task.family == "mujoco":
            self.ranges = (self.cfg.mass, self.cfg.friction)
        else:
            self.ranges = (self.cfg.gravity, self.cfg.damping)
        self.base = (0.0, 0.0) if self.toy else (1.0, 1.0)
        self.jumps = [self.base]
        for index in range(1, self.cfg.segments):
            if self.toy:
                self.jumps.append((self.cfg.goal_distance * (index % 2), 0.0))
            else:
                rng = np.random.default_rng(self.cfg.seed + index)
                self.jumps.append(tuple(rng.uniform(lo, hi) for lo, hi in self.ranges))

    def interpolate(self, fraction: float) -> tuple[float, float]:
        return tuple(lo + (hi - lo) * fraction for lo, hi in self.ranges)

    def at(self, step: int) -> tuple[float, float]:
        if not 0 <= step <= self.horizon:
            raise ValueError("交互步数超出训练预算")
        if self.pattern == "steady":
            return self.base

        # 用整数划分区间，末次评估属于最后一段，不在训练终点引入新的突变。
        index, remainder = divmod(step * self.cfg.segments, self.horizon)
        if step == self.horizon:
            index, remainder = self.cfg.segments - 1, self.horizon
        local = remainder / self.horizon
        if self.pattern == "abrupt":
            return self.jumps[index]
        if self.pattern == "linear":
            # 每段跨越指定范围，相邻区间反向插值，保持参数连续。
            fraction = local if index % 2 == 0 else 1 - local
            if self.toy:
                return self.cfg.goal_distance * fraction, 0.0
            return self.interpolate(fraction)
        if self.pattern == "periodic":
            phase = 2 * math.pi * local
            if self.toy:
                a = self.cfg.goal_amplitude
                return a * math.sin(phase), a * math.cos(phase)
            return self.interpolate(0.5 * (1 + math.sin(phase)))
        if self.pattern == "mixed":
            if index == 0:
                return self.base
            # 采用公开实现的分段组合方式，Toy 将突变和线性位移分配到两个坐标轴。
            w = self.cfg.mixed_weight
            even = index % 2 == 0
            if self.toy:
                distance = self.cfg.goal_distance
                return (1 if even else -1) * w * distance, (1 - w) * distance * local
            return self.interpolate(w * float(even) + (1 - w) * local)
        raise ValueError(f"未知漂移模式 {self.pattern}")
