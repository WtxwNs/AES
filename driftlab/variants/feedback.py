from dataclasses import asdict, dataclass

import torch

from driftlab.control import Rule, Scheduler, adaptive, plateau
from driftlab.meow import MEow
from driftlab.sql import SQL


@dataclass(frozen=True)
class FeedbackRule(Rule):
    recovery: float = 0.
    risk_scale: float = .01
    sensitivity: float = 0.


def safety(rule, level, scale, power):
    if not 0. < level <= rule.cap or scale <= 0.:
        raise ValueError(rule)
    return FeedbackRule(**asdict(rule), recovery=level, risk_scale=scale, sensitivity=power)


def rules(algo):
    if algo == "sql":
        return [safety(plateau(f"qh{i}", start, floor, decay, gain, level, 1.48, shape),
                       recovery, risk, power)
                for i, (start, floor, decay, gain, level, shape, recovery, risk, power) in enumerate([
                    (.76,.17,6350,.20,.046,1.9,.86,.003,.25),
                    (.73,.125,6800,.25,.035,1.7,.94,.008,.5),
                    (.82,.165,8700,.34,.045,2.1,1.03,.005,.25),
                    (.75,.18,9200,.26,.04,1.9,.76,.012,.6),
                    (.78,.24,5600,.33,.032,1.7,.9,.0015,-.45),
                    (.83,.14,11900,.36,.035,2.25,1.,.0035,.16),
                    (.88,.14,7250,.19,.024,1.65,.94,.002,-.16),
                    (.79,.18,6300,.17,.012,1.9,.86,.0015,.2),
                    (.83,.12,7400,.35,.026,1.8,.98,.0035,.32),
                    (.88,.16,7000,.28,.02,2.3,.84,.006,-.27),
                    (.95,.2,14000,.36,.043,2.4,.7,.0025,.1),
                    (.84,.145,12400,.19,.054,2.55,.84,.001,-.35)
                ])]
    if algo == "meow":
        return [safety(adaptive(f"mh{i}", start, floor, decay, gain, level, 1.4),
                       recovery, risk, power)
                for i, (start, floor, decay, gain, level, recovery, risk, power) in enumerate([
                    (.86,.115,1640,.27,.12,.46,.009,.5),
                    (1.08,.16,2050,.24,.162,.47,.018,.15),
                    (.9,.136,1730,.22,.157,.32,.007,.4),
                    (1.13,.13,1850,.36,.15,.32,.033,.28),
                    (.83,.19,1080,.24,.12,.58,.022,.14),
                    (.92,.18,1240,.16,.125,.42,.004,-.35),
                    (.94,.17,2050,.26,.16,.65,.004,.4),
                    (1.25,.15,2350,.32,.145,.55,.007,.36),
                    (.94,.18,2060,.26,.16,.71,.003,.26),
                    (1.08,.125,1780,.19,.14,.86,.004,.18),
                    (.86,.205,2500,.32,.12,.76,.0018,-.17),
                    (1.14,.15,2050,.24,.15,.94,.007,.34),
                    (.96,.178,1950,.26,.15,.68,.008,-.23),
                    (1.05,.19,2600,.36,.13,.81,.002,.51)
                ])]
    return []


class Feedback(Scheduler):
    def __init__(self, rows, device):
        super().__init__(rows, device)
        for key, default in [("risk_scale", .01), ("sensitivity", 0.), ("recovery", 0.)]:
            value = [[r["rule"].get(key, default)] for r in rows]
            self.register_buffer(key, torch.tensor(value, device=device, dtype=torch.float32))
        self.register_buffer("rate", torch.zeros_like(self.base))

    @torch.no_grad()
    def observe(self, terminated):
        # 只统计训练中的自然终止。时间截断和评估数据均不参与估计。
        current = terminated.flatten(1).float().mean(1, keepdim=True)
        self.rate.copy_(torch.where(self.count == 0, current, torch.lerp(self.rate, current, .025)))

    @torch.no_grad()
    def update(self, residuals, log_alpha=None, terminated=None):
        alpha = super().update(residuals, log_alpha, terminated)
        # 近期失败率越高，熵系数越接近恢复探索所需的水平。
        fraction = -torch.expm1(-self.rate/self.risk_scale)
        change = (self.fast+1.e-6)/(self.slow+1.e-6)
        recovery = self.recovery*change.pow(self.sensitivity).clamp(.67, 1.5)
        adjusted = torch.lerp(alpha, recovery, fraction).clamp(self.floor, self.cap)
        value = torch.where(self.recovery > 0., adjusted, alpha)
        self.sum_weight.add_(value-alpha)
        self.sum_square.add_(value.square()-alpha.square())
        self.weight.copy_(value)
        return self.weight

    def forward(self, residuals, terminated):
        self.observe(terminated)
        return self.update(residuals, terminated=terminated)


class FeedbackSQL(SQL):
    def __init__(self, rows, cfg, space, rng):
        super().__init__(rows, cfg, space, rng)
        self.schedule = Feedback(rows, rng.device)

    def update(self, batch):
        self.schedule.observe(batch[-1] == 0.)
        return super().update(batch)


class FeedbackMEow(MEow):
    def __init__(self, rows, cfg, space, rng):
        super().__init__(rows, cfg, space, rng)
        self.schedule = Feedback(rows, rng.device)

    def update(self, batch):
        self.schedule.observe(batch[-1] == 0.)
        return super().update(batch)
