from dataclasses import asdict, dataclass, replace

import torch

from driftlab.control import Rule, Scheduler, target
from driftlab.sac import SAC
from .explore import Normalize


@dataclass(frozen=True)
class BlendRule(Rule):
    start_weight: float = 0.
    end_weight: float = 0.
    failure_scale: float = .005
    heat_start: float = .34
    heat_end: float = .012
    heat_length: float = 1200.
    heat_gain: float = .55
    heat_limit: float = .30


def blends(algo):
    if algo != "sac":
        return []
    base = [
        (.57,-.93,-.31,26800,.92,3.6,.66,.52),
        (.92,-.93,-.63,39000,.48,2.65,.43,.7),
        (.51,-.77,-.95,28000,.65,4.,-.46,.78)
    ]
    grid = [
        (0,.14,.94,.006,.34,.012,1200,.55,.3,.019,1.13),
        (0,.31,.88,.012,.55,.009,2200,.4,.37,.018,1.24),
        (0,.68,.18,.003,.44,.013,1700,.64,.31,.026,1.14),
        (1,.28,.91,.004,.48,.016,2100,.48,.32,.023,.92),
        (1,.16,.64,.012,.57,.012,2400,.37,.41,.017,1.22),
        (2,.38,.93,.006,.34,.014,1150,.53,.29,.021,1.05),
        (0,.06,.71,.009,.33,.012,1300,.48,.27,.024,1.1),
        (0,.23,.82,.005,.50,.011,1800,.53,.34,.020,1.18),
        (0,.32,.95,.009,.41,.011,1750,.54,.31,.0185,1.23),
        (0,.26,.8,.017,.61,.009,2380,.46,.39,.016,1.26),
        (0,.48,.86,.009,.57,.007,2720,.33,.41,.021,1.1),
        (0,.21,.73,.009,.61,.012,1980,.52,.39,.024,1.12),
        (0,.34,.83,.012,.52,.011,2300,.43,.35,.017,1.22)
    ]
    out = []
    for i,(idx,low,high,hazard,first,last,duration,gain,limit,scale,power) in enumerate(grid):
        temperature = base[idx]
        rule = replace(target(f"mixs{i}",*temperature[:6]), ratio_power=temperature[6],
                       long_weight=temperature[7], heating_only=idx == 0, scale=scale, power=power)
        out.append(BlendRule(**asdict(rule),start_weight=low,end_weight=high,failure_scale=hazard,
                             heat_start=first,heat_end=last,heat_length=duration,heat_gain=gain,
                             heat_limit=limit))
    return out


class Blend(Scheduler):
    def __init__(self,rows,device):
        super().__init__(rows,device)
        for key in ("start_weight","end_weight","failure_scale","heat_start","heat_end",
                    "heat_length","heat_gain","heat_limit"):
            self.register_buffer(key,torch.tensor([[r["rule"][key]] for r in rows],
                                                  device=device,dtype=torch.float32))
        self.register_buffer("failures",torch.zeros_like(self.base))

    @torch.no_grad()
    def observe(self,discount):
        self.observe_termination(discount == 0.)

    @torch.no_grad()
    def observe_termination(self, terminated):
        rate = terminated.float().mean(1,keepdim=True)
        self.failures.copy_(torch.where(self.count == 0,rate,torch.lerp(self.failures,rate,.025)))

    def temperature(self,log_alpha):
        automatic = super().temperature(log_alpha)
        # 依据自然终止的频率，在直接响应 TD 误差和 SAC 的自动温度之间连续插值。
        recent = -torch.expm1(-self.failures/self.failure_scale)
        share = torch.lerp(self.start_weight,self.end_weight,recent)
        decay = torch.exp(-(self.count-1.)/self.heat_length)
        level = self.heat_end + self.scale*self.fast.clamp_min(1.e-7).pow(self.power)
        direct = (level+(self.heat_start-self.heat_end)*decay)*(1.+self.heat_gain*self.surprise)
        return torch.lerp(torch.minimum(direct,self.heat_limit),automatic,share)


class BlendSAC(Normalize,SAC):
    def __init__(self,rows,cfg,space,rng):
        super().__init__(rows,cfg,space,rng)
        self.schedule = Blend(rows,rng.device)

    def update(self,batch):
        self.schedule.observe(batch[-1])
        return super().update(batch)
