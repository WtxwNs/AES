from dataclasses import asdict, dataclass, replace

import torch

from driftlab.control import Rule, adaptive, delayed, onset, plateau, ratio, target
from driftlab.ppo import PPO
from driftlab.sac import SAC
from .feedback import FeedbackMEow, FeedbackSQL


@dataclass(frozen=True)
class ActionRule(Rule):
    action_power: float = 1.


def action_rules(algo):
    if algo != "ppo":
        return []
    grid = [
        (.010,.005,2500,.43,.87,.85),
        (.012,.009,5100,.33,.66,1.),
        (.014,.003,2150,.62,.73,.76),
        (.007,.015,3000,.42,.95,.57),
        (.000,.011,1600,.69,.74,.93),
        (.018,.008,3200,.48,.94,1.12),
        (.009,.004,6500,.32,.8,.24),
        (.010,.008,2050,.47,.84,.8),
        (.013,.009,3825,.45,.69,.64),
        (.011,.016,2100,.58,.95,.3)
    ]
    adaptive_rules = [ActionRule(**asdict(onset(f"dim{i}",initial,base,step,power,mix,.047)),
                                 action_power=exponent)
                      for i,(initial,base,step,power,mix,exponent) in enumerate(grid)]
    adaptive_rules += [
        ActionRule(**asdict(adaptive(f"px{i}",start,floor,decay,boost,scale,cap,power)),
                   action_power=dimension)
        for i,(start,floor,decay,boost,scale,cap,power,dimension) in enumerate([
            (.026,.006,3800,.49,.036,.032,1.,.82),
            (.030,.004,4400,.38,.031,.041,1.05,.47),
            (.022,.003,2800,.36,.043,.036,.85,.92),
            (.037,.005,5600,.25,.015,.044,.92,.78),
            (.024,.007,5100,.44,.021,.033,1.18,.33),
            (.035,.003,2450,.52,.027,.048,1.25,.63)
        ])
    ]
    return adaptive_rules + [
        ActionRule(**asdict(onset("dim1_off",.012,.009,5100,0.,.66,.047))),
        ActionRule(**asdict(onset("dim_constant",.012,.012,5100,0.,.66,.047)))
    ]


class ActionPPO(PPO):
    def __init__(self,rows,cfg,space,rng):
        super().__init__(rows,cfg,space,rng)
        # PPO 的熵损失沿动作维度求和，按动作维度调整探索系数的尺度。
        levels = [[(6./space.act)**r["rule"]["action_power"]] for r in rows]
        scales = torch.tensor(levels,device=rng.device,dtype=torch.float32)
        self.schedule.base.mul_(scales)
        self.schedule.initial_coef.mul_(scales)
        self.schedule.weight.mul_(scales)


def scale_cooling(schedule, rows, action_dim):
    # 对衰减曲线和 TD 误差项使用相同的维度修正，避免改变二者的相对强度。
    if action_dim < 1:
        raise ValueError("动作维度必须为正数")
    levels = [[(6. / action_dim) ** r["rule"]["action_power"]] for r in rows]
    scales = schedule.base.new_tensor(levels)
    for name in ("base", "floor", "cap", "scale", "weight"):
        getattr(schedule, name).mul_(scales)


class CoolingPPO(PPO):
    def __init__(self, rows, cfg, space, rng):
        super().__init__(rows, cfg, space, rng)
        scale_cooling(self.schedule, rows, space.act)


def experiments(algo):
    if algo == "sac":
        # 目标熵随学习进程变化，TD 残差相对历史水平上升时增加探索。
        curve = [
            (.47, -.36, -1.19, 16500, .74, 4.3, .37, .72),
            (.39, -.68, -1.02, 13000, .48, 5.2, .23, .84),
            (.66, -.51, -1.42, 23000, .45, 3.7, .42, .54),
            (.48, -.89, -.51, 18600, .37, 4.1, .41, .87),
            (.35, -.86, -1.07, 31500, 1.05, 4.5, .58, .35),
            (.51, -.77, -.95, 28000, .65, 4., -.46, .78),
            (.57, -.93, -.31, 26800, .92, 3.6, .66, .52),
            (.72, -.22, -.82, 7200, .74, 5.1, .25, .93)
        ]
        auto = [replace(target(f"e{i}", *params[:6]), ratio_power=params[6],
                        long_weight=params[7], heating_only=params[6] > 0)
                for i, params in enumerate(curve)]
        # 温度本身尚高时限制误差反馈，优先保证训练初期的探索强度。
        auto += [replace(target(f"b{i}", *p[:6]), ratio_power=p[6], long_weight=p[7],
                         temperature_scale=p[8]) for i,p in enumerate([
            (1.,-1.,-1.,1.,0.,1.,-.48,.87,.19),
            (1.,-1.,-1.,1.,0.,1.,.65,.78,.22),
            (.84,-.72,-1.08,22500,.52,2.25,-.52,.71,.15),
            (.92,-.93,-.63,39000,.48,2.65,.43,.7,.23),
            (.64,-.74,-1.23,34000,.61,3.4,-.28,.63,.13),
            (.74,-.77,-.87,19600,.73,2.9,-.65,.81,.32),
            (.56,-.62,-.98,29000,.85,4.15,-.36,.73,.14),
            (.62,-.8,-.48,58000,.65,3.7,.47,.84,.16)
        ])]
        # 目标熵、初始温度和温度优化器全部沿用 SAC 的默认设置。
        auto += [delayed(f"lag{i}",1.,start,power,history,heat,1.,-1.,1.)
                 for i,(start,power,history,heat) in enumerate([
                     (8400,.65,.85,True), (14000,-.47,.92,False),
                     (19500,.9,1.,True), (10600,.48,.42,False),
                     (28000,-.83,.8,False), (33000,.76,.67,True)
                 ])]
        direct = [adaptive(f"d{i}", *params) for i, params in enumerate([
            (.34,.012,1200,.55,.019,.30,1.13),
            (.31,.006,1900,.43,.033,.38,.84),
            (.43,.018,2400,.31,.022,.27,1.),
            (.54,.021,1550,.63,.014,.23,.95),
            (.35,.014,1100,.63,.037,.29,1.3),
            (.41,.009,1770,.27,.028,.34,1.18),
            (.58,.009,2700,.56,.017,.36,1.28),
            (.51,.021,3800,.38,.019,.38,1.05),
            (.33,.016,1700,.67,.014,.24,1.22),
            (.67,.012,5400,.45,.021,.45,1.13),
        ])]
        return auto + direct + [ratio("e8", -.45, .68, False, 4.1, -.86, .48),
                               ratio("e9", .58, .54, False, 4.1, -.86, .48),
                               target("e5_off",.51,-.77,-.95,28000,0.,4.),
                               target("b3_off",.92,-.93,-.63,39000,0.,2.65),
                               adaptive("d6_off",.58,.009,2700,0.,0.,.36),
                               adaptive("d0_off",.34,.012,1200,0.,0.,.30)]
    if algo == "ppo":
        # 初期保留较多探索，衰减后由 TD 残差控制探索强度。
        return [adaptive(f"w{i}", *params) for i, params in enumerate([
            (.024,.003,3200,.41,.056,.037,1.25),
            (.03,.005,2150,.55,.033,.036,1.1),
            (.019,.001,3900,.55,.019,.035,.87),
            (.015,.001,2900,.7,.052,.031,1.12),
            (.025,.001,1700,.45,.015,.035,.67),
            (.013,.002,1700,.41,.038,.025,1.27),
        ])] + [onset("w6",.018,.004,1800,.73,.82),
               onset("w7",.011,.003,3300,.46,.74),
               onset("w8",.026,.006,2150,.43,.85),
               plateau("w9",.023,.004,3700,.51,.026,.034,1.85),
               adaptive("pa4_off",.026,.006,3800,0.,0.,.032)] + [
            plateau(f"cool{i}", *p) for i,p in enumerate([
                (.034,.004,2600,.42,.014,.06,1.5),
                (.049,.002,3900,.36,.021,.065,2.),
                (.021,.002,4100,.64,.016,.049,1.2),
                (.027,.006,5700,.29,.018,.043,2.2),
                (.037,.001,1700,.33,.007,.053,1.65),
                (.072,.004,3050,.53,.008,.09,1.5),
                (.018,.002,1800,.43,.018,.035,2.2),
                (.056,.007,2100,.37,.012,.07,1.27),
                (.024,.001,5300,.54,.006,.034,1.78)
            ])]
    if algo == "meow":
        return [adaptive(f"z{i}", *params) for i, params in enumerate([
            (.52,.04,4000,.25,.075,.93),
            (.65,.075,2900,.28,.11,1.05),
            (.86,.085,1950,.34,.145,1.12),
            (.45,.022,3600,.34,.054,.72)
        ])]
    return []


class Normalize:
    def __init__(self, rows, cfg, space, rng):
        super().__init__(rows, cfg, space, rng)
        if cfg.obs_scale != 1.:
            raise ValueError(cfg.obs_scale)
        dims = (len(rows), 1, space.obs)
        self.register_buffer("mean_x", torch.zeros(dims, device=rng.device))
        self.register_buffer("var_x", torch.ones(dims, device=rng.device))
        self.register_buffer("inv_std", torch.ones(dims, device=rng.device))

    @torch.no_grad()
    def normalize(self, x):
        return ((x - self.mean_x)*self.inv_std).clamp(-7., 7.)

    @torch.no_grad()
    def act(self, obs, deterministic):
        return super().act(self.normalize(obs), deterministic)

    def update(self, batch):
        # 仅使用当前策略训练时抽取的样本，各策略独立维护归一化统计量。
        x, a, next_x, reward, discount = batch
        with torch.no_grad():
            var, mean = torch.var_mean(x, 1, unbiased=False, keepdim=True)
            rate = (1. / (self.schedule.count + 1.)).clamp_min(.0006)
            delta = mean - self.mean_x
            self.var_x.lerp_(var, rate).add_(rate * (1.-rate) * delta.square())
            self.mean_x.lerp_(mean, rate)
            self.inv_std.copy_(torch.rsqrt(self.var_x.clamp_min(.01)))
        return super().update((self.normalize(x), a, self.normalize(next_x), reward, discount))


class StandardSAC(Normalize, SAC):
    pass


class StandardSQL(Normalize, FeedbackSQL):
    pass


class StandardMEow(Normalize, FeedbackMEow):
    pass


STANDARD = {"sac": StandardSAC, "sql": StandardSQL, "meow": StandardMEow}
