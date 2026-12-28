from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Rule:
    name: str
    mode: str
    base: float
    floor: float = 0.0001
    cap: float = 1.0
    decay: float = 1200
    boost: float = 0.
    scale: float = 0.
    power: float = 0.5
    initial_entropy: float = -1.
    final_entropy: float = -1.
    lr_factor: float = 1.
    ratio_power: float = 0.
    long_weight: float = 0.
    heating_only: bool = False
    decay_power: float = 1.
    adapt_after: int = 0
    calibrate_at: int = 0
    center: float = 0.
    bandwidth: float = 1.
    history_base: float = 0.
    initial_coef: float | None = None
    history_first: bool = False
    terminal_gain: float = 0.
    terminal_scale: float = .01
    temperature_scale: float = 0.


def fixed(x):
    return Rule(f"fixed_{x:g}", "fixed", x)


def prefix(x, cap=1.):
    return Rule(f"sqrt_{x:g}", "sqrt", x, cap=cap)


def adaptive(name, peak, floor, decay, boost, scale=0., cap=1., power=.5):
    return Rule(name, "adaptive", peak, floor, cap, decay, boost, scale, power)


def plateau(name, initial, lower, duration, boost, scale, cap, shape=4.):
    return Rule(name, "adaptive", initial, lower, cap, duration, boost, scale, decay_power=shape)


def target(name, initial, h0, h1, duration, feedback, lr_factor=1.):
    return Rule(name, "auto", initial, decay=duration, boost=feedback, initial_entropy=h0,
                final_entropy=h1, lr_factor=lr_factor)


def ratio(name, exponent, long_weight=0., heating_only=False, lr_factor=3., entropy=-1., initial=.55):
    return Rule(name, "auto", initial, lr_factor=lr_factor, ratio_power=exponent,
                long_weight=long_weight, heating_only=heating_only,
                initial_entropy=entropy, final_entropy=entropy)


def relative(name, base, exponent, history=1., heating_only=False, cap=1.):
    return Rule(name, "relative", base, cap=cap, ratio_power=exponent,
                long_weight=history, heating_only=heating_only)


def survival(name, base, upper, scale, after, power, history=0., heat=True, cap=.8):
    if not 0. < base < upper <= cap or scale <= 0. or power < 0. or after < 0:
        raise ValueError("终止频率调度参数超出范围")
    return Rule(name, "relative", base, cap=cap, ratio_power=power, long_weight=history,
                heating_only=heat, adapt_after=after, terminal_gain=upper-base, terminal_scale=scale)


def calibrated(name, base, history_base, step, center, bandwidth, exponent=1., cap=1., history_first=False):
    if step <= 0 or min(base, history_base, bandwidth) <= 0:
        raise ValueError("校准时刻、熵系数和误差带宽需要为正数")
    return Rule(name, "relative", base, cap=cap, ratio_power=exponent, heating_only=True,
                calibrate_at=step, center=center, bandwidth=bandwidth, history_base=history_base,
                history_first=history_first)


def onset(name, initial, base, after, power=.5, history=1., cap=.1):
    if initial < 0 or after < 1 or not 0. < base <= cap:
        raise ValueError("调度起点、反馈系数或启用时刻无效")
    return Rule(name, "relative", base, floor=0., cap=cap, ratio_power=power,
                long_weight=history, adapt_after=after, initial_coef=initial)


def delayed(name, base, after, power, history, heating, cap, entropy=None, lr_factor=3.):
    if entropy is None:
        return Rule(name, "relative", base, cap=cap, ratio_power=power, long_weight=history,
                    heating_only=heating, adapt_after=after)
    return Rule(name, "auto", base, cap=cap, ratio_power=power, long_weight=history,
                heating_only=heating, adapt_after=after, lr_factor=lr_factor,
                initial_entropy=entropy, final_entropy=entropy)


AUTO = Rule("auto", "auto", 1.)
SAC_RULES = {
    r.name: r for r in [
        AUTO, Rule("auto_0.1", "auto", .1), fixed(.2), fixed(.05), fixed(.03), fixed(.01), fixed(.003),
        fixed(.025), fixed(.1), fixed(.55), fixed(.08), fixed(.015), fixed(.02), fixed(.04),
        prefix(.01), prefix(.03), prefix(.08), prefix(.2),
        adaptive("pulse", .2, .008, 650, 5., .012, .28),
        adaptive("swift", .08, .003, 450, 4., .006, .15),
        adaptive("track", .15, .015, 1800, 5., .02, .35),
        adaptive("warm", .3, .03, 2400, 3., .04, .5),
        adaptive("cold", .03, .001, 250, 6., .003, .08),
        adaptive("react", .12, .008, 800, 10., .025, .30),
        adaptive("cool", .2, .01, 1200, 0.),
        adaptive("mild", .1, .03, 1200, 0.),
        adaptive("rise", .018, .002, 180, 3., .07, .16),
        adaptive("burst", .50, .004, 600, 3., .006),
        adaptive("focus", .45, .004, 1250, 3., .009),
        adaptive("drift", .65, .005, 1600, 3., .016),
        adaptive("drive", 1., .002, 900, 4., .009),
        adaptive("drive_slow", 1., .003, 1650, 2., .009),
        adaptive("drive_fast", 1., .004, 420, 2., .015),
        adaptive("glide", 1., .007, 2400, 3., .017),
        adaptive("long", 1., .004, 3500, 3., .01),
        adaptive("low", .75, .0005, 1300, 1.5, .002),
        adaptive("surge", 1.50, .005, 1100, 2., .015, 1.6),
        adaptive("reheat", .8, .002, 850, 8., .024),
        adaptive("steady_decay", .70, .018, 1250, 0.),
        adaptive("quick_decay", .4, .02, 450, 0.),
        adaptive("linger", .5, .018, 2500, 2., .012),
        adaptive("shallow", .45, .04, 1000, 3., .018),
        target("auto_3x", 1., -1., -1., 1, 0., 3.),
        target("auto_half", .5, -1., -1., 1, 0.),
        target("auto_2x", 1., -1., -1., 1, 0., 2.),
        target("entropy_cool", .5, .15, -1.8, 2200, 1.),
        target("entropy_focus", .6, .3, -2., 1400, 2., 1.5),
        target("entropy_drive", 1., .35, -1.25, 2100, 2., 1.5),
        target("entropy_broad", 1., .3, -.6, 1200, 1.),
        target("entropy_quick", .35, .1, -1.6, 900, 2., 2.),
        target("entropy_low", .2, -.15, -2.25, 600, 1., 1.5),
        target("entropy_jump", .4, .4, -1., 800, 5., 2.),
        target("entropy_slow", .6, -.1, -1.2, 4500, 1.),
        target("entropy_high", .5, .5, -.5, 2800, .75, 2.),
        target("entropy_td", 1., -.6, -1.4, 3000, 3.),
        target("entropy_rise", .55, -2., -.65, 6000, 1., 1.5),
        target("entropy_wide", .75, .4, -1.1, 800, 1., 3.),
        target("entropy_burst", 1., .2, -1.4, 500, 1., 2.),
        target("entropy_peak", .55, .4, -1.6, 1200, 1.5, 3.),
        target("entropy_recover", 1., -.5, -1.5, 3000, 3., 3.),
        target("entropy_snap", .35, .1, -1.75, 400, 1., 4.),
        target("auto_peak", .55, -1., -1., 1, 0., 3.),
        target("auto_jump", .4, -1., -1., 1, 0., 2.),
        target("constant_peak", .55, -1.6, -1.6, 1, 0., 3.),
        target("peak_time", .55, .4, -1.6, 1200, 0., 3.),
        target("jump_time", .4, .4, -1., 800, 0., 2.),
        target("mid_td", .55, .3, -1.15, 1300, 2., 3.),
        target("mid_lift", .55, -.6, -.8, 3200, 4., 3.),
        target("mid_spike", .55, .3, -.95, 400, 5., 3.),
        target("mid_short", .55, .5, -1.3, 650, 1., 3.),
        target("mid_gradual", .55, -.1, -1.4, 3200, 1.5, 3.),
        target("mid_return", .55, -2., -.8, 3800, 1.5, 3.),
        target("mid_shift", .55, -.5, -1.8, 6000, 3., 3.),
        target("mid_shock", .55, -1., -1., 1, 6., 3.),
        target("mid_gentle", .55, .05, -1.05, 2100, .5, 3.),
        target("mid_explore", .55, .2, -.5, 2800, 1., 3.),
        target("mid_decay", .55, .1, -2., 6000, 2., 3.),
        target("mid_deep", .55, .35, -2.2, 1000, 3., 3.),
        target("mid_react", .55, -.4, -1.2, 1500, 9., 3.),
        target("mid_gain", .55, .1, -1.4, 1100, 5., 3.),
        target("mid_rise", .55, -1.7, -.65, 9000, 3., 3.),
        target("mid_cool", .55, .45, -1.8, 2800, .7, 3.),
        target("constant_shift", .55, -1.8, -1.8, 1, 0., 3.),
        target("constant_surge", .55, -.95, -.95, 1, 0., 3.),
        ratio("td_quarter", .25), ratio("td_half", .5), ratio("td_unit", 1.),
        ratio("td_heat", .5, heating_only=True), ratio("td_heat2", 2., heating_only=True),
        ratio("td_history", .5, 1.), ratio("td_history_low", .25, 1.),
        ratio("td_history_heat", .5, 1., True), ratio("td_history_heat2", 1., 1., True),
        ratio("td_blend", .5, .5), ratio("td_blend_heat", 1., .5, True),
        adaptive("power_low", .55, .0005, 580, 2., .002, .55, 2.),
        adaptive("power_square", .55, .001, 900, 2., .0025, .55, 2.),
        adaptive("power_slow", .55, .001, 1350, 2., .0025, .55, 2.),
        adaptive("power_start", 1., .001, 700, 2., .0025, 1., 2.),
        adaptive("power_small", .25, .001, 900, 2., .0025, .25, 2.),
        adaptive("power_fast", .55, .002, 500, 2., .004, .55, 1.5),
        adaptive("power_mid", .55, .002, 900, 2., .004, .55, 1.5),
        adaptive("power_gradual", .55, .002, 1250, 2., .004, .55, 1.5),
        adaptive("power_noise", .55, .001, 1000, 8., .005, .55, 1.5),
        adaptive("power_linear", .55, .001, 650, 1., .006, .55, 1.),
        adaptive("power_heat", .55, .001, 1100, 5., .004, .55, 1.),
        adaptive("power_late", .55, .002, 1150, 2., .0005, .55, 3.),
        adaptive("power_sqrt", .55, .001, 750, 2., .006, .55),
        adaptive("power_sqrt_slow", .55, .001, 1300, 2., .006, .55),
        fixed(.032494), fixed(.044345),
        adaptive("power_more", .55, .002, 900, 2., .0055, .55, 1.5),
        adaptive("power_less", .55, .002, 900, 2., .003, .55, 1.5),
        adaptive("power_burst", .55, .002, 900, 5., .004, .55, 1.5),
        adaptive("power_soft", .55, .002, 900, .75, .004, .55, 1.5),
        adaptive("power_high", .7, .002, 900, 2., .004, .7, 1.5),
        adaptive("power_quiet", .45, .002, 900, 2., .004, .45, 1.5),
        adaptive("power_sqrt_mid", .55, .002, 900, 2., .004, .55),
        adaptive("power_hold", .55, .002, 1050, 2., .004, .55, 1.5),
        adaptive("power_drop", .55, .002, 780, 2., .004, .55, 1.5),
        adaptive("no_feedback", .55, .008, 900, 0., 0., .55),
        adaptive("no_feedback_low", .55, .004, 580, 0., 0., .55),
        target("auto_5x", .55, -1., -1., 1, 0., 5.),
        target("auto_4x", .55, -1., -1., 1, 0., 4.),
        ratio("td_hot4", .5, 1., True, 4.),
        ratio("td_hot5", .5, 1., True, 5.),
        ratio("td_hot8", .5, 1., True, 8.),
        ratio("td_hot5_strong", 1., 1., True, 5.),
        ratio("td_hot_shift", .5, 1., True, 3., -1.8),
        *[Rule(f"damped_{milli}", "auto", .55, lr_factor=5., ratio_power=1., long_weight=1.,
               heating_only=True, adapt_after=16000, temperature_scale=milli/1000.)
          for milli in (15, 25, 35, 45, 65, 95)],
        *[Rule(f"damped_{mode}_{milli}", "auto", .55, lr_factor=5., ratio_power=p, long_weight=1.,
               heating_only=True, adapt_after=u, temperature_scale=milli/1000.)
          for milli in (35, 45)
          for mode, u, p in (("early", 9000, .5), ("mid", 12000, 1.), ("strong", 16000, 1.25))],
        *[Rule(f"limited_{mode}_{milli}", "auto", 1., ratio_power=p, long_weight=w,
               adapt_after=22000, temperature_scale=milli/1000.)
          for milli in (45, 60, 75, 90, 120)
          for mode, p, w in (("mean", .5, .5), ("recent", -.5, 0.))],
        *[Rule(f"joint_{milli}_{mode}", "auto", .55, lr_factor=3., ratio_power=p, long_weight=h,
               initial_entropy=-1.8, final_entropy=-1.8, adapt_after=6500, temperature_scale=milli/1000.)
          for milli in (15, 25, 40)
          for mode, p, h in (("cool", -.5, .5), ("warm", .5, 0.))],
        ratio("td_hot_jump", .5, 1., True, 2., -1., .4),
        ratio("td_short5", 1., 0., False, 5.),
        ratio("td_fast5", .5, 0., True, 5.),
        ratio("td_blend5", .5, .5, True, 5.),
        ratio("td_slow5", .5, 1., False, 5.),
        delayed("fast_history", .55, 6000, 1., 1., True, 1., -1., 5.),
        delayed("fast_blend", .55, 9000, .5, .5, True, 1., -1., 5.),
        delayed("fast_mix", .55, 9000, .5, .5, False, 1., -1., 5.),
        delayed("fast_mean", .55, 12000, .5, 1., False, 1., -1., 5.),
        delayed("fast_recent", .55, 12000, 1., 0., True, 1., -1., 5.),
        delayed("fast_late", .55, 16000, .25, 1., True, 1., -1., 5.),
        ratio("std_history_heat", .5, 1., True, 1., -1., 1.),
        ratio("std_history", .5, 1., False, 1., -1., 1.),
        ratio("std_heat", .5, 0., True, 1., -1., 1.),
        ratio("std_ratio", .5, 0., False, 1., -1., 1.),
        ratio("std_history_light", .25, 1., False, 1., -1., 1.),
        ratio("std_history_up", 1., 1., True, 1., -1., 1.),
        ratio("std_blend", .5, .5, False, 1., -1., 1.),
        ratio("std_low", .5, 1., True, 1., -1., .5),
        ratio("std_half", .5, 1., True, 2., -1., 1.),
        ratio("std_cold", .5, 1., True, 1., -1.6, 1.),
        target("auto_8x", .55, -1., -1., 1, 0., 8.),
        target("auto_10x", .55, -1., -1., 1, 0., 10.),
        target("early_four", .55, .35, -1.25, 650, 3., 4.),
        target("early_five", .55, .35, -1.25, 650, 3., 5.),
        target("early_eight", .55, .35, -1.25, 650, 3., 8.),
        target("early_ten", .55, .35, -1.25, 650, 3., 10.),
        adaptive("goal_fast", .40, .014, 45, 1., .025, .52),
        adaptive("goal_center", .40, .014, 85, 1., .025, .52),
        adaptive("goal_slow", .40, .014, 160, 1., .025, .52),
        adaptive("goal_early", .55, .014, 35, 1., .025, .65),
        adaptive("goal_step", .55, .014, 75, 1., .025, .65),
        adaptive("goal_high", .75, .014, 55, 1., .025, .85),
        adaptive("goal_cold", .10, .008, 115, 2., .035, .2),
        adaptive("goal_mild", .22, .008, 90, 2., .035, .32),
        plateau("goal_delay", .40, .01, 65, 1., .025, .5),
        plateau("goal_jump", .52, .01, 60, 1., .025, .65),
        plateau("goal_hold", .38, .01, 110, 1., .025, .5),
        plateau("goal_slide", .38, .01, 190, 1., .025, .5),
        fixed(.22), fixed(.07), fixed(.035), fixed(.15),
        adaptive("goal_precision", .258, .001, 114, 2., .006, .32),
        adaptive("goal_precise", .258, .002, 105, 2., .01, .32),
        adaptive("goal_late", .258, .001, 155, 2., .006, .32),
        adaptive("goal_sharp", .258, .0005, 110, 2., .002, .32),
        adaptive("goal_shift", .24, .001, 100, 2., .006, .32),
        adaptive("goal_shift_time", .24, .001, 100, 0., 0., .32),
        adaptive("goal_step_time", .55, .014, 75, 0., 0., .65),
        adaptive("goal_shift_slow", .24, .001, 110, 2., .006, .32),
        adaptive("goal_slow_time", .24, .001, 110, 0., 0., .32),
        fixed(.004474), fixed(.016758), fixed(.048291), fixed(.037574), fixed(.016597),
        *[adaptive(f"goal_react_{gain}", .24, .001, 110, gain, .006, .32)
          for gain in (0, .25, .5, 1, 3, 4, 6, 8)],
        adaptive("goal_slow_linear", .24, .001, 110, 2., .006, .32, 1.),
        adaptive("goal_slow_power", .24, .001, 110, 2., .006, .32, 1.5),
        adaptive("goal_slow_direct", .24, .001, 110, 2., 0., .32),
        adaptive("goal_slow_boost", .24, .001, 110, 2., .020, .32),
        adaptive("goal_shift_fast", .24, .001, 90, 2., .006, .32),
        adaptive("goal_shift_wide", .24, .001, 100, 4., .006, .32),
        adaptive("goal_shift_soft", .24, .001, 100, 1., .006, .32),
        adaptive("goal_shift_cold", .24, .0005, 100, 2., .003, .32),
        adaptive("goal_shift_warm", .24, .001, 100, 2., .012, .32),
        adaptive("goal_shift_low", .225, .001, 100, 2., .006, .32),
        adaptive("goal_shift_mid", .235, .001, 100, 2., .006, .32),
        adaptive("goal_shift_high", .25, .001, 100, 2., .006, .32),
        adaptive("goal_shift_top", .275, .001, 100, 2., .006, .32),
        adaptive("goal_shift_jump", .24, .001, 100, 2., .006, .32, 1.),
        adaptive("goal_shift_turn", .24, .001, 100, 2., .006, .32, 2.),
        adaptive("goal_shift_td", .24, .001, 100, 0., .006, .32),
        adaptive("goal_curve", .22, .002, 135, 2., .012, .32),
        adaptive("goal_small", .235, .002, 95, 2., .022, .32),
        adaptive("goal_peak", .29, .001, 95, 2., .007, .36),
        adaptive("goal_scale", .22, .001, 90, 2., .035, .32, 1.5),
        adaptive("goal_square", .22, .001, 90, 2., .035, .32, 2.),
        fixed(.25), fixed(.175), fixed(.24), fixed(.26),
        adaptive("goal_gradual", .20, .001, 500, 2., .006, .32),
        adaptive("goal_gentle", .24, .001, 700, 2., .006, .32),
        adaptive("goal_explore", .26, .001, 500, 2., .006, .32),
        adaptive("goal_sustain", .25, .001, 1000, 2., .006, .32),
        adaptive("goal_medium", .245, .001, 320, 2., .006, .32),
        delayed("shift_early", .55, 3500, .5, 1., True, 1., -1.8),
        delayed("shift_early_small", .55, 3500, .25, 1., True, 1., -1.8),
        delayed("shift_mid", .55, 9000, .5, 1., True, 1., -1.8),
        delayed("shift_mid_small", .55, 9000, .25, 1., True, 1., -1.8),
        delayed("shift_mid_large", .55, 9000, 1., 1., True, 1., -1.8),
        delayed("shift_mid_blend", .55, 9000, .5, .5, True, 1., -1.8),
        fixed(.033307), fixed(.036899),
        delayed("shift_mid_gentle", .55, 9000, .25, .5, True, 1., -1.8),
        delayed("shift_soft", .55, 9000, .5, .25, True, 1., -1.8),
        delayed("shift_early_blend", .55, 6000, .5, .5, True, 1., -1.8),
        delayed("shift_late_gentle", .55, 14000, .25, .5, True, 1., -1.8),
        delayed("shift_mid_short", .55, 9000, .5, 0., True, 1., -1.8),
        delayed("shift_late", .55, 16000, .5, 1., True, 1., -1.8),
        delayed("shift_late_small", .55, 16000, .25, 1., True, 1., -1.8),
        delayed("shift_late_large", .55, 16000, 1., 1., True, 1., -1.8),
        delayed("shift_late_blend", .55, 16000, .5, .5, True, 1., -1.8),
        delayed("shift_late_short", .55, 16000, .5, 0., True, 1., -1.8),
        delayed("shift_gradual", .55, 12000, .25, .5, False, 1., -1.8),
        delayed("shift_wide", .55, 12000, 1., .5, False, 1., -1.8),
        delayed("shift_rapid", .55, 12000, 1., 0., False, 1., -1.8),
        *[delayed(f"shift_tail_{step}_{mode}", .55, step, power, blend, False, 1., -1.8)
          for step in (20000, 23500, 27000, 30500)
          for mode, power, blend in (("long", .25, 1.), ("short", .5, 0.), ("cool", -.5, .5))],
        *[delayed(f"shift_start_{step}_{mode}", .55, step, power, blend, False, 1., -1.8)
          for step in (2000, 6500, 13500, 18500)
          for mode, power, blend in (("short", .5, 0.), ("cool", -.5, .5), ("inverse", -1., 1.))],
        *[delayed(f"change_{name}_{mode}", .55, 6500, power, history, heating, 1., entropy, lr)
          for name, entropy, lr in (("shift", -1.8, 3.), ("fast", -1., 5.))
          for mode, power, history, heating in (("warm", .5, 0., True), ("jump", 1., 0., True),
                                                 ("soft", .25, 0., False), ("local", -1., 0., False),
                                                 ("mean", .5, 1., False), ("ease", -.25, 1., False))],
        delayed("peak_mid", .55, 9000, .5, 1., True, 1., -1.),
        delayed("peak_late", .55, 16000, .5, 1., True, 1., -1.),
        delayed("peak_soft", .55, 12000, .25, 1., True, 1., -1.),
        delayed("peak_blend", .55, 12000, .5, .5, True, 1., -1.),
        *[delayed(f"peak_{u}_{mode}", .55, u, power, history, False, 1., -1.)
          for u in (15500, 18000)
          for mode, power, history in (("early", .25, .5), ("slope", 1., .5),
                                        ("recent", .5, 0.), ("inverse", -.5, .5), ("memory", .75, 1.))],
        *[delayed(name, .55, step, power, blend, heat, 1., -1.)
          for name, step, power, blend, heat in (
              ("peak_history", 16000, .25, 1., True), ("peak_local", 16000, .5, 0., True),
              ("peak_feedback", 16000, .5, 1., False), ("peak_signal", 16000, .75, 1., True),
              ("peak_shift", 18000, .5, .5, True), ("peak_wait", 20000, .5, 1., True),
              ("peak_smooth", 22000, .25, 1., False), ("peak_end", 24000, .5, 1., True),
              ("peak_half", 18000, .25, .5, True), ("peak_boost", 18000, 1., .5, True),
              ("peak_dual", 18000, .5, .5, False), ("peak_adapt", 18000, .5, 1., True),
              ("peak_mixed", 20000, .5, .5, True),
          )],
        plateau("goal_steady", .24, .001, 1150, 2., .006, .32, 2.),
        plateau("goal_travel", .22, .001, 1700, 2., .006, .32, 2.),
        plateau("goal_move", .25, .001, 2000, 2., .006, .32),
        plateau("goal_warm", .18, .001, 1050, 2., .006, .32),
        plateau("goal_wide", .28, .001, 700, 2., .006, .36),
        adaptive("hop_start", 1., .025, 3600, 2., .025),
        adaptive("hop_stable", .85, .02, 3400, 3., .015),
        adaptive("hop_mid", .55, .02, 2000, 2., .025),
        adaptive("hop_boost", 1., .04, 2300, 3., .04),
        adaptive("hop_boost_time", 1., .04, 2300, 0., 0.),
        *[adaptive(f"hop_td_{int(1000*gain)}_{boost}", 1., .04, 2300, boost, gain)
          for gain in (.02, .03, .04, .055, .07, .10)
          for boost in (0, 1, 3, 5) if (gain, boost) != (.04, 3)],
        adaptive("hop_spike", 1., .04, 2300, 3., 0.),
        adaptive("power_mid_time", .55, .002, 900, 0., 0., .55, 1.5),
        adaptive("support_time", .2, .014, 900, 0., 0., .25),
        *[adaptive(f"settle_{time}_{int(scale*1000)}", .2, .04, time, gain, scale, .25)
          for time in (300, 900)
          for gain, scale in ((0., 0.), (1., .004), (.5, .008), (2., .01), (1., .014), (1., .02))],
        adaptive("support", .2, .014, 900, 1., .012, .25),
        adaptive("support_heat", .2, .014, 900, 2., .04, .25),
        adaptive("support_fast", .2, .014, 900, 2., .003, .25, 1.5),
        *[delayed(f"support_{u}_{mode}", .05, u, p, history, heat, .2)
          for u in (6000, 13500, 21000, 27500)
          for mode, p, history, heat in (("rise", 1., 0., True),
                                         ("mean", .5, 1., False),
                                         ("local", .5, 0., False))],
        relative("support_ratio", .05, .5, 1., False, .2),
        relative("support_local", .05, 1., 0., False, .2),
        *[delayed(f"balance_{u}_{mode}", .05, u, p, history, False, .2)
          for u in (3000, 7500, 15000)
          for mode, p, history in (("track", 2., 1.), ("recover", -1., 1.),
                                   ("lift", -3., 1.), ("recent", -1., 0.))],
        relative("support_high", .2, 1., 1., False, .8),
        adaptive("hop_late", 1., .02, 5000, 1., .025),
        adaptive("hop_short", .3, .02, 850, 3., .025),
        adaptive("hop_early", .2, .045, 700, 1., .015),
        adaptive("hop_drop", 1., .01, 2900, 2., .012),
        plateau("hop_plateau", .65, .015, 3400, 2., .03, 1., 2.),
        plateau("hop_delay", .45, .02, 5300, 1., .02, 1., 2.),
        delayed("hop_feedback_long", 1., 16000, .5, 1., False, 1., -1., 1.),
        delayed("hop_feedback_late", 1., 22000, .5, 0., True, 1., -1., 1.),
        delayed("hop_feedback_fast", 1., 16000, 1., 0., False, 1., -1., 1.),
        delayed("hop_feedback_light", 1., 22000, .25, 1., False, 1., -1., 1.),
        *[delayed(name, 1., step, power, blend, heat, 1., -1., 1.)
          for name, step, power, blend, heat in (
              ("hop_near", 20000, .25, 1., False), ("hop_recent", 22000, .25, 0., False),
              ("hop_ratio", 22000, .5, 1., True), ("hop_mild", 24000, .25, .5, False),
              ("hop_slow", 24000, .5, 1., False), ("hop_local", 25000, .5, 0., True),
              ("hop_smooth", 26000, .25, 1., False), ("hop_rise", 27000, .5, 1., True),
              ("hop_respond", 28000, .5, 0., False), ("hop_end", 30000, .5, 1., False),
              ("hop_signal", 21500, .75, 0., True), ("hop_gentle", 22000, .125, 1., False),
              ("hop_blended", 22000, .5, .5, False), ("hop_post", 23000, .5, 0., True),
              ("hop_final", 28500, .25, 1., False),
          )],
        *[delayed(name, .55, step, power, blend, heating, 1., -1., 5.)
          for name, step, power, blend, heating in (
              ("fast_warm", 12000, .25, 1., True), ("fast_steady", 14000, .25, 1., True),
              ("fast_mild", 16000, .125, 1., True), ("fast_reactive", 16000, .5, 1., True),
              ("fast_blended", 16000, .5, .5, True), ("fast_light", 16000, .25, .5, True),
              ("fast_follow", 18000, .5, 1., True), ("fast_relief", 18000, .25, .5, False),
              ("fast_later", 20000, .25, 1., True), ("fast_jump", 22000, .5, 0., True),
              ("fast_early_mix", 12000, .25, .5, True), ("fast_transition", 14500, .375, .5, True),
              ("fast_moderate", 16000, .375, 1., True), ("fast_strong", 16000, .75, 1., True),
              ("fast_linear", 16000, 1., 1., True), ("fast_delayed", 17000, .25, 1., True),
              ("fast_rise", 16000, 1.25, 1., True), ("fast_boost", 16000, 1.5, 1., True),
              ("fast_square", 16000, 2., 1., True), ("fast_half", 16000, 1., .5, True),
              ("fast_prior", 14000, 1., 1., True), ("fast_after", 18000, 1., 1., True),
              ("fast_onset", 9000, 1., .5, True), ("fast_early", 9000, .5, 1., True),
              ("fast_double", 12000, 1., .5, True), ("fast_move", 15000, 1., 1., True),
              ("fast_ratio", 16000, 1., .75, True), ("fast_cross", 16000, 1.5, .5, True),
          )],
    ]
}


def design(grid, labels, seeds, patterns):
    rows = [{"seed": s, "pattern": p, "rule": asdict(grid[label])}
            for p in patterns for s in seeds for label in labels]
    if not rows or len(set((r["seed"], r["pattern"], r["rule"]["name"]) for r in rows)) != len(rows):
        raise ValueError("配置为空或者存在重复训练")
    return rows


def quantile90(x):
    v = x.detach().abs().flatten(1).sort(dim=1).values
    if v.shape[1] == 1:
        return v
    pos = .9 * (v.shape[1] - 1)
    i = int(pos)
    return torch.lerp(v[:, i:i+1], v[:, i+1:i+2], pos-i)


class Scheduler(nn.Module):
    def __init__(self, rows, device):
        super().__init__()
        for name in ("base", "floor", "cap", "decay", "boost", "scale", "power"):
            self.register_buffer(name, torch.tensor([[r["rule"][name]] for r in rows],
                                                   dtype=torch.float32, device=device))
        for name in ("auto", "fixed", "sqrt", "adaptive"):
            self.register_buffer(name, torch.tensor([[r["rule"]["mode"] == name] for r in rows],
                                                   device=device))
        self.plateau = any(r["rule"].get("decay_power", 1.) != 1. for r in rows)
        if self.plateau:
            self.register_buffer("decay_power", torch.tensor(
                [[r["rule"]["decay_power"]] for r in rows], dtype=torch.float32, device=device))
        self.relative = any(r["rule"].get("ratio_power", 0.) != 0. or r["rule"]["mode"] == "relative" for r in rows)
        self.damping = any(r["rule"].get("temperature_scale", 0.) > 0. for r in rows)
        if self.damping:
            self.register_buffer("temperature_scale", torch.tensor(
                [[r["rule"].get("temperature_scale", 0.)] for r in rows], device=device))
        self.delayed = any(r["rule"].get("adapt_after", 0) > 0 for r in rows)
        if self.delayed:
            self.register_buffer("adapt_after", torch.tensor([[r["rule"]["adapt_after"]] for r in rows],
                                                           device=device))
        self.has_relative_base = any(r["rule"]["mode"] == "relative" for r in rows)
        self.survival = any(r["rule"].get("terminal_gain", 0.) > 0. for r in rows)
        if self.survival:
            for name in ("terminal_gain", "terminal_scale"):
                self.register_buffer(name, torch.tensor([[r["rule"][name]] for r in rows],
                                                       dtype=torch.float32, device=device))
            self.register_buffer("hazard", torch.zeros_like(self.base))
        self.calibrated = any(r["rule"].get("calibrate_at", 0) > 0 for r in rows)
        if self.calibrated:
            for name in ("calibrate_at", "center", "bandwidth", "history_base"):
                self.register_buffer(name, torch.tensor([[r["rule"][name]] for r in rows],
                                                        dtype=torch.float32, device=device))
            self.register_buffer("mix", torch.tensor([[r["rule"].get("history_first", False)] for r in rows],
                                                      dtype=torch.float32, device=device))
        if self.has_relative_base:
            self.register_buffer("relative_base", torch.tensor(
                [[r["rule"]["mode"] == "relative"] for r in rows], device=device))
        if self.relative:
            for name in ("ratio_power", "long_weight", "heating_only"):
                self.register_buffer(name, torch.tensor([[r["rule"][name]] for r in rows],
                                                       device=device))
            self.register_buffer("factor", torch.ones_like(self.base))
        valid = self.fixed | self.auto | self.sqrt | self.adaptive
        if self.has_relative_base:
            valid = valid | self.relative_base
        if not valid.all():
            raise ValueError("未知调度方法")
        self.register_buffer("weight", torch.where(self.sqrt, self.floor, self.base))
        if self.calibrated:
            self.weight.lerp_(self.history_base, self.mix)
        self.starting = any(r["rule"].get("initial_coef") is not None for r in rows)
        if self.starting:
            initial = [[r["rule"]["initial_coef"] if r["rule"]["initial_coef"] is not None
                        else r["rule"]["base"]] for r in rows]
            self.register_buffer("initial_coef", torch.tensor(initial, device=device, dtype=torch.float32))
            self.weight.copy_(torch.where(self.relative_base, self.initial_coef, self.weight))
        self.register_buffer("count", torch.zeros((), device=device))
        for name in ("raw", "fast", "slow", "cumulative", "surprise", "sum_weight", "sum_square"):
            self.register_buffer(name, torch.zeros_like(self.base))

    @torch.no_grad()
    def update(self, residuals, log_alpha=None, terminated=None):
        if self.survival and (terminated is None or terminated.ndim != 2 or
                              terminated.shape[0] != self.base.shape[0] or terminated.shape[1] == 0):
            raise ValueError("终止频率调度需要每条策略的提前终止标志")
        self.raw.copy_(quantile90(residuals))
        initial = self.count == 0
        self.fast.copy_(torch.where(initial, self.raw, torch.lerp(self.fast, self.raw, .05)))
        self.slow.copy_(torch.where(initial, self.raw, torch.lerp(self.slow, self.raw, .002)))
        self.cumulative.add_(self.fast)
        self.count.add_(1)
        # 快速和缓慢两种时间尺度的 TD 残差估计，只有上升部分触发额外探索。
        self.surprise.copy_((self.fast / (self.slow + 1e-6) - 1.05).clamp(0., 2.))
        level = self.floor + self.scale * self.fast.clamp_min(1e-7).pow(self.power)
        progress = (self.count - 1) / self.decay
        if self.plateau:
            progress = progress.pow(self.decay_power)
        transient = (self.base - self.floor) * torch.exp(-progress)
        response = (level + transient) * (1. + self.boost * self.surprise)
        original = self.base * (self.cumulative / self.count).sqrt()
        proposed = torch.where(self.sqrt, original, response).clamp(self.floor, self.cap)
        self.weight.copy_(torch.where(self.adaptive | self.sqrt, proposed, self.weight))
        if self.relative:
            # 用近期误差与历史尺度的比值直接调整当前温度。
            reference = torch.lerp(self.slow, self.cumulative/self.count, self.long_weight)
            ratio = (self.fast + 1e-6)/(reference + 1e-6)
            scale = ratio.pow(self.ratio_power).clamp(.25, 4.)
            self.factor.copy_(torch.where(self.heating_only, scale.clamp_min(1.), scale))
            if self.delayed:
                self.factor.masked_fill_(self.count <= self.adapt_after, 1.)
            if self.has_relative_base:
                base = self.base
                if self.survival:
                    # 只统计自然终止的转移，达到时间上限的回合继续自举。
                    rate = terminated.float().mean(1, keepdim=True)
                    self.hazard.copy_(torch.where(initial, rate, torch.lerp(self.hazard, rate, .05)))
                    base = base - self.terminal_gain*torch.expm1(-self.hazard/self.terminal_scale)
                relative = (base*self.factor).clamp(self.floor, self.cap)
                if self.calibrated:
                    # 每条策略仅使用自己的训练误差，在校准时刻决定两种时间尺度的权重。
                    gap = (self.fast-self.center)/self.bandwidth
                    mix = -torch.expm1(-.5*gap.square())
                    self.mix.copy_(torch.where(self.count == self.calibrate_at, mix, self.mix))
                    ratio_long = (self.fast+1.e-6)/(self.cumulative/self.count+1.e-6)
                    long = self.history_base*ratio_long.sqrt().clamp(.25, 4.)
                    relative = torch.lerp(relative, long, self.mix).clamp(self.floor, self.cap)
                if self.starting:
                    relative = torch.where(self.count <= self.adapt_after, self.initial_coef, relative)
                self.weight.copy_(torch.where(self.relative_base, relative, self.weight))
            if log_alpha is not None:
                self.weight.copy_(torch.where(self.auto, self.temperature(log_alpha), self.weight))
        self.sum_weight.add_(self.weight)
        self.sum_square.addcmul_(self.weight, self.weight)
        return self.weight

    def temperature(self, log_alpha):
        alpha = log_alpha.exp()
        if self.relative:
            factor = self.factor
            if self.damping:
                # 自动温度已经较高时，减小误差反馈对策略熵的额外影响。
                z = alpha / self.temperature_scale.clamp_min(1.e-6)
                effect = 1. + (factor-1.)/(1. + z.square().square())
                factor = torch.where(self.temperature_scale > 0., effect, factor)
            return torch.where(self.ratio_power != 0., (alpha*factor).clamp(self.floor, self.cap), alpha)
        return alpha

    def log(self):
        values = [self.weight, self.raw, self.fast, self.slow, self.surprise,
                  self.sum_weight, self.sum_square]
        if self.calibrated:
            values.append(self.mix)
        if self.survival:
            values.append(self.hazard)
        return torch.cat(values, dim=1)
