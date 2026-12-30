from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils import parameters_to_vector

from .config import Entropy


class AESScheduler(nn.Module):
    def __init__(self, config: Entropy, initial: float):
        super().__init__()
        self.config = config
        self.adaptive = config.rule in ("sqrt", "linear")
        start = config.lower if self.adaptive else initial
        self.register_buffer("weight", torch.tensor(start, dtype=torch.float32))
        self.register_buffer("raw", torch.zeros((), dtype=torch.float32))
        self.register_buffer("ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("total", torch.zeros((), dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.register_buffer("previous", None, persistent=False)

    def proxy(self, residuals: Tensor, critic: nn.Module, value_loss: Tensor | None) -> Tensor:
        cfg = self.config
        if cfg.proxy == "critic_drift":
            current = parameters_to_vector(critic.parameters()).detach()
            drift = (self.raw.new_zeros(()) if self.previous is None
                     else torch.linalg.vector_norm(current - self.previous))
            self.previous = current
            return drift
        if cfg.proxy == "value_loss":
            return residuals.square().mean() if value_loss is None else value_loss
        if cfg.proxy == "td_mean":
            return residuals.abs().mean()
        if cfg.proxy == "quantile":
            # 双 Q 网络的残差合并后计算一次分位数，单个 Q 网络沿用同一接口。
            return torch.quantile(residuals.abs().reshape(-1), cfg.quantile)
        raise ValueError(f"未知漂移指标 {cfg.proxy}")

    @torch.no_grad()
    def update(self, residuals: Tensor, critic: nn.Module, value_loss: Tensor | None = None) -> Tensor:
        if not self.adaptive:
            return self.weight
        cfg = self.config
        errors = residuals.detach().float()
        if not errors.numel() or not torch.isfinite(errors).all():
            raise FloatingPointError("AES 需要非空且有限的 TD 残差")
        self.raw.copy_(self.proxy(errors, critic, value_loss))
        if not torch.isfinite(self.raw) or self.raw < 0:
            raise FloatingPointError("漂移指标必须是有限的非负数")

        # 公式 (276) 至 (278) 使用第一次更新的原始指标初始化 EMA。
        smoothed = torch.lerp(self.ema, self.raw, 1.0 - cfg.beta)
        self.ema.copy_(torch.where(self.count == 0, self.raw, smoothed))
        self.count.add_(1)
        self.total.add_(self.ema)
        if cfg.rule == "linear":
            weight = cfg.intercept + cfg.slope * self.raw
        else:
            weight = cfg.kappa * (self.total / self.count).sqrt()
        if cfg.clip:
            weight = weight.clamp(cfg.lower, cfg.upper)
        self.weight.copy_(weight)
        return self.weight

    def learning_rate(self, nominal: float) -> float:
        # 公式 (13) 中取 c = 名义学习率 / 该算法的默认温度上限，可按环境微调。
        if self.config.coupled:
            return nominal * self.weight.item() / self.config.upper
        return nominal
