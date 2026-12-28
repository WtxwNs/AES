import math

import torch
from torch import nn
from torch.nn import functional as F


class Streams:
    def __init__(self, rows, device):
        seeds = sorted(set(r["seed"] for r in rows))
        self.indices = torch.tensor([seeds.index(r["seed"]) for r in rows], device=device)
        self.device = device
        self.gens = [torch.Generator(device=device).manual_seed(s + 42_009) for s in seeds]
        self.init = [torch.Generator().manual_seed(s + 71_003) for s in seeds]
        self.cpu_indices = self.indices.cpu()

    def random(self, *shape, normal=False):
        draw = torch.randn if normal else torch.rand
        samples = torch.stack([draw(*shape, generator=g, device=self.device) for g in self.gens])
        return samples.index_select(0, self.indices)

    def parameter(self, inp, out, orthogonal, gain):
        weights, biases = [], []
        for gen in self.init:
            weight = torch.empty(out, inp)
            bias = torch.zeros(1, out)
            if orthogonal:
                nn.init.orthogonal_(weight, gain, generator=gen)
            else:
                span = gain * inp ** -.5
                weight.uniform_(-span, span, generator=gen)
                bias.uniform_(-span, span, generator=gen)
            weights.append(weight.T.contiguous())
            biases.append(bias)
        return [nn.Parameter(torch.stack(p).index_select(0, self.cpu_indices).to(self.device))
                for p in (weights, biases)]


class MLP(nn.Module):
    def __init__(self, stream, inputs, width, outputs, act="relu", final_gain=1., orthogonal=False):
        super().__init__()
        self.layers = nn.ParameterList()
        gain = math.sqrt(2.) if orthogonal else 1.
        for inp, out, scale in [(inputs, width, gain), (width, width, gain),
                                (width, outputs, final_gain)]:
            self.layers.extend(stream.parameter(inp, out, orthogonal, scale))
        self.activation = {"relu": F.relu, "tanh": torch.tanh, "silu": F.silu}[act]

    def forward(self, x, freeze=False):
        p = self.layers
        for k in (0, 2, 4):
            w, b = p[k], p[k+1]
            if freeze:
                w, b = w.detach(), b.detach()
            x = torch.baddbmm(b, x, w)
            if k != 4:
                x = self.activation(x)
        return x


def optimize(optimizer, loss, max_norm=None):
    optimizer.zero_grad(set_to_none=True)
    loss.sum().backward()
    if max_norm is not None:
        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        size = torch.stack([p.grad.flatten(1).square().sum(1) for p in params]).sum(0).sqrt()
        factor = (max_norm / (size + 1e-6)).clamp(max=1.)
        for p in params:
            p.grad.mul_(factor.view(-1, *([1] * (p.ndim - 1))))
    optimizer.step()


@torch.no_grad()
def polyak(model, target, factor):
    torch._foreach_lerp_(list(target.parameters()), list(model.parameters()), factor)


class Graph:
    def __init__(self, fn, gens, capture=True):
        self.fn, self.gens, self.capture = fn, gens, capture
        self.calls = 0
        self.graph = None

    def __call__(self):
        self.calls += 1
        if self.calls <= 5 or not self.capture:
            return self.fn()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            for gen in self.gens:
                self.graph.register_generator_state(gen)
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.fn()
        self.graph.replay()
        return self.output


class Replay:
    def __init__(self, models, cfg, space, rng):
        self.obs = space.obs
        self.act = space.act
        self.rng = rng
        self.cfg = cfg
        self.size = min(cfg.capacity, cfg.steps)
        self.data = torch.empty((models, self.size, 2*space.obs+space.act+2), device=rng.device)
        self.ptr = torch.arange(cfg.copies, device=rng.device)
        self.filled = torch.zeros((), dtype=torch.long, device=rng.device)

    @torch.no_grad()
    def add(self, obs, action, frame):
        block = torch.cat((obs, action, frame[..., :self.obs+2]), dim=-1)
        self.data.index_copy_(1, self.ptr, block)
        self.ptr.add_(self.cfg.copies).remainder_(self.size)
        self.filled.add_(self.cfg.copies).clamp_(max=self.size)

    def sample(self):
        idx = (self.rng.random(self.cfg.batch) * self.filled).long().minimum(self.filled-1)
        b = self.data.gather(1, idx.unsqueeze(2).expand(-1, -1, self.data.shape[2]))
        x, a, xn, r, done = b.split([self.obs, self.act, self.obs, 1, 1], dim=2)
        if self.cfg.obs_scale != 1.:
            x, xn = x*self.cfg.obs_scale, xn*self.cfg.obs_scale
        if self.cfg.reward_scale != 1.:
            r = r*self.cfg.reward_scale
        return x, a, xn, r.squeeze(2), self.cfg.gamma*(1.-done.squeeze(2))
