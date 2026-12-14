"""A small history GRU with a permutation-invariant observation update."""
import torch
from torch import nn
from torch.nn import functional as F


class World(nn.Module):
    def __init__(self, probes, width=32):
        super().__init__()
        self.prior = nn.GRU(1, width, batch_first=True)
        # Probe identity encodes both site and component on this fixed sensor grid.
        self.identity = nn.Embedding(probes, 12)
        self.phi = nn.Sequential(nn.Linear(24, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.GRUCell(width + 1, width)
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, probes + 1))

    def forward(self, history, values, seen):
        # history[B,H], values[B,M], seen[B,M]. No imputed value is a measurement.
        _, h = self.prior(history[..., None])
        ids = self.identity.weight[None].expand(len(history), -1, -1)
        safe = torch.where(seen, values, 0.)
        tokens = self.phi(torch.cat([ids, ids * safe[..., None]], -1))
        n = seen.sum(1, keepdim=True).float()
        pooled = (tokens * seen[..., None]).sum(1) / n.clamp_min(1).sqrt()
        state = self.update(torch.cat([pooled, n.log1p()], 1), h[0])
        out = self.head(state)
        return out[:, 0], out[:, 1:]  # forecast[B], predicted current probes[B,M]


class HistoryGRU(nn.Module):
    """Unupdated recurrent baseline using only the fixed history."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        return self.out(self.gru(x[..., None])[1][0]).squeeze(-1)


def fit(train, budget, members, steps, seed, device, noise):
    """Fixed training schedule. Reserve the entire validation block for policy choice."""
    h, x, y = [torch.as_tensor(v, device=device) for v in
               (train.history, train.probes, train.target)]
    models, logs = [], []
    for i in range(members + 1):
        torch.manual_seed(seed + i)
        model = (World(x.shape[1]) if i < members else HistoryGRU()).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(steps):
            b = torch.randint(len(h), (64,), device=device)
            past = h[b] + noise * torch.randn_like(h[b])
            if i == members:
                loss = F.mse_loss(model(past), y[b])
            else:
                # Uniform over budgets, then uniform subset without replacement.
                count = torch.randint(budget + 1, (len(b), 1), device=device)
                rank = torch.rand_like(x[b]).argsort(1).argsort(1)
                seen = rank < count
                measured = x[b] + noise * torch.randn_like(x[b])
                pred, decoded = model(past, measured, seen)
                hidden = ~seen
                aux = ((decoded - x[b]).square() * hidden).sum() / hidden.sum().clamp_min(1)
                loss = F.mse_loss(pred, y[b]) + 0.3 * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step in (0, steps//2, steps-1):
                logs.append(dict(model=i, step=step+1, loss=loss.item()))
        models.append(model.cpu().eval())
    return models[:-1], models[-1], logs
