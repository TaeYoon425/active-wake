"""One independent fit and replay. Keep model decisions separate from scoring."""
from time import perf_counter
import numpy as np
import torch

from .baselines import fit_fixed, predict_fixed
from .data import prepare
from .model import fit
from .policy import POLICIES, Reader, choose_threshold, rollout


def predict(models, gru, history, probes, order, weights, cfg, seed, threshold=None):
    """No future targets are available here. Each policy gets a fresh reader."""
    paths = {}
    for name in (*POLICIES, "adaptive"):
        if name == "adaptive" and threshold is None:
            continue
        stop = name == "adaptive"
        reader = Reader(probes)
        trace = rollout(models, history, reader, "goal" if stop else name, order,
                        cfg.budget, cfg.noise, seed, threshold if stop else None)
        if not np.array_equal(trace.count, reader.used.sum(1)):
            raise RuntimeError("Measurement accounting failed")
        paths[name] = trace
    ridge = predict_fixed(history, Reader(probes), order, weights)
    with torch.inference_mode():
        past = gru(torch.from_numpy(history)).numpy()
    return paths, ridge, past


def score(split, forecasts, scale, shift, cfg, seed, record):
    """Scores on complete, already frozen decisions. RMSE and MAE use source units."""
    paths, ridge, past = forecasts
    metrics, rows = [], []
    ids = np.arange(len(past))

    def add(method, k, pred, actions, count, spread=None):
        error = np.asarray(pred, float) - split.target
        norm = float(np.sqrt(np.mean(error**2)))
        metrics.append(dict(seed=seed, method=method, budget=k, extra=float(count.mean()),
                            total=float(cfg.history + count.mean()), nrmse=norm,
                            rmse=norm * scale, mae=float(np.abs(error).mean() * scale),
                            meets_epsilon=int(norm <= cfg.epsilon), windows=len(pred)))
        if record:
            for i, frame in enumerate(split.anchor):
                rows.append(dict(seed=seed, method=method, budget=k, frame=int(frame),
                                 target_frame=int(frame + cfg.horizon), extra=int(count[i]),
                                 actual=float(split.target[i]) * scale + shift,
                                 predicted=float(pred[i]) * scale + shift,
                                 spread="" if spread is None else float(spread[i]) * scale,
                                 actions=" ".join(str(a) for a in actions[i, :count[i]])))

    zero = np.zeros(len(ids), dtype=int)
    add("history_gru", 0, past, paths["fixed"].actions, zero)
    for k in range(cfg.budget+1):
        for policy in POLICIES:
            tr = paths[policy]
            add(policy, k, tr.pred[:, k], tr.actions, zero+k, tr.spread[:, k])
        add("ridge", k, ridge[:, k], paths["fixed"].actions, zero+k)
    if "adaptive" in paths:
        tr = paths["adaptive"]
        add("adaptive", "stop", tr.at_stop(), tr.actions, tr.count, tr.spread[ids, tr.count])
    return metrics, rows


def trial(series, cfg, seed, device):
    data, stats = prepare(series, cfg.history, cfg.horizon, cfg.noise, seed)
    train, val, test = (data[s] for s in ("train", "val", "test"))
    start = perf_counter()
    order, weights = fit_fixed(train, cfg.budget, cfg.noise)
    nets, gru, losses = fit(train, cfg.budget, cfg.members, cfg.steps, seed, device, cfg.noise)
    trained = perf_counter()
    scale, shift = stats["std"][-1], stats["mean"][-1]
    vf = predict(nets, gru, val.history, val.probes, order, weights, cfg, seed)
    rule = choose_threshold(vf[0]["goal"], val.target, cfg.epsilon)
    valid, _ = score(val, vf, scale, shift, cfg, seed, False)
    # Pick smallest acceptable fixed budget using validation ONLY, including k=0.
    choices = {}
    for name in (*POLICIES, "ridge"):
        passing = [r["budget"] for r in valid if r["method"] == name and r["meets_epsilon"]]
        choices[name] = min(passing, default=None)

    started_test = perf_counter()
    frozen = predict(nets, gru, test.history, test.probes, order, weights, cfg, seed,
                     threshold=rule["threshold"])
    elapsed = perf_counter() - started_test
    metrics, rows = score(test, frozen, scale, shift, cfg, seed, True)
    for entry in metrics:
        entry["chosen_on_val"] = int(entry["method"] == "adaptive" or
                                     choices.get(entry["method"]) == entry["budget"])
    meta = dict(seed=seed, stats=stats, order=order, stopping=rule, selected_k=choices,
                train_s=trained-start, test_replay_s=elapsed,
                parameters_per_world=sum(p.numel() for p in nets[0].parameters()),
                windows={s: len(block.target) for s, block in data.items()})
    # Store only tensors / primitives, including preprocessing and decision rule.
    if not cfg.no_checkpoints:
        torch.save(dict(worlds=[m.state_dict() for m in nets], gru=gru.state_dict(),
                        ridge=[torch.from_numpy(w) for w in weights], meta=meta,
                        layout=torch.tensor(series.layout), history=cfg.history,
                        horizon=cfg.horizon, noise=cfg.noise, budget=cfg.budget),
                   cfg.out / f"model-{seed}.pt")
    return metrics, valid, rows, meta, [dict(seed=seed, **row) for row in losses]
