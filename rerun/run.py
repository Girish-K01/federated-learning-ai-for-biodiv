"""Run one setup with one seed on the leak-free FSC22 split.

  uv run python run.py --setup centralized --seed 0
  uv run python run.py --setup fedavg      --seed 0
  uv run python run.py --setup local       --seed 0
  uv run python run.py --setup centralized --seed 0 --split clip   # leakage comparison

Every setup gets the same compute budget: --rounds passes over the training
data. Centralized trains --rounds epochs on all training clips (9 spectrograms
each). FedAvg runs --rounds rounds where each of 3 clients trains 1 epoch on its
shard. Local-only trains each client alone for --rounds epochs on its shard.

Validation and test are evaluated for logging only. Nothing (no early stopping,
no "best round") is chosen using them; the reported number is the final round.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()
# Ray workers (used by Flower's simulation) need to import common.py too.
os.environ["PYTHONPATH"] = f"{HERE}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def should_eval(r, cfg):
    return r == cfg["rounds"] or r % cfg["eval_every"] == 0


def run_centralized(cfg, images, labels, split, dev):
    model = common.make_model(split["num_classes"], cfg["seed"]).to(dev)
    opt = common.make_optimizer(model, cfg["lr"])
    curve = [{"round": 0, **common.test_metrics(model, images, labels, split, dev)}]
    for r in range(1, cfg["rounds"] + 1):
        loss, n, secs = common.train_epochs(
            model, images, labels, split["train_idx"], epochs=1, batch_size=cfg["batch_size"],
            seed=cfg["seed"] * 10007 + r, dev=dev, opt=opt, max_batches=cfg["max_batches"],
        )
        point = {"round": r, "train_loss": loss, "train_seconds": secs}
        if should_eval(r, cfg):
            point.update(common.test_metrics(model, images, labels, split, dev))
        curve.append(point)
        log(f"centralized r{r}: {point}")
    return {"curve": curve, "final": curve[-1]}


def run_local(cfg, images, labels, split, dev):
    clients = []
    for pid, idx in enumerate(split["client_idx"]):
        model = common.make_model(split["num_classes"], cfg["seed"]).to(dev)
        opt = common.make_optimizer(model, cfg["lr"])
        curve = []
        for r in range(1, cfg["rounds"] + 1):
            loss, n, secs = common.train_epochs(
                model, images, labels, idx, epochs=1, batch_size=cfg["batch_size"],
                seed=cfg["seed"] * 10007 + r * 101 + pid, dev=dev, opt=opt, max_batches=cfg["max_batches"],
            )
            point = {"round": r, "train_loss": loss, "train_seconds": secs}
            if should_eval(r, cfg):
                point.update(common.test_metrics(model, images, labels, split, dev))
            curve.append(point)
            log(f"local client{pid} r{r}: {point}")
        clients.append({"client": pid, "curve": curve, "final": curve[-1]})
    keys = [k for k in clients[0]["final"] if k.startswith(("test_", "val_"))]
    final = {k: float(np.mean([c["final"][k] for c in clients])) for k in keys}
    return {"clients": clients, "final": final}


def run_fedavg(cfg, images, labels, split, dev):
    from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import Grid, ServerApp
    from flwr.serverapp.strategy import FedAvg
    from flwr.simulation import run_simulation

    num_classes, n_clients = split["num_classes"], split["num_clients"]
    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        import common as c  # imported inside the Ray worker

        pid = int(context.node_config["partition-id"])
        conf = msg.content["config"]
        rnd = int(conf["server-round"])
        d = c.device()
        imgs, labs, sp = c.load_images(), c.load_labels(), c.load_split(cfg["split"])
        model = c.make_model(num_classes, cfg["seed"], pretrained=False)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
        model.to(d)
        loss, n, secs = c.train_epochs(
            model, imgs, labs, sp["client_idx"][pid], epochs=cfg["local_epochs"],
            batch_size=cfg["batch_size"], seed=cfg["seed"] * 10007 + rnd * 101 + pid, dev=d,
            opt=c.make_optimizer(model, float(conf["lr"])), max_batches=cfg["max_batches"],
        )
        reply = RecordDict({
            "arrays": ArrayRecord(model.cpu().state_dict()),
            "metrics": MetricRecord({"train_loss": loss, "train_seconds": secs, "num-examples": n}),
        })
        return Message(content=reply, reply_to=msg)

    curve = []
    server_dev = dev

    def central_eval(rnd: int, arrays: ArrayRecord):
        point = {"round": rnd}
        if rnd == 0 or should_eval(rnd, cfg):
            model = common.make_model(num_classes, cfg["seed"], pretrained=False)
            model.load_state_dict(arrays.to_torch_state_dict())
            point.update(common.test_metrics(model, images, labels, split, server_dev))
        point["wall_seconds"] = time.time() - t_start
        curve.append(point)
        log(f"fedavg r{rnd}: {point}")
        return MetricRecord({k: v for k, v in point.items() if k != "round"})

    replies = []  # per round: number of client updates and their mean training loss

    def train_metrics(records, weight_key):
        ms = [next(iter(r.metric_records.values())) for r in records]
        n = sum(m[weight_key] for m in ms)
        loss = sum(m["train_loss"] * m[weight_key] for m in ms) / max(n, 1)
        replies.append({"clients": len(ms), "train_loss": loss, "client_seconds": [m["train_seconds"] for m in ms]})
        return MetricRecord({"train_loss": loss})

    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        strategy = FedAvg(
            fraction_train=1.0, fraction_evaluate=0.0,
            min_train_nodes=n_clients, min_available_nodes=n_clients,
            train_metrics_aggr_fn=train_metrics,
        )
        init = common.make_model(num_classes, cfg["seed"])
        strategy.start(
            grid=grid, initial_arrays=ArrayRecord(init.state_dict()), num_rounds=cfg["rounds"],
            train_config=ConfigRecord({"lr": cfg["lr"]}), evaluate_fn=central_eval,
        )

    t_start = time.time()
    run_simulation(
        server_app=server_app, client_app=client_app, num_supernodes=n_clients,
        # One client at a time: they share the one Apple GPU.
        backend_config={"client_resources": {"num_cpus": os.cpu_count(), "num_gpus": 0.0}},
    )
    # Flower keeps going when clients fail, re-evaluating the unchanged model. Refuse that.
    if len(replies) != cfg["rounds"] or any(r["clients"] != n_clients for r in replies):
        raise RuntimeError(f"FedAvg rounds missing client updates: {replies}")
    for point in curve[1:]:
        point.update(replies[point["round"] - 1])
    return {"curve": curve, "final": curve[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", choices=["centralized", "fedavg", "local"], required=True)
    ap.add_argument("--split", choices=["source", "clip"], default="source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--max-batches", type=int, default=None, help="cap batches per epoch (timing tests only)")
    ap.add_argument("--out", default=None, help="results file (default: results/<setup>_seed<seed>.json)")
    args = ap.parse_args()
    cfg = {k: v for k, v in vars(args).items() if k != "out"}

    dev = common.device()
    images, labels, split = common.load_images(), common.load_labels(), common.load_split(args.split)
    log(
        f"{args.setup} split={args.split} seed={args.seed} device={dev} train={len(split['train_idx'])} "
        f"val={len(split['val_orig_idx'])} clips test={len(split['test_orig_idx'])} clips"
    )

    t0 = time.time()
    result = {"centralized": run_centralized, "local": run_local, "fedavg": run_fedavg}[args.setup](
        cfg, images, labels, split, dev
    )
    import flwr

    result.update({
        "setup": args.setup,
        "config": cfg,
        "split": {k: split[k] for k in ("group", "seed", "num_clients", "num_classes", "audit")},
        "wall_seconds": time.time() - t0,
        "env": {
            "python": platform.python_version(), "torch": torch.__version__, "flwr": flwr.__version__,
            "device": str(dev), "machine": platform.platform(),
        },
    })
    out = Path(args.out) if args.out else HERE / "results" / f"{args.split}_{args.setup}_seed{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    log(f"done in {result['wall_seconds'] / 60:.1f} min -> {out}  final={result['final']}")


if __name__ == "__main__":
    main()
