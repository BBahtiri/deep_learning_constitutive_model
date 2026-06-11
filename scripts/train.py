"""Train a model from a YAML config.

Usage:
    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/baseline.yaml \
        --override training.epochs=100 model.rnn=gru --tag quick
    python scripts/train.py --config configs/baseline.yaml \
        --train-names epoxy_1_1_1,... --val-names epoxy_2_1_1,...   (LOCO splits)
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def parse_overrides(pairs):
    out = {}
    for pair in pairs or []:
        key, val = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        # YAML-ish literal parsing
        import yaml
        node[parts[-1]] = yaml.safe_load(val)
    return out


def build_model(cfg, consts):
    from pidl.models import AutoregressiveRNN, ConditionalGSM, RepairedPIDL

    m = dict(cfg["model"])
    kind = m.pop("kind")
    if kind == "repaired_pidl":
        return RepairedPIDL(**m, **consts)
    if kind == "conditional_gsm":
        return ConditionalGSM(**m, **consts)
    if kind == "autoregressive":
        m2 = {k: v for k, v in m.items() if k in
              ("rnn", "rnn_units", "rnn_layers", "head_hidden", "l2")}
        return AutoregressiveRNN(**m2, s_sigma=consts["s_sigma"])
    raise ValueError(f"Unknown model kind {kind}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[],
                    help="dot.path=value pairs")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--train-names", default=None,
                    help="comma-separated experiment names (custom split)")
    ap.add_argument("--val-names", default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args(argv)

    from pidl.utils import (deep_update, describe_environment, get_logger,
                            load_config, make_experiment_dir, save_json,
                            set_seeds)

    cfg = deep_update(load_config(args.config), parse_overrides(args.override))
    tag = args.tag or cfg.get("tag", "run")
    outdir = args.outdir or make_experiment_dir(
        os.path.join(REPO, cfg["output"]["base_dir"]), tag)
    os.makedirs(outdir, exist_ok=True)
    log = get_logger("pidl", os.path.join(outdir, "train.log"))
    log.info("Output dir: %s", outdir)
    log.info("Environment: %s", describe_environment())

    set_seeds(int(cfg.get("seed", 42)), bool(cfg.get("deterministic_ops", False)))

    from pidl.training import ARTrainer, Trainer, prepare_data

    bundle = prepare_data(
        cfg,
        os.path.join(REPO, cfg["data"]["train_dir"]),
        os.path.join(REPO, cfg["data"]["val_dir"]),
        train_names=args.train_names.split(",") if args.train_names else None,
        val_names=args.val_names.split(",") if args.val_names else None,
    )
    log.info("Train curves: %s", bundle.train_ds.names)
    log.info("Val curves: %s", bundle.val_ds.names)
    save_json({"train": bundle.train_ds.names, "val": bundle.val_ds.names},
              os.path.join(outdir, "split.json"))

    model = build_model(cfg, bundle.consts)
    if cfg["model"]["kind"] == "autoregressive":
        trainer = ARTrainer(model, cfg, bundle, outdir)
    else:
        trainer = Trainer(model, cfg, bundle, outdir)
    trainer.fit()
    log.info("Done. Artifacts in %s", outdir)
    print(outdir)  # for scripting
    return outdir


if __name__ == "__main__":
    main()
