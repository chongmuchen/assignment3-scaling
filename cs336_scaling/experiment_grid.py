"""Design the B200 pilot grid, submit one selected run, or export results."""

import argparse
import json
from pathlib import Path

from cs336_scaling.schemas import TrainingConfig


def plan():
    configs = []
    for width, depth in ((384, 6), (640, 10), (896, 14)):
        architecture = dict(attention_bias=False, head_dim=64, hidden_size=width,
                            intermediate_size=128 * round((8 * width / 3) / 128),
                            num_attention_heads=width // 64, num_hidden_layers=depth,
                            num_key_value_heads=width // 64, rms_norm_eps=1e-6,
                            rope_theta=1_000_000, tie_word_embeddings=False,
                            dtype="bfloat16", vocab_size=32_000)
        for tokens, seconds in ((2**24, 300), (2**26, 900), (2**28, 4800)):
            for lr in (3e-4, 1e-3):
                config = TrainingConfig.model_validate(dict(
                    architecture_config=architecture,
                    optimizer_config=dict(lr_scheduler=dict(peak_value=lr), weight_decay=0.01),
                    total_train_tokens=tokens, train_batch_size=64, val_batch_size=32,
                    max_runtime_seconds=seconds, n_evals=4, model_seed=0))
                configs.append(config)
    if sum(cfg.max_runtime_seconds for cfg in configs) > 12 * 3600:
        raise ValueError("grid exceeds the course exploration budget")
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    submit = sub.add_parser("submit")
    submit.add_argument("index", type=int, choices=range(18))
    export = sub.add_parser("export")
    export.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps([c.model_dump(mode="json") for c in plan()], indent=2))
        return
    from cs336_scaling import client
    if args.action == "submit":
        config = plan()[args.index]
        if config.max_runtime_seconds > client.get_budget().remaining_seconds:
            parser.error("insufficient remaining reservation for this run")
        print(client.submit_experiment(config).model_dump_json(indent=2))
    else:
        records = [e.model_dump(mode="json") for e in client.list_experiments()]
        args.path.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
