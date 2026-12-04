"""Train a two-class YOLO detector from a YAML experiment configuration."""
import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="yat19")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--stop-after", type=int, help="Stop after this epoch while keeping the configured schedule")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model = YOLO(args.weights)
    if args.stop_after is not None:
        if not 1 <= args.stop_after <= settings["epochs"]:
            parser.error("--stop-after must be within the configured epochs")

        def stop_after_epoch(trainer):
            if trainer.epoch + 1 >= args.stop_after:
                trainer.stop = True

        model.add_callback("on_fit_epoch_end", stop_after_epoch)
    model.train(data=str(args.data.resolve()), project=str(args.project.resolve()), name=args.name,
                device=args.device, **settings)


if __name__ == "__main__":
    main()
