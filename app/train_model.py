from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.modeling import DEFAULT_MODEL_PATH, train_and_save_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train mortgage approval model")
    parser.add_argument("--data", default="data/loan_data.csv", help="Path to training CSV")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Output PKL path")
    args = parser.parse_args()

    artifact = train_and_save_model(Path(args.data), Path(args.model))
    print("Model saved to", args.model)
    print("Best model:", artifact["best_model"])
    print(json.dumps(artifact["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
