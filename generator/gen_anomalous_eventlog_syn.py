import argparse
from pathlib import Path
import sys
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator.generation.anomaly import (
    AttributeAnomaly,
    EarlyAnomaly,
    InsertAnomaly,
    LateAnomaly,
    ReworkAnomaly,
    SkipSequenceAnomaly,
)
from generator.generation.utils import generate_for_process_model
from processmining.log import DEFAULT_EVENTLOG_DIR


def build_anomalies():
    return [
        SkipSequenceAnomaly(max_sequence_size=2),
        ReworkAnomaly(max_distance=5, max_sequence_size=3),
        EarlyAnomaly(max_distance=5, max_sequence_size=2),
        LateAnomaly(max_distance=5, max_sequence_size=2),
        InsertAnomaly(max_inserts=2),
        AttributeAnomaly(max_events=3, max_attributes=2),
    ]


def generate_synthetic_logs(
    model_dir: Path,
    output_dir: Path,
    size: int = 5000,
    ratios=None,
    num_attr=None,
    seed: int = 1337,
    one_type: bool = False,
):
    ratios = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45] if ratios is None else ratios
    num_attr = [1, 2, 3, 4] if num_attr is None else num_attr
    model_files = sorted(p for p in model_dir.iterdir() if p.is_file() and p.suffix == ".plg")
    anomalies = build_anomalies()

    if one_type:
        for anomaly in anomalies:
            for model_path in tqdm(model_files, desc=f"Generate ({anomaly.name})"):
                for ratio in ratios:
                    generate_for_process_model(
                        str(model_path),
                        size=size,
                        anomalies=[anomaly],
                        anomaly_p=ratio,
                        num_attr=num_attr,
                        seed=seed,
                        postfix=anomaly.name,
                        output_dir=output_dir,
                    )
    else:
        for model_path in tqdm(model_files, desc="Generate"):
            for ratio in ratios:
                generate_for_process_model(
                    str(model_path),
                    size=size,
                    anomalies=anomalies,
                    anomaly_p=ratio,
                    num_attr=num_attr,
                    seed=seed,
                    output_dir=output_dir,
                )


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic benchmark event logs from PLG2 models.")
    parser.add_argument("--model_dir", type=str, default=str(Path(__file__).resolve().parent / "process_models"))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_EVENTLOG_DIR))
    parser.add_argument("--size", type=int, default=5000)
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    parser.add_argument("--num_attr", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--one_type", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_synthetic_logs(
        Path(args.model_dir),
        Path(args.output_dir),
        size=args.size,
        ratios=args.ratios,
        num_attr=args.num_attr,
        seed=args.seed,
        one_type=args.one_type,
    )
