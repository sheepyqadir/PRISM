import argparse
from pathlib import Path
import sys
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator.generation.anomaly import (
    AttributeAnomaly,
    EarlyAnomaly,
    InsertAnomaly,
    LateAnomaly,
    NoneAnomaly,
    ReworkAnomaly,
    SkipSequenceAnomaly,
)
from generator.generation.attribute_generator import CategoricalAttributeGenerator
from processmining.log import DEFAULT_EVENTLOG_DIR, EventLog


def build_anomalies(event_log: EventLog):
    anomalies = [
        SkipSequenceAnomaly(max_sequence_size=2),
        ReworkAnomaly(max_distance=5, max_sequence_size=3),
        EarlyAnomaly(max_distance=5, max_sequence_size=2),
        LateAnomaly(max_distance=5, max_sequence_size=2),
        InsertAnomaly(max_inserts=2),
    ]
    if event_log.num_event_attributes > 1:
        anomalies.append(AttributeAnomaly(max_events=3, max_attributes=min(2, event_log.num_activities)))

    unique_attrs = event_log.unique_attribute_values
    attr_generators = [
        CategoricalAttributeGenerator(name=name, values=values)
        for name, values in unique_attrs.items()
        if name != "name"
    ]
    activities = event_log.unique_activities
    for anomaly in anomalies:
        anomaly.activities = activities
        anomaly.attributes = attr_generators
    return anomalies


def inject_real_life_logs(input_dir: Path, output_dir: Path, ratios, seed: int = 0, one_type: bool = False):
    np.random.seed(seed)
    log_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and (p.name.endswith(".xes") or p.name.endswith(".xes.gz"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for log_path in log_files:
        base_name = log_path.name.split(".")[0]
        base_log = EventLog.from_xes(log_path)
        for ratio in ratios:
            if one_type:
                for anomaly in build_anomalies(base_log):
                    work_log = base_log.clone()
                    for case in tqdm(work_log, desc=f"{base_name} ({ratio:.2f}, {anomaly.name})"):
                        if np.random.uniform(0, 1) <= ratio:
                            anomaly.apply_to_case(case)
                        else:
                            NoneAnomaly().apply_to_case(case)
                    work_log.save_json(output_dir / f"{base_name}-{ratio:.2f}-{anomaly.name}.json.gz")
            else:
                work_log = base_log.clone()
                anomalies = build_anomalies(work_log)
                for case in tqdm(work_log, desc=f"{base_name} ({ratio:.2f})"):
                    if np.random.uniform(0, 1) <= ratio:
                        np.random.choice(anomalies).apply_to_case(case)
                    else:
                        NoneAnomaly().apply_to_case(case)
                work_log.save_json(output_dir / f"{base_name}-{ratio:.2f}.json.gz")


def parse_args():
    parser = argparse.ArgumentParser(description="Inject anomalies into raw real-life XES event logs.")
    parser.add_argument("--input_dir", type=str, default=str(Path(__file__).resolve().parent / "real_life_logs"))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_EVENTLOG_DIR))
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one_type", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    inject_real_life_logs(
        Path(args.input_dir),
        Path(args.output_dir),
        args.ratios,
        seed=args.seed,
        one_type=args.one_type,
    )
