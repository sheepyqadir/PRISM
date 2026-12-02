import argparse
from pathlib import Path
import time
import pandas as pd

from model import PRISM, apply_tailsig_threshold
from utils.dataset_eval import EvalDataset
from utils.eval import compute_best_prf


def run_eval_log(log_path: Path, model_kwargs: dict, fit_epochs=None, fit_batch_size=None):
    start_time = time.time()
    dataset = EvalDataset(str(log_path))
    detector = PRISM(**model_kwargs)
    detector.fit(dataset, n_epochs=fit_epochs, batch_size=fit_batch_size)
    trace_scores, event_scores, attr_scores = detector.detect(dataset)
    elapsed = time.time() - start_time

    trace_p, trace_r, trace_f1, trace_aupr = compute_best_prf(dataset.case_target, trace_scores)

    event_true = (dataset.binary_targets.sum(axis=2) > 0).astype(int).ravel()
    event_p, event_r, event_f1, event_aupr = compute_best_prf(event_true, event_scores.ravel())

    attr_p, attr_r, attr_f1, attr_aupr = compute_best_prf(dataset.binary_targets.ravel(), attr_scores.ravel())

    print(f"[{dataset.dataset_name}] time={elapsed:.2f}s | params={detector.num_params}")
    print(f"  Trace     : P={trace_p:.4f} R={trace_r:.4f} F1={trace_f1:.4f} AUPR={trace_aupr:.4f}")
    print(f"  Event     : P={event_p:.4f} R={event_r:.4f} F1={event_f1:.4f} AUPR={event_aupr:.4f}")
    print(f"  Attribute : P={attr_p:.4f} R={attr_r:.4f} F1={attr_f1:.4f} AUPR={attr_aupr:.4f}")

    return {
        "dataset": dataset.dataset_name,
        "trace_p": trace_p, "trace_r": trace_r, "trace_f1": trace_f1, "trace_aupr": trace_aupr,
        "event_p": event_p, "event_r": event_r, "event_f1": event_f1, "event_aupr": event_aupr,
        "attr_p": attr_p, "attr_r": attr_r, "attr_f1": attr_f1, "attr_aupr": attr_aupr,
        "time_s": elapsed,
    }


def run_test_xes(xes_path: Path, attribute_keys, threshold: float, model_kwargs: dict, fit_epochs=None, fit_batch_size=None):
    from dataset import XESDataset

    start_time = time.time()
    dataset = XESDataset(str(xes_path), attribute_keys)
    detector = PRISM(**model_kwargs)
    detector.fit(dataset, n_epochs=fit_epochs, batch_size=fit_batch_size)
    trace_scores, _, attr_scores = detector.detect(dataset)
    trace_pred, event_pred, attr_pred = apply_tailsig_threshold(attr_scores, trace_scores, threshold=threshold)
    elapsed = time.time() - start_time

    print(f"[XES Test] {xes_path.name} | traces={len(dataset)} | threshold={threshold:.2f} | time={elapsed:.2f}s")
    print(f"  Flagged traces    : {int(trace_pred.sum())} / {len(trace_pred)}")
    print(f"  Flagged events    : {int(event_pred.sum())}")
    print(f"  Flagged attributes: {int(attr_pred.sum())}")
    return trace_pred, event_pred, attr_pred


def parse_args():
    parser = argparse.ArgumentParser(description="PRISM: Unsupervised Multi-Perspective BPAD")
    parser.add_argument("--mode", choices=["eval", "test"], default="eval")
    parser.add_argument("--eventlog_dir", type=str, default="eventlogs")
    parser.add_argument("--log", type=str, default=None, help="Single .json.gz/.json filename or path for eval")
    parser.add_argument("--output", type=str, default=None, help="Optional CSV output path in eval mode")
    parser.add_argument("--xes_path", type=str, default="BPIC20_PrepaidTravelCost.xes")
    parser.add_argument("--attr_keys", nargs="+", default=["concept:name", "org:resource", "org:role"])
    parser.add_argument("--threshold", type=float, default=0.98)
    parser.add_argument("--epochs", type=int, default=None, help="Override default epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override default batch size")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_kwargs = {
        "seed": args.seed,
        "lr": args.lr,
        "hidden_dim": args.hidden_dim,
    }

    if args.mode == "eval":
        if args.log is not None:
            candidate = Path(args.log)
            log_files = [candidate if candidate.is_file() else Path(args.eventlog_dir) / args.log]
        else:
            log_dir = Path(args.eventlog_dir)
            log_files = sorted(
                log_path for log_path in log_dir.iterdir()
                if log_path.is_file() and log_path.name.endswith((".json.gz", ".json"))
            )

        records = [
            run_eval_log(log_path, model_kwargs, fit_epochs=args.epochs, fit_batch_size=args.batch_size)
            for log_path in log_files
        ]
        if args.output is not None and records:
            pd.DataFrame(records).to_csv(args.output, index=False)
    else:
        run_test_xes(
            Path(args.xes_path),
            args.attr_keys,
            args.threshold,
            model_kwargs,
            fit_epochs=args.epochs,
            fit_batch_size=args.batch_size,
        )
