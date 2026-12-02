# PRISM: A Process-Constrained Prediction and Localization Framework for Multi-Perspective Business Process Anomaly Detection

PRISM is an unsupervised anomaly detection framework for multi-perspective business process event logs across trace, event, and attribute granularities.

## Key Components

1. **Empirical Process Priors**: Parameter-free unpruned directly-follows graph (DFG) transition probabilities and directional branching entropies.
2. **PRISMNet**: Target-excluded bidirectional decay-associative state-space encoders with activity-conditioned isolated auxiliary attribute heads. Short batches ($T \le 256$) use dense dual matrices, while longer batches ($T > 256$) switch to an exact chunked state-space duality (SSD) scan ($chunk\_size = 64$) for linear memory scaling.
3. **EMA-MAD & PSRA**: Entropy-discounted EMA-MAD trace weighting mitigates contamination bias during training, and Prefix-State Resumption Alignment (PSRA) resolves displaced event spans and recovery false alarms at inference.

## Requirements

Install the dependencies in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Directory Structure

```text
PRISM/
├── main.py                              # Entry point supporting eval (.json/.json.gz) and test (.xes) modes
├── dataset.py                           # Unlabeled XES event log loader for test mode
├── model/
│   ├── prism_net.py                     # DecayAssociativeStateBlock, chunked SSD scan, and PRISMNet
│   └── prism.py                         # Empirical DFG priors, EMA-MAD training, PSRA, and TailSig
├── utils/
│   ├── dataset_eval.py                  # Labeled JSON/JSON.GZ loader for benchmark evaluation
│   ├── anomaly.py                       # Label-to-target matrix conversion across anomaly types
│   └── eval.py                          # Best-F1 and AUPR metrics
├── processmining/
│   ├── event.py                         # Event container
│   ├── case.py                          # Case trace container
│   └── log.py                           # XES/JSON event log parser and serializer
├── generator/
│   ├── gen_anomalous_real_life_log.py   # Anomaly injection script for real-life XES logs
│   ├── gen_anomalous_eventlog_syn.py    # Synthetic benchmark log generator from PLG2 models
│   ├── generation/                      # Anomaly types and stochastic log generation utilities
│   ├── process_models/                  # 8 PLG2 synthetic process models (.plg)
│   └── real_life_logs/                  # Place raw real-life .xes / .xes.gz logs here
├── eventlogs/                           # Output benchmark logs (.json.gz) for --mode eval
└── tests/
    └── test_zero_leakage.py             # Zero-leakage, chunked-SSD equivalence, and padding-invariance checks
```

## Dataset Preparation & Anomaly Injection

Benchmark logs used by `--mode eval` are stored as `.json.gz` files in `eventlogs/`. The `generator/` and `processmining/` modules follow the BINet / GAMA benchmark generation protocol.

1. **Synthetic logs** (8 models already provided in `generator/process_models/`):

```bash
python generator/gen_anomalous_eventlog_syn.py
```

2. **Real-life logs**: Download the public real-life `.xes` / `.xes.gz` event logs from 4TU.ResearchData into `generator/real_life_logs/`, then inject anomalies (`AP = 0.05` to `0.45`):

```bash
python generator/gen_anomalous_real_life_log.py
```

Pass `--one_type` to either script to generate single-anomaly-type evaluation logs instead of mixed anomalies.

## Usage

### 1. Verification Tests

```bash
python tests/test_zero_leakage.py
```

### 2. Evaluation Mode (`eval`)

Run on `eventlogs/` or a single benchmark file:

```bash
python main.py --mode eval --eventlog_dir eventlogs
python main.py --mode eval --eventlog_dir eventlogs --log Receipt-0.10.json.gz
```

### 3. Test Mode (`test`)

Detect anomalies directly on an unlabeled `.xes` event log using the fixed `TailSig` threshold (`0.98` by default):

```bash
python main.py --mode test --xes_path BPIC20_PrepaidTravelCost.xes --attr_keys concept:name org:resource org:role --threshold 0.98
```
