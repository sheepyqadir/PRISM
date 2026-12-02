import gzip
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import LabelEncoder

from utils.anomaly import AnomalyClass, label_to_targets

IGNORED_GLOBAL_EVENT_ATTRS = {
    "concept:name",
    "time:timestamp",
    "lifecycle:transition",
    "EventID",
    "activityNameEN",
    "activityNameNL",
    "dateFinished",
    "question",
    "product",
    "EventOrigin",
    "Action",
    "organization involved",
    "impact",
    "concept:instance",
}


class EvalDataset:
    start_symbol = "\u25b6"
    end_symbol = "\u25a0"

    def __init__(self, file_path: str):
        path = Path(file_path)
        self.dataset_name = path.name.replace(".json.gz", "").replace(".json", "")

        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fp:
                raw = json.loads(fp.read().decode("utf-8"))
        else:
            with open(path, "rb") as fp:
                raw = json.loads(fp.read().decode("utf-8"))

        cases = raw["traces"] if "traces" in raw else raw["cases"]
        log_attrs = raw.get("attributes", {})

        if "global_attributes" in log_attrs and "event" in log_attrs["global_attributes"]:
            extra_keys = sorted(
                k for k in log_attrs["global_attributes"]["event"].keys()
                if k not in IGNORED_GLOBAL_EVENT_ATTRS
            )
        else:
            extra_keys = sorted(k for k in cases[0]["events"][0]["attributes"].keys() if not k.startswith("_"))
        self.attribute_keys = ["name"] + extra_keys

        feature_columns = {k: [] for k in self.attribute_keys}
        case_lens = []
        labels = []
        for case in cases:
            events = case["events"]
            case_lens.append(len(events) + 2)
            labels.append(case["attributes"]["label"])

            for key in self.attribute_keys:
                feature_columns[key].append(self.start_symbol)
            for event in events:
                feature_columns["name"].append(event["name"])
                for key in extra_keys:
                    feature_columns[key].append(event["attributes"][key])
            for key in self.attribute_keys:
                feature_columns[key].append(self.end_symbol)

        self.encoders = {}
        for key in self.attribute_keys:
            encoder = LabelEncoder()
            feature_columns[key] = encoder.fit_transform(feature_columns[key]) + 1
            self.encoders[key] = encoder

        self.case_lens = np.asarray(case_lens, dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(self.case_lens)[:-1]))
        max_len = int(self.case_lens.max())

        self.features = [np.zeros((len(self.case_lens), max_len), dtype=np.int64) for _ in self.attribute_keys]
        for case_idx, (offset, trace_len) in enumerate(zip(offsets, self.case_lens)):
            for attr_idx, key in enumerate(self.attribute_keys):
                self.features[attr_idx][case_idx, :trace_len] = feature_columns[key][offset : offset + trace_len]

        self.attribute_dims = np.asarray([int(feat.max()) for feat in self.features], dtype=np.int64)
        self.mask = np.ones((len(self.case_lens), max_len), dtype=bool)
        for trace_mask, trace_len in zip(self.mask, self.case_lens):
            trace_mask[:trace_len] = False

        self.labels = np.asarray(labels, dtype=object)
        num_attrs = len(self.attribute_keys)
        self.classes = np.asarray([label_to_targets(label, max_len, num_attrs) for label in self.labels])

        targets = np.copy(self.classes)
        targets[targets > AnomalyClass.ANOMALY] = AnomalyClass.ANOMALY
        self.binary_targets = targets

        self.case_target = np.asarray([0.0 if label == "normal" else 1.0 for label in self.labels], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.case_lens)

    @property
    def max_len(self) -> int:
        return int(self.features[0].shape[1])
