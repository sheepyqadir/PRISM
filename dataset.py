from collections import defaultdict
import numpy as np
from pm4py.objects.log.importer.xes import importer as xes_importer
from sklearn.preprocessing import LabelEncoder


class XESDataset:
    start_symbol = "\u25b6"
    end_symbol = "\u25a0"

    def __init__(self, xes_path: str, attribute_keys):
        self.dataset_name = xes_path
        self.attribute_keys = list(attribute_keys)
        log = xes_importer.apply(xes_path)

        case_lens = []
        feature_columns = defaultdict(list)
        for trace in log:
            case_lens.append(len(trace) + 2)
            for key in self.attribute_keys:
                feature_columns[key].append(self.start_symbol)
            for event in trace:
                for key in self.attribute_keys:
                    feature_columns[key].append(str(event.get(key, "<MISSING>")))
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

    def __len__(self) -> int:
        return len(self.case_lens)

    @property
    def max_len(self) -> int:
        return int(self.features[0].shape[1])
