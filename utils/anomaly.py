import numpy as np


class AnomalyClass:
    NORMAL = 0
    ANOMALY = 1
    INSERT = 2
    SKIP = 3
    REWORK = 4
    EARLY = 5
    LATE = 6
    SHIFT = 7
    REPLACE = 8
    ATTRIBUTE = 9


def _normal_targets(num_events: int, num_attributes: int) -> np.ndarray:
    return np.zeros((num_events, num_attributes), dtype=int) + AnomalyClass.NORMAL


def _rework_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    start = label["attr"]["start"] + 1
    size = label["attr"]["size"]
    targets[start : start + size, 0] = AnomalyClass.REWORK
    return targets


def _skip_sequence_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    targets[label["attr"]["start"] + 1, 0] = AnomalyClass.SKIP
    return targets


def _late_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    shift_from_idx = label["attr"]["shift_from"] + 1
    shift_to_idx = label["attr"]["shift_to"] + 1
    size = label["attr"]["size"]
    targets[shift_from_idx, 0] = AnomalyClass.SHIFT
    targets[shift_to_idx : shift_to_idx + size, 0] = AnomalyClass.LATE
    return targets


def _early_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    shift_from_idx = label["attr"]["shift_from"] + 1
    shift_to_idx = label["attr"]["shift_to"] + 1
    size = label["attr"]["size"]
    targets[shift_from_idx, 0] = AnomalyClass.SHIFT
    targets[shift_to_idx : shift_to_idx + size, 0] = AnomalyClass.EARLY
    return targets


def _attribute_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    for event_idx, attr_idx in zip(label["attr"]["index"], label["attr"]["attribute_index"]):
        targets[event_idx + 1, attr_idx + 1] = AnomalyClass.ATTRIBUTE
    return targets


def _replace_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    for event_idx in label["attr"]["indices"]:
        targets[event_idx + 1, 0] = AnomalyClass.REPLACE
        targets[event_idx + 1, 1:] = AnomalyClass.ATTRIBUTE
    return targets


def _insert_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    for event_idx in label["attr"]["indices"]:
        targets[event_idx + 1, 0] = AnomalyClass.INSERT
        targets[event_idx + 1, 1:] = AnomalyClass.ATTRIBUTE
    return targets


def _skip_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    for event_idx in label["attr"]["indices"]:
        targets[event_idx + 1, 0] = AnomalyClass.SKIP
    return targets


def _skip_and_insert_targets(label: dict, num_events: int, num_attributes: int) -> np.ndarray:
    targets = _normal_targets(num_events, num_attributes)
    for event_idx in label["attr"]["inserts"]:
        targets[event_idx + 1, 0] = AnomalyClass.INSERT
        targets[event_idx + 1, 1:] = AnomalyClass.ATTRIBUTE
    for event_idx in label["attr"]["skips"]:
        targets[event_idx + 1, 0] = AnomalyClass.SKIP
    return targets


_TARGET_HANDLERS = {
    "Rework": _rework_targets,
    "SkipSequence": _skip_sequence_targets,
    "Late": _late_targets,
    "Early": _early_targets,
    "Attribute": _attribute_targets,
    "Replace": _replace_targets,
    "Insert": _insert_targets,
    "Skip": _skip_targets,
    "SkipAndInsert": _skip_and_insert_targets,
}


def label_to_targets(label, num_events: int, num_attributes: int) -> np.ndarray:
    if label == "normal":
        return _normal_targets(num_events, num_attributes)
    return _TARGET_HANDLERS[label["anomaly"]](label, num_events, num_attributes)
