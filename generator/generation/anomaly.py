import inspect
import sys
import numpy as np

from processmining.case import Case
from processmining.event import Event
from utils.anomaly import AnomalyClass


class Anomaly:
    def __init__(self):
        self.graph = None
        self.activities = None
        self.attributes = None
        self.name = self.__class__.__name__[:-7]

    def __str__(self):
        return self.name

    @property
    def json(self):
        return {
            "anomaly": str(self),
            "parameters": {k: v for k, v in vars(self).items() if k not in {"graph", "attributes"}},
        }

    @property
    def event_len(self):
        length = 1
        if self.attributes is not None:
            length += len(self.attributes)
        return length

    @staticmethod
    def targets(label, num_events, num_attributes):
        return np.zeros((num_events, num_attributes), dtype=int) + AnomalyClass.NORMAL

    @staticmethod
    def pretty_label(label):
        return "Normal"

    def apply_to_case(self, case):
        pass

    def apply_to_path(self, path):
        return self.apply_to_case(self.path_to_case(path))

    def path_to_case(self, path, label=None):
        graph = self.graph
        case = Case(label=label)
        for idx in range(0, len(path), self.event_len):
            event = Event(name=graph.nodes[path[idx]]["value"])
            for offset in range(1, self.event_len):
                attr_name = graph.nodes[path[idx + offset]]["name"]
                attr_value = graph.nodes[path[idx + offset]]["value"]
                event.attributes[attr_name] = attr_value
            case.add_event(event)
        return case

    def generate_random_event(self):
        if self.activities is None:
            raise RuntimeError("activities has not been set.")
        event = Event(name=f"Random activity {np.random.randint(1, len(self.activities))}")
        if self.attributes is not None:
            event.attributes = {
                attr.name: f"Random {attr.name} {np.random.randint(1, len(attr.values))}"
                for attr in self.attributes
            }
        return event


class NoneAnomaly(Anomaly):
    def __init__(self):
        super().__init__()
        self.name = "Normal"

    def apply_to_case(self, case):
        case.attributes["label"] = "normal"
        return case


class ReworkAnomaly(Anomaly):
    def __init__(self, max_sequence_size=2, max_distance=0):
        self.max_sequence_size = max_sequence_size
        self.max_distance = max_distance
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 1:
            return NoneAnomaly().apply_to_case(case)

        size = np.random.randint(2, min(len(case), self.max_sequence_size) + 1)
        start = np.random.randint(0, len(case) - size + 1)
        distance = np.random.randint(0, min(len(case) - (start + size), self.max_distance) + 1)

        events = case.events
        dupe_sequence = [Event.clone(event) for event in events[start : start + size]]
        inserted = [event.json for event in dupe_sequence]

        insert_pos = start + size + distance
        case.events = events[:insert_pos] + dupe_sequence + events[insert_pos:]
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "size": int(size),
                "start": int(insert_pos),
                "inserted": inserted,
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        start = label["attr"]["start"] + 1
        size = label["attr"]["size"]
        targets[start : start + size, 0] = AnomalyClass.REWORK
        return targets


class SkipSequenceAnomaly(Anomaly):
    def __init__(self, max_sequence_size=1):
        self.max_sequence_size = max_sequence_size
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 2:
            return NoneAnomaly().apply_to_case(case)

        size = np.random.randint(1, min(len(case) - 1, self.max_sequence_size) + 1)
        start = np.random.randint(0, len(case) - size)
        end = start + size

        events = case.events
        skipped = [event.json for event in events[start:end]]
        case.events = events[:start] + events[end:]
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "size": int(size),
                "start": int(start),
                "skipped": skipped,
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        start = label["attr"]["start"] + 1
        targets[start, 0] = AnomalyClass.SKIP
        return targets


class LateAnomaly(Anomaly):
    def __init__(self, max_distance=1, max_sequence_size=1):
        self.max_distance = max_distance
        self.max_sequence_size = max_sequence_size
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 2:
            return NoneAnomaly().apply_to_case(case)

        size = np.random.randint(1, min(len(case) - 1, self.max_sequence_size + 1))
        distance = np.random.randint(1, min(len(case) - size, self.max_distance + 1))
        shift_from = np.random.randint(0, len(case) - size - distance)
        shift_to = shift_from + distance

        events = case.events
        case.events = (
            events[:shift_from]
            + events[shift_from + size : shift_to + size]
            + events[shift_from : shift_from + size]
            + events[shift_to + size :]
        )
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "shift_from": int(shift_from),
                "shift_to": int(shift_to),
                "size": int(size),
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        shift_from_idx = label["attr"]["shift_from"] + 1
        shift_to_idx = label["attr"]["shift_to"] + 1
        size = label["attr"]["size"]
        targets[shift_from_idx, 0] = AnomalyClass.SHIFT
        targets[shift_to_idx : shift_to_idx + size, 0] = AnomalyClass.LATE
        return targets


class EarlyAnomaly(Anomaly):
    def __init__(self, max_distance=1, max_sequence_size=1):
        self.max_distance = max_distance
        self.max_sequence_size = max_sequence_size
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 2:
            return NoneAnomaly().apply_to_case(case)

        size = np.random.randint(1, min(len(case) - 1, self.max_sequence_size + 1))
        distance = np.random.randint(1, min(len(case) - size, self.max_distance + 1))
        shift_src = np.random.randint(distance, len(case) - size)
        shift_dst = shift_src - distance

        events = case.events
        case.events = events[:shift_dst] + events[shift_src : shift_src + size] + events[shift_dst:shift_src] + events[shift_src + size :]
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "shift_from": int(shift_src + size),
                "shift_to": int(shift_dst),
                "size": int(size),
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        shift_from_idx = label["attr"]["shift_from"] + 1
        shift_to_idx = label["attr"]["shift_to"] + 1
        size = label["attr"]["size"]
        targets[shift_from_idx, 0] = AnomalyClass.SHIFT
        targets[shift_to_idx : shift_to_idx + size, 0] = AnomalyClass.EARLY
        return targets


class AttributeAnomaly(Anomaly):
    def __init__(self, max_events=1, max_attributes=1):
        super().__init__()
        self.max_events = max_events
        self.max_attributes = max_attributes

    def apply_to_case(self, case):
        if not self.attributes or self.max_attributes < 1:
            return NoneAnomaly().apply_to_case(case)

        num_corrupt_events = np.random.randint(1, min(len(case), self.max_events) + 1)
        event_indices = sorted(np.random.choice(range(len(case)), num_corrupt_events, replace=False))
        indices = []
        original_attribute_values = []
        affected_attribute_names = []
        for event_index in event_indices:
            num_corrupt_attrs = np.random.randint(1, min(len(self.attributes), self.max_attributes) + 1)
            attribute_indices = sorted(np.random.choice(range(len(self.attributes)), num_corrupt_attrs, replace=False))
            for attribute_index in attribute_indices:
                affected_attribute = self.attributes[attribute_index]
                original_val = case[event_index].attributes[affected_attribute.name]
                indices.append(int(event_index))
                original_attribute_values.append(original_val)
                affected_attribute_names.append(affected_attribute.name)
                case[event_index].attributes[affected_attribute.name] = affected_attribute.random_value()

        attribute_names = sorted(attr.name for attr in self.attributes)
        encoded_attr_indices = [attribute_names.index(name) for name in affected_attribute_names]
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "index": indices,
                "attribute_index": encoded_attr_indices,
                "attribute": affected_attribute_names,
                "original": original_attribute_values,
            },
        }
        return case

    def apply_to_path(self, path):
        case_len = int(len(path) / self.event_len)
        num_corrupt_events = np.random.randint(1, min(case_len, self.max_events) + 1)
        selected_indices = sorted(np.random.choice(range(case_len), num_corrupt_events, replace=False))

        indices = []
        original_attribute_values = []
        affected_attribute_names = []
        attribute_domains = []
        for index in selected_indices:
            num_corrupt_attrs = np.random.randint(1, min(len(self.attributes), self.max_attributes) + 1)
            attribute_indices = sorted(np.random.choice(range(len(self.attributes)), num_corrupt_attrs, replace=False))
            for attribute_index in attribute_indices:
                affected_attribute = self.attributes[attribute_index]
                predecessor = path[index * self.event_len + attribute_index]
                valid_values = [self.graph.nodes[node]["value"] for node in self.graph.successors(predecessor)]
                wrong_domain = [val for val in affected_attribute.domain if val not in valid_values]
                original_val = self.graph.nodes[path[index * self.event_len + attribute_index + 1]]["value"]

                indices.append(int(index))
                original_attribute_values.append(original_val)
                affected_attribute_names.append(affected_attribute.name)
                attribute_domains.append(wrong_domain)

        attribute_names = sorted(attr.name for attr in self.attributes)
        encoded_attr_indices = [attribute_names.index(name) for name in affected_attribute_names]
        label = {
            "anomaly": str(self),
            "attr": {
                "index": indices,
                "attribute_index": encoded_attr_indices,
                "attribute": affected_attribute_names,
                "original": original_attribute_values,
            },
        }
        case = self.path_to_case(path, label)
        for index, affected_attribute, wrong_domain in zip(indices, affected_attribute_names, attribute_domains):
            case[index].attributes[affected_attribute] = np.random.choice(wrong_domain)
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        for event_idx, attr_idx in zip(label["attr"]["index"], label["attr"]["attribute_index"]):
            targets[event_idx + 1, attr_idx + 1] = AnomalyClass.ATTRIBUTE
        return targets


class ReplaceAnomaly(Anomaly):
    def __init__(self, max_replacements=1):
        self.max_replacements = max_replacements
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 2:
            return NoneAnomaly().apply_to_case(case)

        num_replacements = np.random.randint(1, min(int(len(case) / 3), self.max_replacements) + 1)
        places = sorted(np.random.choice(np.arange(len(case) - 1, step=2), num_replacements, replace=False))

        events = case.events
        replaced = [events[idx].json for idx in places]
        for place in places:
            events = events[:place] + [self.generate_random_event()] + events[place + 1 :]
        case.events = events
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "indices": [int(idx) for idx in places],
                "replaced": replaced,
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        for event_idx in label["attr"]["indices"]:
            targets[event_idx + 1, 0] = AnomalyClass.REPLACE
            targets[event_idx + 1, 1:] = AnomalyClass.ATTRIBUTE
        return targets


class InsertAnomaly(Anomaly):
    def __init__(self, max_inserts=1):
        self.max_inserts = max_inserts
        super().__init__()

    def apply_to_case(self, case):
        if len(case) < 2:
            return NoneAnomaly().apply_to_case(case)

        num_inserts = np.random.randint(1, min(int(len(case) / 2), self.max_inserts) + 1)
        insert_places = sorted(np.random.choice(range(len(case) - 1), num_inserts, replace=False))
        insert_places += np.arange(len(insert_places))

        events = case.events
        for place in insert_places:
            events = events[:place] + [self.generate_random_event()] + events[place:]
        case.events = events
        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "indices": [int(idx) for idx in insert_places],
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        for event_idx in label["attr"]["indices"]:
            targets[event_idx + 1, 0] = AnomalyClass.INSERT
            targets[event_idx + 1, 1:] = AnomalyClass.ATTRIBUTE
        return targets


class SkipAnomaly(Anomaly):
    def __init__(self, max_skips=2):
        self.max_skips = max_skips
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 4:
            return NoneAnomaly().apply_to_case(case)

        num_skips = np.random.randint(2, min(int(len(case) / 2), self.max_skips) + 1)
        skip_places = sorted(np.random.choice(range(len(case) - 1), num_skips, replace=False))

        skipped = [case.events[idx].json for idx in skip_places]
        case.events = [event for idx, event in enumerate(case.events) if idx not in skip_places]
        skip_places -= np.arange(len(skip_places))
        skip_places = list(set(skip_places))

        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "indices": [int(idx) for idx in skip_places],
                "skipped": skipped,
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        for event_idx in label["attr"]["indices"]:
            targets[event_idx + 1, 0] = AnomalyClass.SKIP
        return targets


class SkipAndInsertAnomaly(Anomaly):
    def __init__(self, max_skips=1, max_inserts=1):
        self.max_skips = max_skips
        self.max_inserts = max_inserts
        super().__init__()

    def apply_to_case(self, case):
        if len(case) <= 2:
            return NoneAnomaly().apply_to_case(case)

        num_skips = np.random.randint(1, min(int(len(case) / 2), self.max_skips) + 1)
        skip_places = sorted(np.random.choice(range(len(case) - 1), num_skips, replace=False))

        skipped = [case.events[idx].json for idx in skip_places]
        events = [case.events[idx] for idx in range(len(case)) if idx not in skip_places]
        skip_places -= np.arange(len(skip_places))

        num_inserts = np.random.randint(1, min(int(len(events) / 2), self.max_inserts) + 1)
        insert_places = sorted(np.random.choice(range(len(events) - 1), num_inserts, replace=False))
        shifted_inserts = insert_places + np.arange(len(insert_places))

        for place in shifted_inserts:
            events = events[:place] + [self.generate_random_event()] + events[place:]
        case.events = events

        skip_places = skip_places + np.array([np.sum(insert_places < s) for s in skip_places])
        skip_places = list(set(skip_places))

        case.attributes["label"] = {
            "anomaly": str(self),
            "attr": {
                "skips": [int(idx) for idx in skip_places],
                "skipped": skipped,
                "inserts": [int(idx) for idx in shifted_inserts],
            },
        }
        return case

    @staticmethod
    def targets(label, num_events, num_attributes):
        targets = Anomaly.targets(label, num_events, num_attributes)
        for event_idx in label["attr"]["inserts"]:
            targets[event_idx + 1, 0] = AnomalyClass.INSERT
            targets[event_idx + 1, 1:] = AnomalyClass.ATTRIBUTE
        for event_idx in label["attr"]["skips"]:
            targets[event_idx + 1, 0] = AnomalyClass.SKIP
        return targets


ANOMALIES = {name[:-7]: cls for name, cls in inspect.getmembers(sys.modules[__name__], inspect.isclass) if name.endswith("Anomaly")}
