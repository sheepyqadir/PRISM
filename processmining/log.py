import gzip
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from processmining.case import Case
from processmining.event import Event
from utils.dataset_eval import IGNORED_GLOBAL_EVENT_ATTRS

DEFAULT_EVENTLOG_DIR = Path(__file__).resolve().parent.parent / "eventlogs"


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class EventLog:
    start_symbol = "\u25b6"
    end_symbol = "\u25a0"

    def __init__(self, cases=None, **kwargs):
        self.cases = [] if not cases else cases
        self.attributes = dict(kwargs)

    def __iter__(self):
        return iter(self.cases)

    def __getitem__(self, indices):
        return np.asarray(self.cases)[indices]

    def __setitem__(self, index, value):
        self.cases[index] = value

    def __str__(self):
        return (
            f"Event Log: #cases: {self.num_cases}, #events: {self.num_events}, "
            f"#activities: {self.num_activities}, Max case length: {self.max_case_len}"
        )

    def __len__(self):
        return len(self.cases)

    @property
    def event_attribute_keys(self):
        attributes = ["name"]
        if "global_attributes" in self.attributes and "event" in self.attributes["global_attributes"]:
            attributes += sorted(
                key for key in self.attributes["global_attributes"]["event"].keys()
                if key not in IGNORED_GLOBAL_EVENT_ATTRS
            )
        elif self.cases and self.cases[0].events:
            attributes += sorted(
                key for key in self.cases[0].events[0].attributes.keys()
                if not key.startswith("_")
            )
        return attributes

    @property
    def num_event_attributes(self):
        return len(self.event_attribute_keys)

    def get_unique_attribute_values(self, attribute_key):
        if attribute_key == "name":
            return sorted(self.unique_activities)
        return sorted(
            {
                event.attributes[attribute_key]
                for case in self.cases
                for event in case
                if attribute_key in event.attributes
            }
        )

    def add_case(self, case):
        self.cases.append(case)

    @property
    def unique_activities(self):
        return list({event.name for case in self.cases for event in case})

    @property
    def unique_attribute_values(self):
        return {key: self.get_unique_attribute_values(key) for key in self.event_attribute_keys}

    @property
    def num_activities(self):
        return len(self.unique_activities)

    @property
    def num_cases(self):
        return len(self.cases)

    @property
    def case_lens(self):
        return np.array([case.num_events for case in self.cases])

    @property
    def max_case_len(self):
        return self.case_lens.max()

    @property
    def num_events(self):
        return self.case_lens.sum()

    def clone(self):
        return EventLog(cases=[Case.clone(case) for case in self.cases], **dict(self.attributes))

    @staticmethod
    def from_dict(log):
        event_log = EventLog(**log["attributes"])
        cases = log["traces"] if "traces" in log else log["cases"]
        for case in cases:
            new_case = Case(id=case.get("id"), **case["attributes"])
            for event in case["events"]:
                new_case.add_event(
                    Event(name=event["name"], timestamp=event.get("timestamp"), **event["attributes"])
                )
            event_log.add_case(new_case)
        return event_log

    @staticmethod
    def from_json(file_path):
        path = Path(file_path)
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fp:
                log = json.loads(fp.read().decode("utf-8"))
        else:
            with open(path, "rb") as fp:
                log = json.loads(fp.read().decode("utf-8"))
        return EventLog.from_dict(log)

    @staticmethod
    def from_xes(file_path):
        path = Path(file_path)
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fp:
                log = ET.parse(fp).getroot()
        else:
            log = ET.parse(path).getroot()

        classifiers = []
        extensions = []
        global_attr = {}
        cases = []
        log_attrs = {}

        def parse_attribute(element):
            attr = {
                "type": _local_tag(element.tag),
                "value": element.attrib["value"],
            }
            if len(element):
                nested = [parse_attribute(child) for child in element]
                attr["attr"] = {key: val for key, val in nested if key is not None}
            if "key" not in element.attrib:
                return None, None
            return element.attrib["key"], attr

        def parse_event(event_elem):
            attr = {
                child.attrib["key"]: child.attrib["value"]
                for child in event_elem
                if "key" in child.attrib and "value" in child.attrib
            }
            timestamp = attr.get("time:timestamp")
            name = ""
            if classifiers:
                keys = classifiers[0]["keys"]
                if any(key not in attr for key in keys):
                    return None
                name = "+".join(attr[key] for key in keys)
            elif "concept:name" in attr:
                name = attr["concept:name"]
            return Event(name=name, timestamp=timestamp, **attr)

        def parse_case(trace_elem):
            events = []
            case_attr = {}
            for child in trace_elem:
                tag = _local_tag(child.tag)
                if tag == "event":
                    event = parse_event(child)
                    if event is not None:
                        events.append(event)
                elif "key" in child.attrib and "value" in child.attrib:
                    case_attr[child.attrib["key"]] = child.attrib["value"]
            case_id = case_attr.get("concept:name")
            case_attr.pop("id", None)
            return Case(id=case_id, events=events, **case_attr)

        for child in log:
            tag = _local_tag(child.tag)
            if tag == "extension":
                extensions.append(dict(child.attrib))
            elif tag == "global":
                scope = child.attrib["scope"]
                global_attr[scope] = {
                    attribute.attrib["key"]: {
                        "type": _local_tag(attribute.tag),
                        "value": attribute.attrib["value"],
                    }
                    for attribute in child
                    if "key" in attribute.attrib and "value" in attribute.attrib
                }
            elif tag == "classifier":
                classifiers.append({
                    "name": child.attrib["name"],
                    "keys": child.attrib["keys"].split(" "),
                })
            elif tag == "trace":
                cases.append(parse_case(child))
            elif tag in {"string", "date", "int", "float", "boolean", "id", "list", "container"}:
                if child.attrib.get("key"):
                    key, parsed_attr = parse_attribute(child)
                    if key is not None:
                        log_attrs[key] = parsed_attr

        return EventLog(
            cases=cases,
            extensions=extensions,
            global_attributes=global_attr,
            classifiers=classifiers,
            **log_attrs,
        )

    @property
    def json(self):
        return {"cases": [case.json for case in self.cases], "attributes": self.attributes}

    def save(self, name, postfix=None, p=0.0, number=1, output_dir=None):
        stem = Path(name).name.split(".")[0]
        if postfix is None:
            base_name = f"{stem}-{p:.2f}-{number}"
        else:
            base_name = f"{stem}-{p:.2f}-{number}-{postfix}"
        target_dir = DEFAULT_EVENTLOG_DIR if output_dir is None else Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        self.save_json(target_dir / f"{base_name}.json.gz")

    def save_json(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as outfile:
            json.dump(self.json, outfile, sort_keys=True, indent=4, separators=(",", ": "))
