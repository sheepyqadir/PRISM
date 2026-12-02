import numpy as np

from processmining.event import Event


class Case:
    def __init__(self, id=None, events=None, **kwargs):
        self.id = id
        self.events = [] if events is None else events
        self.attributes = dict(kwargs)

    def __eq__(self, other):
        if len(self) != len(other):
            return False
        return all(a == b for a, b in zip(self, other)) and self.attributes == other.attributes

    def __iter__(self):
        return iter(self.events)

    def __str__(self):
        parts = [f"Case {self.id}: #events = {self.num_events}"]
        case_attrs = [f"{key} = {value}" for key, value in self.attributes.items()]
        if case_attrs:
            parts.append(f", {', '.join(case_attrs)}")
        parts.append("-" * len(parts[0]))

        for idx, event in enumerate(self.events):
            line = f"Event {idx + 1}: name = {event.name}, timestamp = {event.timestamp}"
            event_attrs = [f"{key} = {value}" for key, value in event.attributes.items()]
            if event_attrs:
                line += f", {', '.join(event_attrs)}"
            parts.append(line)

        parts.append("")
        return "\n".join(parts)

    def __getitem__(self, indices):
        return np.asarray(self.events)[indices]

    def __setitem__(self, index, value):
        self.events[index] = value

    def __len__(self):
        return len(self.events)

    def index(self, item):
        return self.events.index(item)

    def add_event(self, event):
        self.events.append(event)

    @property
    def num_events(self):
        return len(self.events)

    @property
    def trace(self):
        return [str(event.name) for event in self.events]

    @property
    def attribute_names(self):
        return set().union(*(event.attributes.keys() for event in self.events))

    @property
    def json(self):
        return {
            "id": self.id,
            "events": [event.json for event in self.events],
            "attributes": self.attributes,
        }

    @staticmethod
    def clone(trace):
        events = [Event.clone(event) for event in trace.events]
        return Case(id=trace.id, events=events, **dict(trace.attributes))
