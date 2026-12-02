class Event:
    def __init__(self, name, timestamp=None, timestamp_end=None, **kwargs):
        self.name = name
        self.timestamp = timestamp
        self.timestamp_end = timestamp_end
        self.attributes = dict(kwargs)

    def __str__(self):
        text = f"Event: activity = {self.name}, timestamp = {self.timestamp}, timestamp_end = {self.timestamp_end}"
        attrs = [f"{key} = {value}" for key, value in self.attributes.items()]
        if attrs:
            text += f", {', '.join(attrs)}"
        return text

    def __eq__(self, other):
        if not isinstance(other, Event):
            return False
        return self.name == other.name and self.attributes == other.attributes

    @property
    def json(self):
        return {
            "name": self.name,
            "timestamp": self.timestamp,
            "timestamp_end": self.timestamp_end,
            "attributes": self.attributes,
        }

    @staticmethod
    def clone(event):
        return Event(
            name=event.name,
            timestamp=event.timestamp,
            timestamp_end=event.timestamp_end,
            **dict(event.attributes),
        )
