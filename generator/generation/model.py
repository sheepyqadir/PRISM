import xml.etree.ElementTree as ET
import networkx as nx
import numpy as np

from processmining.case import Case
from processmining.event import Event
from processmining.log import EventLog


class ProcessMap:
    def __init__(self, graph=None):
        self.graph = graph
        self.start_event = EventLog.start_symbol
        self.end_event = EventLog.end_symbol
        self._variants = None
        self._variant_probabilities = None

    def _get_variants(self):
        variants = sorted(nx.all_simple_paths(self.graph, source=self.start_event, target=self.end_event))
        traces = [Case(id=idx + 1, events=[Event(name=event_name) for event_name in var[1:-1]]) for idx, var in enumerate(variants)]

        def get_num_successors(node):
            return len([edge[1] for edge in self.graph.edges() if edge[0] == node])

        probabilities = [float(np.prod([1.0 / max(1, get_num_successors(node)) for node in path])) for path in variants]
        self._variants = EventLog(cases=traces)
        self._variant_probabilities = probabilities
        return self._variants, self._variant_probabilities

    @property
    def activities(self):
        return sorted(n for n in self.graph if n != EventLog.start_symbol and n != EventLog.end_symbol)

    @property
    def variants(self):
        if self._variants is None:
            self._get_variants()
        return self._variants

    @property
    def variant_probabilities(self):
        if self._variant_probabilities is None:
            self._get_variants()
        return self._variant_probabilities

    @staticmethod
    def from_plg(file_path):
        elements = ET.parse(file_path).getroot().find("elements")

        start_event = int(elements.find("startEvent").attrib["id"])
        end_event = int(elements.find("endEvent").attrib["id"])

        id_activity = {int(task.attrib["id"]): str(task.attrib["name"]) for task in elements.findall("task")}
        id_activity[start_event] = EventLog.start_symbol
        id_activity[end_event] = EventLog.end_symbol

        activities = id_activity.keys()
        gateways = [int(gw.attrib["id"]) for gw in elements.findall("gateway")]
        gateway_followers = {gw_id: [] for gw_id in gateways}
        followers = {act_id: [] for act_id in activities}

        sequence_flows = elements.findall("sequenceFlow")
        for sf in sequence_flows:
            source = int(sf.attrib["sourceRef"])
            target = int(sf.attrib["targetRef"])
            if source in gateways:
                gateway_followers[source].append(target)

        for sf in sequence_flows:
            source = int(sf.attrib["sourceRef"])
            target = int(sf.attrib["targetRef"])
            if source in activities and target in activities:
                followers[source].append(target)
            elif source in activities and target in gateways:
                followers[source] = gateway_followers.get(target, [])

        graph = nx.DiGraph()
        graph.add_nodes_from([id_activity[activity_id] for activity_id in activities])
        for source, targets in followers.items():
            for target in targets:
                graph.add_edge(id_activity[source], id_activity[target])

        return ProcessMap(graph)
