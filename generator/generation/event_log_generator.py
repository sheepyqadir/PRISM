import itertools
import uuid
import networkx as nx
import numpy as np
from tqdm import tqdm

from generator.generation.anomaly import NoneAnomaly
from generator.generation.attribute_generator import AttributeGenerator
from generator.generation.model import ProcessMap
from processmining.log import EventLog


class EventLogGenerator:
    def __init__(self, process_map=None, event_attributes=None):
        self.process_map = None
        self.likelihood_graph = None
        self.event_attributes = self._check_attributes(event_attributes)

        if process_map is not None:
            if isinstance(process_map, str):
                self.process_map = ProcessMap.from_plg(process_map)
            elif isinstance(process_map, ProcessMap):
                self.process_map = process_map
            else:
                raise TypeError("Only String and ProcessMap are supported.")

    @staticmethod
    def _check_attributes(attributes):
        if isinstance(attributes, list):
            if not all(isinstance(attr, AttributeGenerator) for attr in attributes):
                raise TypeError("Not all attributes are of class AttributeGenerator.")
            return attributes
        return []

    def build_likelihood_graph(
        self,
        activity_dependency_p=0.0,
        attribute_dependency_p=0.0,
        probability_variance_max=None,
        seed=None,
    ):
        def add_attribute_dependency_between(source, target, dep_prob):
            attribute_values = []
            attribute_min_groups = []
            attribute_max_groups = []

            for attribute in self.event_attributes:
                attribute_min_groups.append(attribute.min_group)
                attribute_max_groups.append(attribute.max_group)
                num_values = np.random.randint(attribute.min_group, attribute.max_group + 1)
                values = np.random.choice(attribute.values, num_values, replace=False)
                attribute_values.append(values)

            combinations = np.array(list(itertools.product(*attribute_values)))
            if np.random.uniform(0, 1) >= dep_prob:
                random_indices = range(len(combinations))
            else:
                random_indices = np.random.choice(
                    range(len(combinations)),
                    np.random.randint(np.max(attribute_min_groups), np.max(attribute_max_groups)),
                )

            path_nodes = {source: source, target: target}
            names = [attr.name for attr in self.event_attributes]
            for attr_combo in combinations[random_indices]:
                path = [source, *attr_combo, target]
                for idx, (src_node, dst_node) in enumerate(zip(path[:-1], path[1:])):
                    if src_node not in path_nodes:
                        path_nodes[src_node] = uuid.uuid1()
                        self.likelihood_graph.add_node(path_nodes[src_node], name=names[idx - 1], value=src_node)
                    if dst_node not in path_nodes:
                        path_nodes[dst_node] = uuid.uuid1()
                        self.likelihood_graph.add_node(path_nodes[dst_node], name=names[idx], value=dst_node)
                    self.likelihood_graph.add_edge(path_nodes[src_node], path_nodes[dst_node])

        def add_activity_dependency_to(graph, source):
            source_value = self.likelihood_graph.nodes[source]["value"]
            if source_value == EventLog.end_symbol:
                return

            targets = []
            for target in graph.successors(source_value):
                if target not in nodes:
                    nodes[target] = []

                split_activity = np.random.uniform(0, 1) <= activity_dependency_p
                if (split_activity or not nodes[target]) and target != EventLog.end_symbol:
                    identifier = uuid.uuid1()
                    nodes[target].append(identifier)
                    self.likelihood_graph.add_node(identifier, value=target, name="name")
                    targets.append(identifier)
                else:
                    targets.append(np.random.choice(nodes[target]))

            for target in targets:
                if source_value != EventLog.start_symbol:
                    if source not in edges:
                        edges[source] = []
                    if target not in edges[source]:
                        if self.event_attributes:
                            add_attribute_dependency_between(source, target, attribute_dependency_p)
                        else:
                            self.likelihood_graph.add_edge(source, target)
                        edges[source].append(target)
                else:
                    self.likelihood_graph.add_edge(source, target)

                add_activity_dependency_to(graph, target)

        if seed is not None:
            np.random.seed(seed)

        self.likelihood_graph = nx.DiGraph()
        nodes = {}
        edges = {}
        for node in self.process_map.graph:
            if node in (EventLog.start_symbol, EventLog.end_symbol):
                self.likelihood_graph.add_node(node, value=node, name="name")
                nodes[node] = [node]

        add_activity_dependency_to(self.process_map.graph, EventLog.start_symbol)

        for node in self.likelihood_graph:
            if node == EventLog.end_symbol:
                continue
            successors = list(self.likelihood_graph.successors(node))
            if probability_variance_max is not None:
                variance = np.random.random() * np.abs(probability_variance_max) + 0.0001
                probabilities = np.abs(np.random.normal(0, variance, len(successors)))
                probabilities /= np.sum(probabilities)
            else:
                probabilities = np.ones(len(successors)) / len(successors)

            for successor, probability in zip(successors, probabilities):
                self.likelihood_graph.nodes[successor]["probability"] = probability
                self.likelihood_graph.edges[node, successor]["probability"] = np.round(probability, 2)

        return self.likelihood_graph

    def generate(
        self,
        size,
        anomalies=None,
        anomaly_p=0.3,
        anomaly_type_p=None,
        activity_dependency_p=0.5,
        attribute_dependency_p=0.5,
        probability_variance_max=None,
        seed=None,
        show_progress=True,
        likelihood_graph=None,
    ):
        def random_walk(graph):
            node = EventLog.start_symbol
            path = []
            while node != EventLog.end_symbol:
                if node != EventLog.start_symbol:
                    path.append(node)
                successors = list(graph.successors(node))
                probs = np.array([graph.edges[node, succ]["probability"] for succ in successors], dtype=np.float64)
                if np.sum(probs) != 0:
                    probs /= np.sum(probs)
                node = np.random.choice(successors, p=probs)
            return path

        if seed is not None:
            np.random.seed(seed)

        if likelihood_graph is not None:
            self.likelihood_graph = likelihood_graph
        else:
            self.build_likelihood_graph(
                activity_dependency_p=activity_dependency_p,
                attribute_dependency_p=attribute_dependency_p,
                probability_variance_max=probability_variance_max,
                seed=seed,
            )

        anomalies = [] if anomalies is None else anomalies
        activities = sorted(
            {
                self.likelihood_graph.nodes[node]["value"]
                for node in self.likelihood_graph
                if self.likelihood_graph.nodes[node]["name"] == "name"
                and self.likelihood_graph.nodes[node]["value"] not in (EventLog.start_symbol, EventLog.end_symbol)
            }
        )
        none_anomaly = NoneAnomaly()
        none_anomaly.activities = activities
        none_anomaly.graph = self.likelihood_graph
        none_anomaly.attributes = self.event_attributes
        for anomaly in anomalies:
            anomaly.activities = activities
            anomaly.graph = self.likelihood_graph
            anomaly.attributes = self.event_attributes

        trace_iter = tqdm(range(size), desc="Generate event log") if show_progress else range(size)
        cases = []
        for case_id, path in enumerate([random_walk(self.likelihood_graph) for _ in trace_iter], start=1):
            if anomalies and np.random.uniform(0, 1) <= anomaly_p:
                anomaly = np.random.choice(anomalies, p=anomaly_type_p)
            else:
                anomaly = none_anomaly
            case = anomaly.apply_to_path(path)
            case.id = case_id
            cases.append(case)

        event_log = EventLog(cases=cases)
        event_log.attributes["generation_parameters"] = {
            "size": size,
            "attributes": [attr.json for attr in self.event_attributes],
            "anomalies": [attr.json for attr in anomalies],
            "anomaly_p": anomaly_p,
            "anomaly_type_p": anomaly_type_p,
            "activity_dependency_p": activity_dependency_p,
            "attribute_dependency_p": attribute_dependency_p,
            "probability_variance_max": probability_variance_max,
            "seed": int(seed) if seed is not None else None,
        }
        return event_log
