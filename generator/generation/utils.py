import itertools
from collections.abc import Iterable
import numpy as np
from tqdm import tqdm

from generator.generation.anomaly import AttributeAnomaly
from generator.generation.attribute_generator import CategoricalAttributeGenerator
from generator.generation.event_log_generator import EventLogGenerator
from generator.generation.example_values import company_names, countries, user_names, week_days, working_days
from generator.generation.model import ProcessMap


def generate_for_process_model(
    process_model,
    size=5000,
    anomalies=None,
    anomaly_p=0.3,
    num_attr=0,
    activity_dependency_ps=0.25,
    attribute_dependency_ps=0.75,
    p_var=5,
    seed=0,
    postfix=None,
    output_dir=None,
):
    if not isinstance(anomaly_p, Iterable):
        anomaly_p = [anomaly_p]
    if not isinstance(num_attr, Iterable):
        num_attr = [num_attr]
    if not isinstance(activity_dependency_ps, Iterable):
        activity_dependency_ps = [activity_dependency_ps]
    if not isinstance(attribute_dependency_ps, Iterable):
        attribute_dependency_ps = [attribute_dependency_ps]
    if not isinstance(p_var, Iterable):
        p_var = [p_var]

    process_map = ProcessMap.from_plg(process_model)
    cat_attributes = [
        CategoricalAttributeGenerator(name="user", values=user_names, min_group=1, max_group=5),
        CategoricalAttributeGenerator(name="day", values=working_days, domain=week_days, min_group=2, max_group=5),
        CategoricalAttributeGenerator(name="country", values=countries, min_group=1, max_group=5),
        CategoricalAttributeGenerator(name="company", values=company_names, min_group=1, max_group=5),
    ]

    anomalies = [] if anomalies is None else anomalies
    parameters = list(
        itertools.product(anomaly_p, num_attr, activity_dependency_ps, attribute_dependency_ps, p_var)
    )

    np.random.seed(seed)
    seeds = np.random.randint(0, 10000, size=len(parameters))

    for idx, (run_seed, params) in tqdm(enumerate(zip(seeds, parameters), start=1), desc=str(process_model), total=len(seeds)):
        anom_p, attr_count, act_dep_p, attr_dep_p, prob_var = params
        active_anomalies = anomalies if attr_count > 0 else [a for a in anomalies if not isinstance(a, AttributeAnomaly)]

        generator = EventLogGenerator(process_map, event_attributes=cat_attributes[:attr_count])
        event_log = generator.generate(
            size=size,
            anomalies=active_anomalies,
            anomaly_p=anom_p,
            activity_dependency_p=act_dep_p,
            attribute_dependency_p=attr_dep_p,
            probability_variance_max=prob_var,
            seed=run_seed,
        )
        event_log.save(process_model, postfix, anom_p, idx, output_dir=output_dir)
