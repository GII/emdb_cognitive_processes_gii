"""
Requirement tests of the deliberative operation (specification section 3.9), with real nodes spinning in a
graph: UM-3.

A real ``UtilityModel`` node owns a real ``Deliberation`` process, which runs in its own thread and executor
as in operation. A deliberation cycle is started through the ``execute`` service of the utility model, from
the client node of the graph. In each step the process generates candidate actions, asks a real world
model node for their outcome through its ``predict`` service, evaluates the predicted states with the
utility model, selects an action and sends it to the robot.

What is out of the scope of the tests is replaced by doubles:

- The LTM (``LTMDouble``): it answers ``get_node`` with the nodes of the graph and ``set_changes_topic``.
- The world (``WorldDouble``): a 1-D world, x' = x + a - 0.5 + DRIFT, that publishes x as the reading of a
  sensor and executes the actions of the ``executed_action_service``. Its dynamics differ from those of
  the world model by DRIFT, so the predicted states can be told apart from the real ones.
- The learner of the utility model (``TargetLearner``): a hand-coded utility, -|x - TARGET|, instead of the
  constant utility of the base class.

The sensor is a real perception node, and the world model is a hand-coded ``WorldModel`` subclass.
"""

import itertools
from collections import Counter

import numpy as np
import pytest
import yaml
from rclpy.node import Node
from std_msgs.msg import Float32

from cognitive_node_interfaces.srv import Action, Execute
from core.container import Container
from core_interfaces.msg import Container as ContainerMsg
from core_interfaces.srv import GetNodeFromLTM, SetChangesTopic

from cognitive_nodes.deliberative_model import Learner
from cognitive_nodes.episode import Episode, container_msg_to_episode
from cognitive_nodes.perception import DiscreteEventSimulatorPerception
from cognitive_nodes.utility_model import UtilityModel
from cognitive_nodes.world_model import WorldModel

SEED = 7
TARGET = 0.8
DRIFT = 0.03
START = 0.3
CANDIDATES = 5
ACTION_LABEL = "arm:a"
_ids = itertools.count()


# ---------------------------------------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------------------------------------


class LTMDouble(Node):
    """Double of the LTM: answers get_node with a fixed dump of the nodes of the graph."""

    def __init__(self, ltm_id, nodes):
        super().__init__(f"{ltm_id}_double")
        dump = {node_type: {} for node_type in ("Perception", "WorldModel", "UtilityModel", "Goal", "Drive",
                                                "CNode", "PNode", "Policy", "RobotPurpose")}
        for name, node_type in nodes:
            dump[node_type][name] = {"activation": 0.0, "activation_timestamp": 0, "neighbors": []}
        self.dump = yaml.dump(dump)
        self.get_node = self.create_service(GetNodeFromLTM, f"{ltm_id}/get_node", self.get_node_callback)
        self.changes = self.create_service(SetChangesTopic, f"{ltm_id}/set_changes_topic",
                                           self.changes_callback)

    def get_node_callback(self, request, response):
        response.data = self.dump
        return response

    def changes_callback(self, request, response):
        response.changes_topic = request.changes_topic
        return response


def world_dynamics(x, a):
    return float(np.clip(x + a - 0.5 + DRIFT, 0.0, 1.0))


class WorldDouble(Node):
    """
    Double of the robot and its world: publishes x every 20 ms and executes the actions it receives.
    The new state is published right after an action, as the simulators do.
    """

    def __init__(self, topic, service, start=START):
        super().__init__(f"world_double_{next(_ids)}")
        self.x = start
        self.states = [start]
        self.actions = []
        self.publisher = self.create_publisher(Float32, topic, 10)
        self.timer = self.create_timer(0.02, self.publish_state)
        self.service = self.create_service(Action, service, self.execute_action)

    def publish_state(self):
        self.publisher.publish(Float32(data=float(self.x)))

    def execute_action(self, request, response):
        action = Container.from_msg(request.action)
        assert action.feature_labels == [ACTION_LABEL]
        a = float(action.read().values[-1, 0])
        self.actions.append(a)
        self.x = world_dynamics(self.x, a)
        self.states.append(self.x)
        self.publish_state()
        response.success = True
        return response


class AdditiveWorldModel(WorldModel):
    """Hand-coded world model: x' = x + a - 0.5. It records every prediction it is asked for."""

    def __init__(self, **params):
        super().__init__(**params)
        self.calls = []  # (old perception, action, predicted perception), one row per candidate

    def predict(self, input_episodes):
        old = input_episodes.old_perception
        x = old.read().values
        a = input_episodes.action.read().values
        predicted = np.clip(x + a - 0.5, 0.0, 1.0)
        perception = Container("perception", len(predicted), "perception", labels=old.feature_labels)
        perception.push(predicted, timestamps=old.read().coords["timestamp"].values)
        self.calls.append((x.copy(), a.copy(), predicted.copy()))
        return Episode(perception=perception)


class TargetLearner(Learner):
    """Hand-coded utility: the closer the state to TARGET, the higher. It records what it evaluates."""

    def __init__(self, node, buffer):
        super().__init__(node, buffer)
        self.configured = True
        self.calls = []  # (evaluated states, utilities)

    def train(self, *args, **kwargs):
        pass

    def call(self, x):
        utilities = -np.abs(x[:, 0] - TARGET)
        self.calls.append((x.copy(), utilities.copy()))
        return utilities


def record_selections(deliberation):
    """Wrap select_action of the process to record what it chooses from: (candidates, utilities, selected)."""
    selections = []
    select_action = deliberation.select_action

    def recording(candidate_actions, predicted_perceptions, expected_utilities):
        candidates = candidate_actions.read().values.copy()
        selected = select_action(candidate_actions, predicted_perceptions, expected_utilities)
        selections.append((candidates, np.asarray(expected_utilities, dtype=float).copy(),
                           selected.read().values[-1].copy()))
        return selected

    deliberation.select_action = recording
    return selections


@pytest.fixture
def deliberative_graph(ros_graph):
    """
    Build the graph of a deliberative skill and return a factory: ``build(**utility_model_params)`` returns
    a namespace with the nodes. The deliberation process of each utility model is stopped at the end.
    """
    built = []

    def build(iterations=3, **params):
        n = next(_ids)
        ltm, sensor, wm, um = f"ltm_um3_{n}", f"x_sensor_{n}", f"wm_um3_{n}", f"um_um3_{n}"
        control = {
            "control_topic": f"test_deliberation/g{n}/control",
            "control_msg": "cognitive_processes_interfaces.msg.ControlMsg",
            "episodes_topic": f"test_deliberation/g{n}/episodes",
            "episodes_msg": "core_interfaces.msg.Container",
            "executed_action_service": f"test_deliberation/g{n}/execute_action",
            "executed_action_msg": "cognitive_node_interfaces.srv.Action",
        }
        ros_graph.add(LTMDouble(ltm, [(sensor, "Perception"), (wm, "WorldModel"), (um, "UtilityModel")]))
        world = ros_graph.add(WorldDouble(f"test_deliberation/g{n}/x", control["executed_action_service"]))
        ros_graph.add(DiscreteEventSimulatorPerception(name=sensor, default_msg="std_msgs.msg.Float32",
                                                       default_topic=f"test_deliberation/g{n}/x"))
        world_model = ros_graph.add(AdditiveWorldModel(name=wm))
        episodes = ros_graph.subscribe(ContainerMsg, control["episodes_topic"])
        settings = dict(max_iterations=iterations, candidate_actions=CANDIDATES, ltm_id=ltm, random_seed=SEED,
                        Control=control, globals={"actuation_config": {"arm": ["a"]}})
        settings.update(params)
        utility_model = UtilityModel(name=um, **settings)
        built.append(utility_model)
        utility_model.learner = TargetLearner(utility_model, utility_model.episodic_buffer)
        ros_graph.add(utility_model)
        deliberation = utility_model.deliberation
        ros_graph.wait_for(deliberation.ready.is_set, timeout=20.0, message="the setup of the deliberation")
        return type("DeliberativeGraph", (), dict(
            world=world, world_model=world_model, utility_model=utility_model, deliberation=deliberation,
            episodes=episodes, selections=record_selections(deliberation), sensor=sensor))

    yield build
    for utility_model in built:
        utility_model.deliberation_executor.shutdown(timeout_sec=1.0)
        utility_model.deliberation.destroy_node()


def deliberate(graph, ros_graph):
    """Run a deliberation cycle through the execute service of the utility model."""
    return ros_graph.call(Execute, f"utility_model/{graph.utility_model.name}/execute", timeout=30.0)


# ---------------------------------------------------------------------------------------------------------
# UM-3: in deliberative operation, candidate actions are generated; the world model predicts their
# outcome; the utility model evaluates the predicted states; an action is selected by maximum utility or by
# a softmax rule over utilities. Conformance: one step ahead, softmax by default, maximum as an option.
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.req("UM-3")
def test_candidate_actions_are_generated_for_the_current_state(deliberative_graph, ros_graph):
    graph = deliberative_graph(iterations=3, softmax_selection=False)

    deliberate(graph, ros_graph)

    assert len(graph.world_model.calls) == 3  # one prediction request per step
    for old, actions, _ in graph.world_model.calls:
        assert old.shape == actions.shape == (CANDIDATES, 1)
        assert np.all(old == old[0])  # every candidate starts from the current state
        assert np.all((actions >= 0.0) & (actions <= 1.0))
        # Latin hypercube sampling: one candidate in each fifth of the action range
        assert sorted(np.floor(actions[:, 0] * CANDIDATES).astype(int).tolist()) == list(range(CANDIDATES))


@pytest.mark.req("UM-3")
def test_world_model_predicts_the_outcome_of_the_candidates_and_the_utility_model_evaluates_it(
        deliberative_graph, ros_graph):
    graph = deliberative_graph(iterations=3, softmax_selection=False)

    deliberate(graph, ros_graph)

    learner_calls = graph.utility_model.learner.calls
    assert len(learner_calls) == len(graph.world_model.calls) == 3
    for (_, _, predicted), (evaluated, utilities), (_, considered, _) in zip(
            graph.world_model.calls, learner_calls, graph.selections):
        assert evaluated[:, 0].tolist() == pytest.approx(predicted[:, 0].tolist())  # the predicted states
        assert considered.tolist() == pytest.approx(utilities.tolist())  # their utilities reach the selection


@pytest.mark.req("UM-3")
def test_maximum_utility_selects_the_best_candidate_and_the_robot_executes_it(deliberative_graph, ros_graph):
    graph = deliberative_graph(iterations=3, softmax_selection=False)

    response = deliberate(graph, ros_graph)

    assert len(graph.selections) == 3
    for candidates, utilities, selected in graph.selections:
        assert selected.tolist() == pytest.approx(candidates[np.argmax(utilities)].tolist())
    selected_actions = [selected[0] for _, _, selected in graph.selections]
    assert graph.world.actions == pytest.approx(selected_actions)
    summary = container_msg_to_episode(response.episode)
    assert response.policy == graph.utility_model.name
    assert summary.action.read().values.reshape(-1).tolist() == pytest.approx(selected_actions[-1:])
    assert summary.action.feature_labels == [ACTION_LABEL]


@pytest.mark.req("UM-3")
def test_each_step_looks_one_step_ahead_from_the_perceived_state(deliberative_graph, ros_graph):
    graph = deliberative_graph(iterations=3, softmax_selection=False)

    deliberate(graph, ros_graph)

    calls = graph.world_model.calls
    for (_, _, predicted), (next_old, _, _), (_, utilities, _) in zip(calls, calls[1:], graph.selections):
        predicted_next = predicted[np.argmax(utilities), 0]
        # The next step starts from the state that the robot perceives after acting, not from a predicted one
        assert next_old[0, 0] != pytest.approx(predicted_next, abs=DRIFT / 2)
        assert any(next_old[0, 0] == pytest.approx(state, abs=1e-6) for state in graph.world.states)


@pytest.mark.req("UM-3")
def test_each_step_is_an_episode_of_the_utility_model(deliberative_graph, ros_graph):
    graph = deliberative_graph(iterations=3, softmax_selection=False)

    deliberate(graph, ros_graph)

    ros_graph.wait_for(lambda: len(graph.episodes) == 3, message="the episodes of the deliberation")
    episodes = [container_msg_to_episode(msg) for msg in graph.episodes]
    assert {episode.parent_policy for episode in episodes} == {graph.utility_model.name}
    actions = [episode.action.read().values[0, 0] for episode in episodes]
    assert actions == pytest.approx(graph.world.actions)


@pytest.mark.req("UM-3")
def test_softmax_selection_is_the_default(deliberative_graph, ros_graph):
    graph = deliberative_graph(iterations=3)

    deliberate(graph, ros_graph)

    assert graph.deliberation.softmax_selection is True
    assert len(graph.world.actions) == 3
    for (candidates, _, selected), executed in zip(graph.selections, graph.world.actions):
        assert any(selected[0] == pytest.approx(candidate) for candidate in candidates[:, 0])
        assert executed == pytest.approx(selected[0])


def selection_frequencies(deliberation, utilities, draws):
    """Select ``draws`` times among candidates 0, 1, 2... with the given utilities; frequency of each one."""
    n = len(utilities)
    candidates = Container("candidates", n, "action", labels=[ACTION_LABEL])
    candidates.push(np.arange(n, dtype=float).reshape(-1, 1), timestamps=np.zeros(n))
    predicted = Episode(perception=Container("perception", n, "perception", labels=["x"]))
    predicted.perception.push(np.zeros((n, 1)), timestamps=np.zeros(n))
    counts = Counter()
    for _ in range(draws):
        selected = deliberation.select_action(candidates, predicted, utilities)
        counts[int(selected.read().values[-1, 0])] += 1
    return np.array([counts[i] / draws for i in range(n)])


@pytest.mark.req("UM-3")
def test_softmax_selects_each_candidate_with_its_softmax_probability(deliberative_graph):
    graph = deliberative_graph()
    utilities = [0.0, 1.0, 2.0]

    frequencies = selection_frequencies(graph.deliberation, utilities, draws=2000)

    probabilities = np.exp(utilities) / np.sum(np.exp(utilities))  # temperature 1 by default
    assert frequencies == pytest.approx(probabilities, abs=0.04)


@pytest.mark.req("UM-3")
def test_softmax_temperature_moves_the_selection_between_maximum_and_uniform(deliberative_graph):
    cold = deliberative_graph(softmax_temperature=0.02)
    hot = deliberative_graph(softmax_temperature=100.0)
    utilities = [0.0, 0.5, 1.0]

    cold_frequencies = selection_frequencies(cold.deliberation, utilities, draws=500)
    hot_frequencies = selection_frequencies(hot.deliberation, utilities, draws=1500)

    assert cold_frequencies.tolist() == [0.0, 0.0, 1.0]
    assert hot_frequencies == pytest.approx([1 / 3] * 3, abs=0.05)
