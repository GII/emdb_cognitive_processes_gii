"""
Shared configuration of the tests of this package.

Tests that check a requirement of the e-MDB specification are tagged with the ``req`` marker::

    @pytest.mark.req("DATA-1", "DATA-3")
    def test_...():

The traceability matrix (requirement -> tests) is generated from these markers. A test that exposes a
known defect is marked ``xfail(strict=True)`` with a reason that cites the item of
``tareas_pendientes.md``.

Fixtures:

- ``ros_context``: rclpy initialized once, for tests that build nodes without spinning them.
- ``ros_graph``: an executor spinning in a background thread, with the helpers of :class:`RosGraph`
  to add nodes, call services, collect messages and wait for conditions. Run the tests with a
  ``ROS_DOMAIN_ID`` of their own if other ROS 2 programs may be running.
"""

import threading
import time

import pytest

# This file is the same in every package with requirement tests (copy it when it changes).

DEFAULT_TIMEOUT = 10.0


def pytest_configure(config):
    """Register the markers used by the requirement tests."""
    config.addinivalue_line(
        "markers",
        "req(*ids): requirements of the e-MDB specification checked by the test, e.g. 'DATA-1'",
    )


@pytest.fixture(scope="session")
def ros_context():
    """Initialize rclpy once for the tests that use ROS."""
    import rclpy

    rclpy.init()
    yield
    rclpy.shutdown()


class RosGraph:
    """
    Nodes spinning in a background executor, as in an execution node, and a client node for the test.

    The executor is the one of the execution nodes: the EventsExecutor when it is available (ROS 2
    Jazzy and later), otherwise a MultiThreadedExecutor.
    """

    def __init__(self):
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node

        try:
            from rclpy.experimental import EventsExecutor
        except ImportError:
            EventsExecutor = None
        self.executor = EventsExecutor() if EventsExecutor is not None else MultiThreadedExecutor()
        self.client_node = Node(f"test_client_{id(self)}")
        self.nodes = []
        self.add(self.client_node)
        self._clients = {}
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except Exception:  # The executor stops with an exception when it is shut down
            pass

    def add(self, node):
        """Add a node to the executor and return it."""
        self.executor.add_node(node)
        if node not in self.nodes:
            self.nodes.append(node)
        return node

    def remove(self, node, destroy=True):
        """Remove a node from the executor (and destroy it)."""
        self.executor.remove_node(node)
        if node in self.nodes:
            self.nodes.remove(node)
        if destroy:
            node.destroy_node()

    def call(self, srv_type, service_name, request=None, timeout=DEFAULT_TIMEOUT, **fields):
        """
        Call a service from the client node and return its response.

        The request is ``request``, or a new one with the given fields. Fails the test if the
        service is not available or does not answer within the timeout.
        """
        key = (srv_type, service_name)
        if key not in self._clients:
            self._clients[key] = self.client_node.create_client(srv_type, service_name)
        client = self._clients[key]
        if not client.wait_for_service(timeout_sec=timeout):
            pytest.fail(f"Service {service_name} not available after {timeout} s")
        if request is None:
            request = srv_type.Request(**fields)
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            pytest.fail(f"Service {service_name} did not answer in {timeout} s")
        return future.result()

    def subscribe(self, msg_type, topic, qos=10):
        """Collect the messages published in a topic; returns the list that receives them."""
        received = []
        self.client_node.create_subscription(msg_type, topic, received.append, qos)
        return received

    def publisher(self, msg_type, topic, qos=10):
        """A publisher of the client node."""
        return self.client_node.create_publisher(msg_type, topic, qos)

    @staticmethod
    def wait_for(condition, timeout=DEFAULT_TIMEOUT, period=0.02, message="condition"):
        """Wait until ``condition()`` is true; fails the test after the timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(period)
        pytest.fail(f"Timed out after {timeout} s waiting for {message}")

    def shutdown(self):
        self.executor.shutdown(timeout_sec=1.0)
        self._thread.join(timeout=2.0)
        for node in list(self.nodes):
            try:
                node.destroy_node()
            except Exception:
                pass
        self.nodes.clear()


@pytest.fixture
def ros_graph(ros_context):
    """A :class:`RosGraph` that is shut down, with all its nodes destroyed, at the end of the test."""
    graph = RosGraph()
    yield graph
    graph.shutdown()
