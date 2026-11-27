"""
Shared configuration of the tests of this package.

Tests that check a requirement of the e-MDB specification are tagged with the ``req`` marker::

    @pytest.mark.req("DATA-1", "DATA-3")
    def test_...():

The traceability matrix (requirement -> tests) is generated from these markers. A test that exposes a
known defect is marked ``xfail(strict=True)`` with a reason that cites the item of
``tareas_pendientes.md``.
"""

import pytest


def pytest_configure(config):
    """Register the markers used by the requirement tests."""
    config.addinivalue_line(
        "markers",
        "req(*ids): requirements of the e-MDB specification checked by the test, e.g. 'DATA-1'",
    )


@pytest.fixture(scope="session")
def ros_context():
    """Initialize rclpy once for the tests that build ROS nodes without spinning them."""
    import rclpy

    rclpy.init()
    yield
    rclpy.shutdown()
