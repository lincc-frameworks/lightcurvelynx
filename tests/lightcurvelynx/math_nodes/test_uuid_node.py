import numpy as np

from lightcurvelynx.math_nodes.uuid_node import UUIDNode


def test_uuid_node():
    """Test that the UUIDNode generates unique identifiers correctly."""
    uuid_node = UUIDNode(node_label="uuid")
    state = uuid_node.sample_parameters(num_samples=1000)

    assert state.num_samples == 1000
    assert len(np.unique(state["uuid"]["uuid"])) == 1000
    assert all(isinstance(val, str) for val in state["uuid"]["uuid"])

    # If we use the same random number generator, we do NOT get the same UUIDs.
    state1 = uuid_node.sample_parameters(num_samples=5, rng_info=np.random.default_rng(5))
    state2 = uuid_node.sample_parameters(num_samples=5, rng_info=np.random.default_rng(5))
    assert not any(val in state1["uuid"]["uuid"] for val in state2["uuid"]["uuid"])

    # We can also generate a single value as a string (instead of an array of strings).
    state_single = uuid_node.sample_parameters(num_samples=1)
    assert state_single.num_samples == 1
    assert isinstance(state_single["uuid"]["uuid"], str)
