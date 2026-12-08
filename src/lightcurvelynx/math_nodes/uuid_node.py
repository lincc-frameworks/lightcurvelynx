"""A node that provides a universally unique identifier (UUID). This can
be used to track a specific result across extensive post-filtering and
post-processing.
"""

import uuid

from lightcurvelynx.base_models import FunctionNode


class UUIDNode(FunctionNode):
    """A node that provides a universally unique identifier (UUID).

    This is meant to provide a stable identifier of a single sample across extensive
    filtering, partitioning, etc. that is (with a high probability) unique. It does
    NOT use the provided random number generator, so it varies per-run, per-sample.
    """

    def __init__(self, **kwargs):
        super().__init__(self._non_func, outputs=["uuid"], **kwargs)

    def compute(self, graph_state, rng_info=None, **kwargs):
        """Return a UUID for each sample.

        Parameters
        ----------
        graph_state : GraphState
            An object mapping graph parameters to their values. This object is modified
            in place as it is sampled.
        rng_info : numpy.random._generator.Generator, optional
            Not used for this node. The UUID is generated independently of any random number
            generator.
        **kwargs : dict, optional
            Additional function arguments.

        Returns
        -------
        results : any
            The result of the computation. This return value is provided so that testing
            functions can easily access the results.
        """
        if graph_state.num_samples == 1:
            results = uuid.uuid4().hex
        else:
            results = [uuid.uuid4().hex for _ in range(graph_state.num_samples)]
        self._save_results(results, graph_state)

        return results
