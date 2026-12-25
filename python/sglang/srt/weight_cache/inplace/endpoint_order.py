# SPDX-License-Identifier: Apache-2.0
"""Bounded endpoint rotation inside the existing pinned native submission."""

from mooncake.reshard.transfer_engine.executor import MooncakeTransferEngineExecutor


class BalancedEndpointExecutor(MooncakeTransferEngineExecutor):
    def configure(
        self, *, rank, target_attention_tp, local_endpoint, endpoints, phase_barrier
    ):
        if self.pending_transfer_ids():
            raise RuntimeError(
                "cannot change endpoint policy with pending native transfers"
            )
        size = len(endpoints)
        if not size or target_attention_tp <= 0 or size % target_attention_tp:
            raise ValueError("invalid endpoint rotation topology")
        if (
            len(set(endpoints)) != size
            or not 0 <= rank < size
            or endpoints[rank] != local_endpoint
            or not callable(phase_barrier)
        ):
            raise ValueError(
                "phased transfer requires unique rank-ordered endpoints and a barrier"
            )
        self.endpoints, self.phase_barrier = tuple(endpoints), phase_barrier
        self.rank, self.target_attention_tp, self.local_endpoint = (
            rank,
            target_attention_tp,
            local_endpoint,
        )
        self.profiles = []

    def _execute_batches(self, batches, direction, *, max_inflight_batches, submission):
        if max_inflight_batches != 1:
            raise ValueError(
                "endpoint candidate requires original max_inflight_batches=1"
            )
        # Grouping preserves the original batch order within each endpoint.
        groups = {}
        seen = set()
        operations = nbytes = 0
        for batch in batches:
            if id(batch) in seen:
                raise ValueError("endpoint scheduler requires unique batch objects")
            seen.add(id(batch))
            operations += batch.operation_count
            nbytes += batch.nbytes
            if len(seen) > 128 or operations > 131072:
                raise ValueError(
                    "endpoint scheduling metadata exceeds 128 batches / 131072 operations"
                )
            if batch.endpoint not in self.endpoints:
                raise ValueError("batch endpoint absent from the worker group")
            groups.setdefault(batch.endpoint, []).append(batch)

        size = len(self.endpoints)
        use_xor = size & (size - 1) == 0
        receipts = []
        for phase in range(size):
            peer = self.rank ^ phase if use_xor else (self.rank + phase) % size
            receipts.extend(
                super()._execute_batches(
                    iter(groups.get(self.endpoints[peer], ())),
                    direction,
                    max_inflight_batches=max_inflight_batches,
                    submission=submission,
                )
            )
            # Ranks with no work in this phase still join the same barrier.
            self.phase_barrier()
        self.profiles.append(
            dict(
                rank=self.rank,
                batches=len(seen),
                physical_operations=operations,
                nbytes=nbytes,
            )
        )
        return tuple(receipts)


def make_executor(
    engine, *, rank, target_attention_tp, local_endpoint, endpoints, phase_barrier
):
    """Configure rank-ordered transfers on the reader's native executor."""
    executor = BalancedEndpointExecutor(engine)
    executor.configure(
        rank=rank,
        target_attention_tp=target_attention_tp,
        local_endpoint=local_endpoint,
        endpoints=endpoints,
        phase_barrier=phase_barrier,
    )
    return executor
