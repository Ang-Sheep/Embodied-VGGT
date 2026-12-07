from __future__ import annotations

from dataclasses import dataclass, field
from collections import OrderedDict
from pathlib import Path
from typing import Any
import torch
from chunk_reconstruction.utils.offload_utils import offload_payload, tensor_bytes


def _is_offloaded(value: Any) -> bool:
    return isinstance(value, dict) and "_offload_path" in value


def _materialize(value: Any) -> Any:
    if _is_offloaded(value):
        return torch.load(
            value["_offload_path"], map_location="cpu", weights_only=False, mmap=True
        )
    return value


def _cpu_clone(value: Any) -> Any:
    if torch.is_tensor(value):
        tensor = value.detach()
        return tensor.cpu() if tensor.device.type != "cpu" else tensor.clone()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    return value


@dataclass
class NativeStateCollector:
    """Collected runtime states and features."""

    layer20_pre_ttt: list[Any | None] = field(default_factory=list)
    dpt_before_20: list[dict[int, Any] | None] = field(default_factory=list)
    shared_fast_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
        field(default_factory=dict)
    )
    spill_root: str | None = None
    state_budget: int = 256 * 1024**2
    feature_budget: int = 384 * 1024**2
    _state_bytes: int = field(default=0, init=False)
    _feature_bytes: int = field(default=0, init=False)
    _feature_cache: OrderedDict = field(default_factory=OrderedDict, init=False)

    def allocate(self, block_count: int) -> None:
        self.layer20_pre_ttt = [None] * block_count
        self.dpt_before_20 = [None] * block_count
        self._state_bytes = 0
        self._feature_bytes = 0
        self._feature_cache.clear()

    def capture_pre_ttt(
        self,
        layer_index: int,
        block_index: int,
        aggregator_state: dict[str, Any],
        dpt_state: dict[int, Any],
    ) -> None:
        if layer_index != 20:
            return
        state = _cpu_clone(aggregator_state)
        size = tensor_bytes(state)
        if self.spill_root and self._state_bytes + size > self.state_budget:
            path = str(Path(self.spill_root) / f"{block_index:04d}.pt")
            state = offload_payload(state, path, "magc_state")
        else:
            self._state_bytes += size
        self.layer20_pre_ttt[block_index] = state
        self.dpt_before_20[block_index] = {
            int(key): value
            for key, value in dpt_state.items()
            if int(key) in (4, 11, 17)
        }

    def materialize_layer20_pre_ttt(self, block_index: int) -> dict[str, Any]:
        return _materialize(self.layer20_pre_ttt[block_index])

    def materialize_dpt_before_20(self, block_index: int) -> dict[int, torch.Tensor]:
        if block_index in self._feature_cache:
            self._feature_cache.move_to_end(block_index)
            return self._feature_cache[block_index]
        refs = self.dpt_before_20[block_index]
        size = sum(
            Path(value["_offload_path"]).stat().st_size
            if _is_offloaded(value) else tensor_bytes(value)
            for value in refs.values()
        )
        while self._feature_cache and self._feature_bytes + size > self.feature_budget:
            _, old = self._feature_cache.popitem(last=False)
            self._feature_bytes -= tensor_bytes(old)
        features = {key: _materialize(value) for key, value in refs.items()}
        size = tensor_bytes(features)
        if size <= self.feature_budget:
            self._feature_cache[block_index] = features
            self._feature_bytes += size
        return features

    def capture_shared_weights(
        self,
        layer_index: int,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        if layer_index in (20, 23):
            self.shared_fast_weights[layer_index] = tuple(
                weight.detach().to("cpu").clone() for weight in weights
            )

    def validate(self, block_count: int) -> None:
        if len(self.layer20_pre_ttt) != block_count or any(
            value is None for value in self.layer20_pre_ttt
        ):
            raise RuntimeError(
                "MAGC did not capture a pre-TTT layer-20 state for every normal block"
            )
        if len(self.dpt_before_20) != block_count or any(
            value is None or set(value) != {4, 11, 17} for value in self.dpt_before_20
        ):
            raise RuntimeError(
                "MAGC did not capture frozen DPT features at layers 4, 11, and 17"
            )
        if set(self.shared_fast_weights) != {20, 23}:
            raise RuntimeError(
                "MAGC requires shared native fast weights for layers 20 and 23"
            )
