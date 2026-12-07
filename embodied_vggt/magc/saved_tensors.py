"""Autograd tensor storage."""

from dataclasses import dataclass
import weakref

import torch


@dataclass
class _SavedTensor:
    device: torch.device
    value: torch.Tensor
    owner: object = None


class save_replay_on_cpu(torch.autograd.graph.saved_tensors_hooks):
    def __init__(self, resident_parameters=(), *, snapshots=()):
        self._resident = {
            (p.device, p.untyped_storage().data_ptr()) for p in resident_parameters
            if p.is_cuda and not p.requires_grad and p.layout == torch.strided
        }
        # These runtime weights remain live and read-only for the entire backward pass.
        self._snapshots = {
            (t.device, t.untyped_storage().data_ptr()) for t in snapshots
            if t.is_cuda and t.layout == torch.strided
        }
        self._views = weakref.WeakValueDictionary()
        super().__init__(self._pack, self._unpack)

    def _pack(self, tensor):
        if tensor.is_cuda and tensor.layout == torch.strided:
            key = (tensor.device, tensor.untyped_storage().data_ptr())
            if key in self._snapshots or (not tensor.requires_grad and key in self._resident):
                return _SavedTensor(tensor.device, tensor.detach())
        owner = tensor
        while owner._base is not None:
            owner = owner._base
        key = None
        if tensor.layout == torch.strided:
            try:
                key = (id(owner), tensor._version, tensor.device, tensor.dtype,
                       tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(),
                       tensor.is_conj(), tensor.is_neg())
            except RuntimeError:
                pass
        if key is not None:
            saved = self._views.get(key)
            if saved is not None and saved.owner() is owner:
                return saved
        saved = _SavedTensor(tensor.device, tensor.detach().cpu(), weakref.ref(owner))
        if key is not None:
            self._views[key] = saved
        return saved

    @staticmethod
    def _unpack(saved):
        return saved.value.to(saved.device)
