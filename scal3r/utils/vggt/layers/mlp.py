# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/mlp.py

import torch
from torch import Tensor, nn
from torch.nn.modules import module as module_hooks
from torch.utils.checkpoint import checkpoint
from typing import Callable, Optional


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        if self.training or not x.is_cuda or not x.is_contiguous() or not x.numel() or type(self.act) is not nn.GELU:
            return self._project(x)
        rows = x.numel() // x.shape[-1]
        # Bound the hidden activation retained by each projection.
        tile = max(1, (96 * 1024**2) // (self.fc1.out_features * x.element_size()))
        if rows <= tile:
            return self._project(x)
        flat = x.view(rows, x.shape[-1])
        chunks = flat.split(tile)
        if self._can_project_into(x):
            out = x.new_empty((rows, self.fc2.out_features))
            for chunk, target in zip(chunks, out.split(tile)):
                hidden = self.fc1(chunk)
                torch.ops.aten.gelu_(hidden, approximate=self.act.approximate)
                if self.fc2.bias is None:
                    torch.mm(hidden, self.fc2.weight.T, out=target)
                else:
                    torch.addmm(self.fc2.bias, hidden, self.fc2.weight.T, out=target)
                del hidden
            return out.view(*x.shape[:-1], self.fc2.out_features)
        if torch.is_grad_enabled():
            if any(p.requires_grad for p in self.parameters()):
                return self._project(x)
            pieces = [checkpoint(self._project, c, use_reentrant=False, preserve_rng_state=False)
                      for c in chunks]
            out = torch.cat(pieces)
        else:
            first = self._project(chunks[0])
            out = first.new_empty((rows, first.size(-1)))
            out[:len(first)].copy_(first)
            del first
            for i, chunk in enumerate(chunks[1:], start=1):
                out.narrow(0, i * tile, len(chunk)).copy_(self._project(chunk))
        return out.view(*x.shape[:-1], self.fc2.out_features)

    def _can_project_into(self, x):
        # Use module calls when autocast, hooks or a custom projection is active.
        if torch.is_grad_enabled() or torch.is_autocast_enabled("cuda") or x.dtype != torch.float32:
            return False
        if type(self.fc1) is not nn.Linear or type(self.fc2) is not nn.Linear:
            return False
        if type(self.drop) is not nn.Dropout or self.drop.training:
            return False
        if module_hooks._global_forward_hooks or module_hooks._global_forward_pre_hooks:
            return False
        return not any(m._forward_hooks or m._forward_pre_hooks or "forward" in m.__dict__
                       for m in (self.fc1, self.act, self.drop, self.fc2))

    def _project(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CamMlp(nn.Module):
    def __init__(
        self,
        in_features: int = 9,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, hidden_features, bias=bias)
        self.drop = nn.Dropout(drop)
        self.fc3 = nn.Linear(hidden_features, out_features, bias=bias)
        # Initialize these weights, # ? why not zero init?
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
        nn.init.xavier_normal(self.fc1.weight)
        nn.init.xavier_normal(self.fc2.weight)
        nn.init.zeros_(self.fc3.weight)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc3(x)
        x = self.drop(x)
        return x
