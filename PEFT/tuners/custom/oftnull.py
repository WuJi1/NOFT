from __future__ import annotations

import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from ...utils import COMMON_LAYERS_PATTERN, PeftConfig, PeftType, _get_submodules
from ...utils.llava_peft_scope import should_skip_peft_path


@dataclass
class OFTNullConfig(PeftConfig):
    r: int = field(default=8)
    oft_null_block_size: int = field(default=0)
    module_dropout: float = field(default=0.0)
    target_modules: Optional[Union[List[str], str]] = field(default=None)
    fan_in_fan_out: bool = field(default=False)
    bias: str = field(default="none")
    exclude_modules: Optional[Union[List[str], str]] = field(default=None)
    init_weights: bool = field(default=True)
    layers_to_transform: Optional[Union[List[int], int]] = field(default=None)
    layers_pattern: Optional[Union[List[str], str]] = field(default=None)
    coft_null: bool = field(default=False)
    eps: float = field(default=6e-5)
    block_share: bool = field(default=False)
    null_space_path: str = field(default="")
    task_index: int = field(default=0)
    null_thres: float = field(default=0.9)
    null_space_device: str = field(default="cuda")
    max_null_space_dim: int = field(default=0)
    poet_random_permutation: bool = field(default=False)

    def __post_init__(self):
        self.peft_type = PeftType.OFT_NULL
        if self.layers_pattern and self.layers_to_transform is None:
            raise ValueError("When `layers_pattern` is specified, `layers_to_transform` must also be specified.")
        if self.r == 0 and self.oft_null_block_size == 0:
            raise ValueError("Either `r` or `oft_null_block_size` must be non-zero.")
        if not (self.r != 0) ^ (self.oft_null_block_size != 0):
            raise ValueError("Specify exactly one of `r` or `oft_null_block_size`.")
        if self.bias not in ("none", "all", "oft_only"):
            raise ValueError("OFTNull bias must be one of: 'none', 'all', 'oft_only'.")

        self.visual_covs = None
        self.visual_nums = None
        self.text_covs = None
        self.text_nums = None
        if self.null_space_path:
            visual_cov_path = os.path.join(self.null_space_path, "visual_covariance.safetensors")
            visual_num_path = os.path.join(self.null_space_path, "visual_num_samples.safetensors")
            text_cov_path = os.path.join(self.null_space_path, "text_covariance.safetensors")
            text_num_path = os.path.join(self.null_space_path, "text_num_samples.safetensors")
            if all(
                os.path.isfile(path)
                for path in (visual_cov_path, visual_num_path, text_cov_path, text_num_path)
            ):
                self.visual_covs = load_file(visual_cov_path, device="cpu")
                self.visual_nums = load_file(visual_num_path, device="cpu")
                self.text_covs = load_file(text_cov_path, device="cpu")
                self.text_nums = load_file(text_num_path, device="cpu")
            elif int(self.task_index) > 0:
                warnings.warn(
                    f"OFT-Null visual/text covariance files were not found under {self.null_space_path!r}; "
                    "applying orthogonal rotations in the full input space for this task.",
                    stacklevel=2,
                )


class MultiplicativeDropoutLayer(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if x.shape[-1] != x.shape[-2]:
            raise ValueError("OFT-Null dropout expects square block matrices.")
        d, h, _ = x.shape
        if d == 1:
            return x
        num_to_replace = int(self.p * d)
        if num_to_replace <= 0:
            return x
        mask = torch.cat(
            [
                torch.ones(num_to_replace, device=x.device, dtype=x.dtype),
                torch.zeros(d - num_to_replace, device=x.device, dtype=x.dtype),
            ]
        )[torch.randperm(d, device=x.device)].view(d, 1, 1)
        eye = torch.eye(h, device=x.device, dtype=x.dtype).repeat(d, 1, 1)
        return (1 - mask) * x + mask * eye


class OFTNullLayer:
    adapter_layer_names = ("oft_null_r",)

    def __init__(self, base_layer: nn.Module, **kwargs) -> None:
        self.base_layer = base_layer
        self.oft_null_r = nn.ParameterDict({})
        # Non-trainable integer Parameters are used instead of plain buffers so
        # PEFT's adapter-only state dict preserves the per-adapter permutations.
        self.oft_null_permutation = nn.ParameterDict({})
        self.oft_null_permutation_inverse = nn.ParameterDict({})
        self.r: Dict[str, int] = {}
        self.oft_null_block_size: Dict[str, int] = {}
        self.oft_null_dropout = nn.ModuleDict({})
        self.coft_null: Dict[str, bool] = {}
        self.eps: Dict[str, float] = {}
        self.block_share: Dict[str, bool] = {}
        self.poet_random_permutation: Dict[str, bool] = {}
        # Only the covariance solver can certify a full-dimensional intersection.
        self.full_history_space: Dict[str, bool] = {}
        self.disable_adapters = False
        self.merged = False
        self.merged_adapters: List[str] = []
        self.kwargs = kwargs

        if isinstance(base_layer, nn.Linear):
            self.in_features = base_layer.in_features
            self.out_features = base_layer.out_features
        elif isinstance(base_layer, nn.Conv2d):
            self.in_features = base_layer.in_channels
            self.out_features = base_layer.out_channels
        else:
            raise ValueError(f"Unsupported OFT-Null layer type {type(base_layer)}")

    @property
    def active_adapters(self) -> List[str]:
        active = getattr(self, "active_adapter", None)
        if active is None:
            return []
        if isinstance(active, str):
            return [active]
        return list(active)

    def get_base_layer(self) -> nn.Module:
        return self.base_layer

    def set_adapter(self, adapter_name: Union[str, List[str]]) -> None:
        self.active_adapter = adapter_name

    def enable_adapters(self, enabled: bool = True) -> None:
        self.disable_adapters = not enabled

    def _move_adapter_to_device_of_base_layer(self, adapter_name: str) -> None:
        device = self.base_layer.weight.device
        dtype = self.base_layer.weight.dtype
        parameter = self.oft_null_r[adapter_name]
        parameter.data = parameter.data.to(device=device, dtype=dtype)
        for parameters in (self.oft_null_permutation, self.oft_null_permutation_inverse):
            if adapter_name in parameters:
                parameters[adapter_name].data = parameters[adapter_name].data.to(device=device)
        dropout = self.oft_null_dropout[adapter_name]
        dropout.to(device)

    def _has_adapter(self, adapter_name: str) -> bool:
        return adapter_name in self.oft_null_r

    def update_layer(
        self,
        adapter_name: str,
        r: int,
        oft_null_block_size: int,
        module_dropout: float,
        coft_null: bool,
        eps: float,
        block_share: bool,
        init_weights: bool,
        null_space: Optional[torch.Tensor],
        poet_random_permutation: bool = False,
    ) -> None:
        self.oft_null_dropout.update(
            nn.ModuleDict(
                {
                    adapter_name: MultiplicativeDropoutLayer(module_dropout)
                    if module_dropout > 0.0
                    else nn.Identity()
                }
            )
        )

        if null_space is not None and null_space.shape[1] == 0:
            warnings.warn(
                f"Empty null space for adapter {adapter_name!r}; rotating the full input space.",
                stacklevel=2,
            )
            null_space = None
        if null_space is not None:
            null_space = null_space.detach().to(device=self.base_layer.weight.device, dtype=self.base_layer.weight.dtype)
            self.register_buffer(f"null_space_{adapter_name}", null_space, persistent=False)
            space_size = int(null_space.shape[1])
        else:
            setattr(self, f"null_space_{adapter_name}", None)
            space_size = self._ambient_in_features()

        if r == 0:
            if space_size % oft_null_block_size != 0 or oft_null_block_size > space_size:
                old = oft_null_block_size
                oft_null_block_size = self.adjust_oft_null_parameters(space_size, oft_null_block_size)
                warnings.warn(f"Adjusted oft_null_block_size from {old} to {oft_null_block_size}.", stacklevel=2)
            r = int(space_size // oft_null_block_size)
        else:
            if space_size % r != 0 or r > space_size:
                old = r
                r = self.adjust_oft_null_parameters(space_size, r)
                warnings.warn(f"Adjusted OFT-Null r from {old} to {r}.", stacklevel=2)
            oft_null_block_size = int(space_size // r)

        self.r[adapter_name] = r
        self.oft_null_block_size[adapter_name] = oft_null_block_size
        self.coft_null[adapter_name] = bool(coft_null)
        self.block_share[adapter_name] = bool(block_share)
        self.poet_random_permutation[adapter_name] = bool(poet_random_permutation)
        self.full_history_space[adapter_name] = False
        self.eps[adapter_name] = float(eps) * math.ceil(self.out_features / r) ** 2

        shape = (1 if block_share else r, oft_null_block_size, oft_null_block_size)
        self.oft_null_r[adapter_name] = nn.Parameter(torch.empty(*shape))

        permutation = (
            torch.randperm(space_size, device=self.base_layer.weight.device)
            if poet_random_permutation
            else torch.arange(space_size, device=self.base_layer.weight.device)
        )
        inverse = torch.argsort(permutation)
        self.oft_null_permutation[adapter_name] = nn.Parameter(permutation, requires_grad=False)
        self.oft_null_permutation_inverse[adapter_name] = nn.Parameter(inverse, requires_grad=False)

        self.reset_oft_null_parameters(adapter_name, init_weights)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(getattr(self, "active_adapter", adapter_name))

    def reset_oft_null_parameters(self, adapter_name: str, init_weights: bool) -> None:
        if init_weights:
            # The Cayley transform maps a zero generator to identity.
            nn.init.zeros_(self.oft_null_r[adapter_name])
        else:
            nn.init.normal_(self.oft_null_r[adapter_name], mean=0.0, std=0.1)

    def _ambient_in_features(self) -> int:
        return int(self.in_features)

    def _cayley_batch(self, data: torch.Tensor) -> torch.Tensor:
        b, r, c = data.shape
        skew = 0.5 * (data - data.transpose(1, 2))
        eye = torch.eye(r, device=data.device, dtype=data.dtype).unsqueeze(0).expand(b, r, c)
        orig_dtype = skew.dtype

        A = (eye + skew).float()
        B = (eye - skew).float()

        out = torch.linalg.solve(A, B, left=False)

        return out.to(orig_dtype)

    def _block_transform_for_adapter(self, adapter_name: str) -> torch.Tensor:
        oft_null_r = self.oft_null_r[adapter_name]
        if self.coft_null[adapter_name]:
            with torch.no_grad():
                oft_null_r.copy_(self._project_batch(oft_null_r, eps=self.eps[adapter_name]))
        return self._cayley_batch(oft_null_r)

    def _block_diagonal(self, block_mats: torch.Tensor, rank: int) -> torch.Tensor:
        if block_mats.shape[0] == 1:
            blocks = [block_mats[0] for _ in range(rank)]
        else:
            blocks = [block_mats[i] for i in range(rank)]
        return torch.block_diag(*blocks)

    def _permutation_for_adapter(
        self,
        adapter_name: str,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        permutation = self.oft_null_permutation[adapter_name].to(device=device)
        inverse = self.oft_null_permutation_inverse[adapter_name].to(device=device)
        return permutation, inverse

    @torch.no_grad()
    def set_oftnull_permutation_order(
        self,
        adapter_name: str,
        order: torch.Tensor,
    ) -> None:
        """Install the basis order satisfying ``U_ordered = U[:, order]``.

        The fast feature path stores the inverse mapping as its conjugation
        index, while ``oft_null_permutation_inverse`` is the human-facing
        concatenated block order.
        """

        if adapter_name not in self.oft_null_permutation:
            raise KeyError(f"Unknown OFT-Null adapter {adapter_name!r}.")
        target = self.oft_null_permutation[adapter_name]
        order = torch.as_tensor(order, device=target.device, dtype=torch.long).reshape(-1)
        if order.numel() != target.numel():
            raise ValueError(
                f"Permutation order has length {order.numel()}, expected {target.numel()}."
            )
        expected = torch.arange(order.numel(), device=order.device)
        if not torch.equal(torch.sort(order).values, expected):
            raise ValueError("Permutation order must contain every basis index exactly once.")
        target.copy_(torch.argsort(order))
        self.oft_null_permutation_inverse[adapter_name].copy_(order)

    def _conjugate_small_rotation(
        self,
        small_rotation: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        """Return Pi^T B Pi; the stored index vector represents Pi^T."""
        permutation, _ = self._permutation_for_adapter(
            adapter_name,
            device=small_rotation.device,
        )
        return small_rotation.index_select(0, permutation).index_select(1, permutation)

    def _apply_conjugated_blocks_to_features(
        self,
        features: torch.Tensor,
        block_rotate: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        """Apply row-vector multiplication by Pi^T blockdiag(B) Pi."""
        rank = int(self.r[adapter_name])
        block_size = int(self.oft_null_block_size[adapter_name])
        permutation, inverse = self._permutation_for_adapter(
            adapter_name,
            device=features.device,
        )
        permuted = features.index_select(-1, inverse)
        original_shape = permuted.shape
        blocks = permuted.reshape(*original_shape[:-1], rank, block_size)
        if block_rotate.shape[0] == 1:
            rotated = torch.matmul(blocks, block_rotate[0])
        else:
            rotated = torch.einsum("...rb,rbc->...rc", blocks, block_rotate)
        rotated = rotated.reshape(original_shape)
        return rotated.index_select(-1, permutation)

    def _compose_rotation_from_blocks(self, block_rotate: torch.Tensor, active_adapter: str) -> torch.Tensor:
        rank = self.r[active_adapter]
        small_rotation = self._block_diagonal(block_rotate, rank)
        small_rotation = self._conjugate_small_rotation(small_rotation, active_adapter)
        null_space = getattr(self, f"null_space_{active_adapter}")
        if null_space is None:
            return small_rotation

        ambient_dim = int(null_space.shape[0])
        null_dim = int(null_space.shape[1])
        if small_rotation.shape[0] != null_dim:
            raise ValueError(
                f"OFT-Null block rotation size {small_rotation.shape[0]} does not match null-space size {null_dim}."
            )
        eye_null = torch.eye(null_dim, device=block_rotate.device, dtype=block_rotate.dtype)
        eye_in = torch.eye(ambient_dim, device=block_rotate.device, dtype=block_rotate.dtype)
        u = null_space.to(device=block_rotate.device, dtype=block_rotate.dtype)
        return eye_in + u @ (small_rotation - eye_null) @ u.transpose(0, 1)

    def _project_batch(self, oft_null_r: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        eps = eps / torch.sqrt(torch.tensor(oft_null_r.shape[0], device=oft_null_r.device, dtype=oft_null_r.dtype))
        eye = torch.zeros(
            (oft_null_r.size(1), oft_null_r.size(1)),
            device=oft_null_r.device,
            dtype=oft_null_r.dtype,
        ).unsqueeze(0).expand_as(oft_null_r)
        diff = oft_null_r - eye
        norm = torch.norm(diff, dim=(1, 2), keepdim=True)
        return torch.where((norm <= eps).bool(), oft_null_r, eye + eps * (diff / norm.clamp_min(1e-12)))

    def _rotation_for_adapter(
        self,
        adapter_name: str,
        dtype: torch.dtype,
        device: torch.device,
        *,
        apply_dropout: bool = True,
    ) -> torch.Tensor:
        block_transform = self._block_transform_for_adapter(adapter_name)
        if apply_dropout:
            block_transform = self.oft_null_dropout[adapter_name](block_transform)
        return self._compose_rotation_from_blocks(block_transform, adapter_name).to(device=device, dtype=dtype)

    def _inverse_transform_for_adapter(
        self,
        adapter_name: str,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        transform = self._rotation_for_adapter(
            adapter_name,
            torch.float32,
            device,
            apply_dropout=False,
        )
        return transform.transpose(0, 1).to(device=device, dtype=dtype)

    def get_delta_weight(self, adapter_name: str) -> torch.Tensor:
        return self._rotation_for_adapter(
            adapter_name,
            dtype=self.base_layer.weight.dtype,
            device=self.base_layer.weight.device,
            apply_dropout=False,
        )

    @torch.no_grad()
    def resample_oftnull_permutation(self, adapter_name: str) -> None:
        permutation = self.oft_null_permutation[adapter_name]
        if self.poet_random_permutation.get(adapter_name, False):
            new_permutation = torch.randperm(permutation.numel(), device=permutation.device)
        else:
            new_permutation = torch.arange(permutation.numel(), device=permutation.device)
        permutation.copy_(new_permutation)
        self.oft_null_permutation_inverse[adapter_name].copy_(torch.argsort(new_permutation))

    @torch.no_grad()
    def merge_and_reinitialize(
        self,
        *,
        resample_permutation: bool = True,
    ) -> List[nn.Parameter]:
        """Absorb rotations into W and reset B, optionally resampling Pi."""
        if self.merged:
            raise RuntimeError("OFT-Null merge requires an unmerged adapter layer.")
        base = self.get_base_layer()
        reset_parameters: List[nn.Parameter] = []
        for adapter_name in self.active_adapters:
            if not self._has_adapter(adapter_name):
                continue
            rotation = self.get_delta_weight(adapter_name)
            flat = base.weight.data.reshape(base.weight.shape[0], -1).transpose(0, 1)
            merged_weight = (rotation @ flat).transpose(0, 1).reshape_as(base.weight)
            base.weight.data.copy_(merged_weight.to(dtype=base.weight.dtype))
            reset_parameters.append(self.oft_null_r[adapter_name])
            self.reset_oft_null_parameters(adapter_name, init_weights=True)
            if resample_permutation:
                self.resample_oftnull_permutation(adapter_name)
        return reset_parameters

    @staticmethod
    def adjust_oft_null_parameters(in_features: int, params: int) -> int:
        if params >= in_features:
            return in_features
        higher = params
        while higher <= in_features and in_features % higher != 0:
            higher += 1
        lower = params
        while lower > 1 and in_features % lower != 0:
            lower -= 1
        if higher > in_features:
            return lower
        return lower if (params - lower) <= (higher - params) else higher


class Linear(nn.Module, OFTNullLayer):
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int = 8,
        oft_null_block_size: int = 0,
        module_dropout: float = 0.0,
        coft_null: bool = False,
        eps: float = 6e-5,
        block_share: bool = False,
        fan_in_fan_out: bool = False,
        init_weights: bool = True,
        null_space: Optional[torch.Tensor] = None,
        poet_random_permutation: bool = False,
        **kwargs,
    ) -> None:
        nn.Module.__init__(self)
        OFTNullLayer.__init__(self, base_layer, **kwargs)
        if fan_in_fan_out:
            warnings.warn("OFT-Null does not support fan_in_fan_out for nn.Linear; setting it to False.", stacklevel=2)
        self.fan_in_fan_out = False
        self.active_adapter = adapter_name
        self.update_layer(
            adapter_name,
            r,
            oft_null_block_size,
            module_dropout,
            coft_null,
            eps,
            block_share,
            init_weights,
            null_space,
            poet_random_permutation,
        )

    def merge(self) -> None:
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        for active_adapter in self.active_adapters:
            if not self._has_adapter(active_adapter):
                continue
            base = self.get_base_layer()
            dtype = base.weight.dtype
            rotation = self.get_delta_weight(active_adapter)
            weight = base.weight.data.transpose(0, 1)
            base.weight.data = (rotation @ weight).transpose(0, 1).contiguous().to(dtype)
            self.merged_adapters.append(active_adapter)
        self.merged = bool(self.merged_adapters)

    def unmerge(self) -> None:
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        base = self.get_base_layer()
        dtype = base.weight.dtype
        while self.merged_adapters:
            active_adapter = self.merged_adapters.pop()
            rotation = self._inverse_transform_for_adapter(active_adapter, dtype, base.weight.device)
            weight = base.weight.data.transpose(0, 1)
            base.weight.data = (rotation @ weight).transpose(0, 1).contiguous().to(dtype)
        self.merged = False

    def _apply_block_rotation_to_features(
        self,
        features: torch.Tensor,
        block_rotate: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        null_space = getattr(self, f"null_space_{adapter_name}")

        def rotate_in_subspace(subspace_features: torch.Tensor) -> torch.Tensor:
            return self._apply_conjugated_blocks_to_features(
                subspace_features,
                block_rotate,
                adapter_name,
            )

        if null_space is None:
            return rotate_in_subspace(features)

        u = null_space.to(device=features.device, dtype=features.dtype)
        projected = features @ u
        rotated_projected = rotate_in_subspace(projected)
        return features + (rotated_projected - projected) @ u.transpose(0, 1)

    def _apply_adapter_rotation_to_features(
        self,
        features: torch.Tensor,
        adapter_name: str,
    ) -> torch.Tensor:
        block_rotate = self._block_transform_for_adapter(adapter_name).to(
            device=features.device,
            dtype=features.dtype,
        )
        block_rotate = self.oft_null_dropout[adapter_name](block_rotate)
        block_rotate = block_rotate.to(device=features.device, dtype=features.dtype)
        return self._apply_block_rotation_to_features(features, block_rotate, adapter_name)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        previous_dtype = x.dtype
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        rotated_x = x.to(previous_dtype)
        for active_adapter in reversed(self.active_adapters):
            if self._has_adapter(active_adapter):
                rotated_x = self._apply_adapter_rotation_to_features(rotated_x, active_adapter)

        base = self.get_base_layer()
        weight = base.weight.data.to(previous_dtype)
        bias = base.bias.to(previous_dtype) if base.bias is not None else None
        return F.linear(rotated_x, weight, bias).to(previous_dtype)


class Conv2d(nn.Module, OFTNullLayer):
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: int = 8,
        oft_null_block_size: int = 0,
        module_dropout: float = 0.0,
        coft_null: bool = False,
        eps: float = 6e-5,
        block_share: bool = False,
        fan_in_fan_out: bool = False,
        init_weights: bool = True,
        null_space: Optional[torch.Tensor] = None,
        poet_random_permutation: bool = False,
        **kwargs,
    ) -> None:
        nn.Module.__init__(self)
        OFTNullLayer.__init__(self, base_layer, **kwargs)
        self.active_adapter = adapter_name
        self.update_layer(
            adapter_name,
            r,
            oft_null_block_size,
            module_dropout,
            coft_null,
            eps,
            block_share,
            init_weights,
            null_space,
            poet_random_permutation,
        )

    def _ambient_in_features(self) -> int:
        base = self.get_base_layer()
        return int(self.in_features * base.kernel_size[0] * base.kernel_size[1])

    def _flat_weight(self) -> torch.Tensor:
        base = self.get_base_layer()
        return base.weight.data.view(self.out_features, -1)

    def merge(self) -> None:
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        base = self.get_base_layer()
        dtype = base.weight.dtype
        for active_adapter in self.active_adapters:
            if not self._has_adapter(active_adapter):
                continue
            rotation = self.get_delta_weight(active_adapter)
            weight = self._flat_weight().transpose(0, 1)
            base.weight.data = (rotation @ weight).transpose(0, 1).contiguous().view_as(base.weight).to(dtype)
            self.merged_adapters.append(active_adapter)
        self.merged = bool(self.merged_adapters)

    def unmerge(self) -> None:
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        base = self.get_base_layer()
        dtype = base.weight.dtype
        while self.merged_adapters:
            active_adapter = self.merged_adapters.pop()
            rotation = self._inverse_transform_for_adapter(active_adapter, dtype, base.weight.device)
            weight = self._flat_weight().transpose(0, 1)
            base.weight.data = (rotation @ weight).transpose(0, 1).contiguous().view_as(base.weight).to(dtype)
        self.merged = False

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        previous_dtype = x.dtype
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        rotation = torch.eye(self._ambient_in_features(), device=x.device, dtype=previous_dtype)
        for active_adapter in self.active_adapters:
            if self._has_adapter(active_adapter):
                rotation = self._rotation_for_adapter(active_adapter, previous_dtype, x.device) @ rotation

        base = self.get_base_layer()
        flat = self._flat_weight().transpose(0, 1).to(previous_dtype)
        rotated_weight = (rotation @ flat).transpose(0, 1).contiguous().view_as(base.weight)
        bias = base.bias.to(previous_dtype) if base.bias is not None else None
        return F.conv2d(
            x.to(previous_dtype),
            rotated_weight,
            bias=bias,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=base.groups,
        ).to(previous_dtype)


def mark_only_oftnull_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for name, param in model.named_parameters():
        if "oft_null_" not in name:
            param.requires_grad = False
    if bias == "none":
        return
    if bias == "all":
        for name, param in model.named_parameters():
            if "bias" in name:
                param.requires_grad = True
        return
    if bias == "oft_only":
        for module in model.modules():
            if isinstance(module, OFTNullLayer) and module.get_base_layer().bias is not None:
                module.get_base_layer().bias.requires_grad = True
        return
    raise NotImplementedError(f"Unsupported OFT-Null bias mode: {bias}")


class OFTNullModel(nn.Module):
    prefix = "oft_null_"

    def __init__(self, model: nn.Module, config: Dict[str, OFTNullConfig], adapter_name: str):
        super().__init__()
        self.model = model
        self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])
        if not hasattr(self, "config"):
            self.config = {"model_type": "custom"}

    def add_adapter(self, adapter_name: str, config: Optional[OFTNullConfig] = None):
        if config is not None:
            if not config.target_modules:
                raise ValueError("Specify target_modules in OFTNullConfig.")
            self.peft_config[adapter_name] = config

        self._find_and_replace(adapter_name)
        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError("OFTNullModel supports only one adapter with bias.")
        mark_only_oftnull_as_trainable(self.model, self.peft_config[adapter_name].bias)

    def _check_target_module_exists(self, config: OFTNullConfig, key: str) -> bool:
        if should_skip_peft_path(key, getattr(config, "exclude_module_path_segments", None)):
            return False
        excluded = config.exclude_modules
        if excluded is not None:
            if isinstance(excluded, str) and re.fullmatch(excluded, key):
                return False
            if not isinstance(excluded, str) and any(key.endswith(x) for x in excluded):
                return False
        if isinstance(config.target_modules, str):
            found = re.fullmatch(config.target_modules, key) is not None
        else:
            found = any(key.endswith(target_key) for target_key in config.target_modules)
            if found and config.layers_to_transform is not None:
                patterns = config.layers_pattern or COMMON_LAYERS_PATTERN
                patterns = [patterns] if isinstance(patterns, str) else patterns
                found = False
                for pattern in patterns:
                    match = re.match(rf".*.{pattern}\.(\d+)\.*", key)
                    if match is None:
                        continue
                    layer_idx = int(match.group(1))
                    if isinstance(config.layers_to_transform, int):
                        found = layer_idx == config.layers_to_transform
                    else:
                        found = layer_idx in config.layers_to_transform
                    break
        return found

    def _find_and_replace(self, adapter_name: str) -> None:
        config = self.peft_config[adapter_name]
        found = False
        for key in [key for key, _ in self.model.named_modules()]:
            if self.prefix in key or not self._check_target_module_exists(config, key):
                continue
            parent, target, target_name, _ = _get_submodules(self.model, key)
            found = True
            null_space, full_history = self._resolve_null_space(config, key, target)
            if isinstance(target, OFTNullLayer):
                layer = target
                target.update_layer(
                    adapter_name,
                    int(config.r),
                    config.oft_null_block_size,
                    config.module_dropout,
                    config.coft_null,
                    config.eps,
                    config.block_share,
                    config.init_weights,
                    null_space,
                    config.poet_random_permutation,
                )
            else:
                layer = self._create_new_module(config, adapter_name, target, null_space)
                self._replace_module(parent, target_name, layer, target)
            layer.full_history_space[adapter_name] = full_history
        if not found:
            raise ValueError(f"Target modules {config.target_modules} not found in the base model.")

    @staticmethod
    def _match_covariance_key(covs: Dict[str, torch.Tensor], key: str) -> Optional[str]:
        """Match a target module, sharing LLaMA gate/up covariance when needed."""
        lookup_keys = [key]
        parent, separator, leaf = key.rpartition(".")
        if leaf == "up_proj":
            lookup_keys.append(f"{parent}{separator}gate_proj")
        elif leaf == "gate_proj":
            lookup_keys.append(f"{parent}{separator}up_proj")

        for lookup_key in lookup_keys:
            if lookup_key in covs:
                return lookup_key
            candidates = [
                stored_key
                for stored_key in covs
                if stored_key.endswith(lookup_key) or lookup_key.endswith(stored_key)
            ]
            if candidates:
                return sorted(candidates, key=len)[-1]
        return None

    @staticmethod
    def _low_energy_dimension(eigenvalues: torch.Tensor, energy_ratio: float) -> int:
        """Return the number of lowest-energy modes reaching ``energy_ratio``."""
        absolute = eigenvalues.float().abs()
        total_energy = absolute.sum()
        if float(total_energy.item()) <= 0.0:
            return int(eigenvalues.numel())
        threshold = float(energy_ratio) * total_energy
        index = int(torch.searchsorted(absolute.cumsum(dim=0), threshold).item())
        return max(1, min(index + 1, int(eigenvalues.numel())))

    @staticmethod
    def _absolute_sorted_eigh(covariance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Eigendecompose a covariance and sort modes by absolute energy."""
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        absolute = eigenvalues.abs()
        order = torch.argsort(absolute)
        return absolute.index_select(0, order), eigenvectors.index_select(1, order)

    @staticmethod
    def _adjust_intersection_dimension(
        config: OFTNullConfig,
        dimension: int,
        available: int,
    ) -> int:
        """Round the intersection down to the configured block layout."""
        dimension = min(dimension, available)
        if dimension <= 0:
            return dimension
        block_size = int(getattr(config, "oft_null_block_size", 0) or 0)
        block_count = int(getattr(config, "r", 0) or 0)
        divisor = block_size if block_size > 0 else block_count
        if divisor <= 1 or dimension % divisor == 0:
            return dimension

        rounded_down = int((dimension // divisor) * divisor)
        if rounded_down > 0:
            return rounded_down
        return dimension

    def _resolve_null_space(
        self, config: OFTNullConfig, key: str, target: nn.Module
    ) -> tuple[Optional[torch.Tensor], bool]:
        """Return the stored basis and whether history confirmed the full input space."""
        visual_covs = getattr(config, "visual_covs", None)
        text_covs = getattr(config, "text_covs", None)
        if visual_covs is None or text_covs is None:
            return None, False

        visual_key = self._match_covariance_key(visual_covs, key)
        text_key = self._match_covariance_key(text_covs, key)
        if visual_key is None or text_key is None:
            warnings.warn(
                f"No paired OFT-Null visual/text covariance found for {key!r}; "
                "rotating the full input space.",
                stacklevel=2,
            )
            return None, False

        requested_device = str(getattr(config, "null_space_device", "cuda") or "cuda").strip().lower()
        if requested_device in ("cuda", "gpu") and torch.cuda.is_available():
            eig_device = torch.device("cuda", torch.cuda.current_device())
        elif requested_device.startswith("cuda") and torch.cuda.is_available():
            eig_device = torch.device(requested_device)
        else:
            eig_device = target.weight.device

        visual_covariance = visual_covs[visual_key].to(device=eig_device, dtype=torch.float32)
        text_covariance = text_covs[text_key].to(device=eig_device, dtype=torch.float32)
        visual_covariance = 0.5 * (
            visual_covariance + visual_covariance.transpose(0, 1)
        )
        text_covariance = 0.5 * (
            text_covariance + text_covariance.transpose(0, 1)
        )
        if visual_covariance.shape != text_covariance.shape:
            warnings.warn(
                f"OFT-Null covariance shape mismatch for {key!r}: "
                f"visual={tuple(visual_covariance.shape)} text={tuple(text_covariance.shape)}; "
                "rotating the full input space.",
                stacklevel=2,
            )
            return None, False

        energy_ratio = float(getattr(config, "null_thres", 0.05))
        if not 0.0 < energy_ratio <= 1.0:
            raise ValueError(
                f"OFT-Null low-energy ratio must be in (0, 1], got {energy_ratio}."
            )

        ambient_dim = int(visual_covariance.shape[0])
        if hasattr(target, "in_features") and ambient_dim != target.in_features:
            raise ValueError(f"Covariance width {ambient_dim} does not match {key} input width {target.in_features}.")
        print(
            f"OFT-Null resolving visual/text intersection null-space for {key}: "
            f"visual_source={visual_key} text_source={text_key} "
            f"covariance={tuple(visual_covariance.shape)} "
            f"absolute_low_energy={energy_ratio:.2%} eig_device={eig_device}",
            flush=True,
        )

        visual_eigenval, visual_eigenvec = self._absolute_sorted_eigh(visual_covariance)
        visual_dim = self._low_energy_dimension(visual_eigenval, energy_ratio)
        visual_null = visual_eigenvec[:, :visual_dim]

        # Restrict the text covariance to the visual low-energy space. The
        # resulting basis is the low-energy intersection of both modalities.
        restricted_text = visual_null.transpose(0, 1) @ text_covariance @ visual_null
        restricted_text = 0.5 * (restricted_text + restricted_text.transpose(0, 1))
        text_eigenval, text_eigenvec = self._absolute_sorted_eigh(restricted_text)
        intersection_dim = self._low_energy_dimension(text_eigenval, energy_ratio)
        max_dim = int(getattr(config, "max_null_space_dim", 0) or 0)
        if max_dim > 0:
            capped_dim = min(intersection_dim, max_dim)
            if capped_dim != intersection_dim:
                print(
                    f"OFT-Null intersection for {key}: capped dimension "
                    f"from {intersection_dim} to {capped_dim} by "
                    f"max_null_space_dim={max_dim}",
                    flush=True,
                )
            intersection_dim = capped_dim
        adjusted_dim = self._adjust_intersection_dimension(
            config, intersection_dim, visual_dim
        )
        if adjusted_dim != intersection_dim:
            print(
                f"OFT-Null intersection for {key}: rounded dimension down "
                f"from {intersection_dim} to {adjusted_dim} for the configured block layout",
                flush=True,
            )
        intersection_dim = adjusted_dim

        print(
            f"OFT-Null null-space for {key}: visual={visual_dim}/{ambient_dim}, "
            f"intersection={intersection_dim}/{visual_dim}",
            flush=True,
        )
        if intersection_dim <= 0:
            return None, False

        if intersection_dim == ambient_dim:
            print(
                f"OFT-Null intersection null-space for {key} spans the full input space; "
                "applying the rotation without storing a full basis.",
                flush=True,
            )
            del visual_covariance, text_covariance, visual_eigenval, visual_eigenvec
            del visual_null, restricted_text, text_eigenval, text_eigenvec
            if eig_device.type == "cuda":
                torch.cuda.empty_cache()
            return None, True

        # Fix the arbitrary sign of each eigenvector so ranks represent the same basis.
        null_space = visual_null @ text_eigenvec[:, :intersection_dim]
        pivot = null_space.abs().argmax(dim=0, keepdim=True)
        pivot_sign = null_space.gather(0, pivot).sign().clamp_min(0).mul_(2).sub_(1)
        null_space = (null_space * pivot_sign).to(
            device=target.weight.device,
            dtype=target.weight.dtype,
        ).contiguous()
        del visual_covariance, text_covariance, visual_eigenval, visual_eigenvec
        del visual_null, restricted_text, text_eigenval, text_eigenvec
        if eig_device.type == "cuda":
            torch.cuda.empty_cache()
        return null_space, False

    @staticmethod
    def _create_new_module(
        config: OFTNullConfig,
        adapter_name: str,
        target: nn.Module,
        null_space: Optional[torch.Tensor],
    ) -> nn.Module:
        kwargs = dict(
            r=int(config.r),
            oft_null_block_size=config.oft_null_block_size,
            module_dropout=config.module_dropout,
            coft_null=config.coft_null,
            eps=config.eps,
            block_share=config.block_share,
            fan_in_fan_out=config.fan_in_fan_out,
            init_weights=config.init_weights,
            null_space=null_space,
            poet_random_permutation=config.poet_random_permutation,
        )
        if isinstance(target, nn.Linear):
            return Linear(target, adapter_name, **kwargs)
        if isinstance(target, nn.Conv2d):
            return Conv2d(target, adapter_name, **kwargs)
        raise ValueError(f"OFT-Null supports Linear and Conv2d targets, got {type(target)}.")

    def _replace_module(self, parent: nn.Module, child_name: str, new_module: nn.Module, old_module: nn.Module) -> None:
        setattr(parent, child_name, new_module)
        if getattr(old_module, "state", None) is not None:
            new_module.base_layer.state = old_module.state
        new_module.to(old_module.weight.device)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    def _set_adapter_layers(self, enabled: bool = True):
        for module in self.model.modules():
            if isinstance(module, OFTNullLayer):
                module.enable_adapters(enabled)

    def enable_adapter_layers(self):
        self._set_adapter_layers(True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(False)

    def set_adapter(self, adapter_name: Union[str, List[str]]):
        for module in self.model.modules():
            if isinstance(module, OFTNullLayer):
                if module.merged:
                    module.unmerge()
                module.set_adapter(adapter_name)

    def set_adapters_with_grads(self, adapter_names: List[str], requires_grads: List[bool]):
        self.set_adapter(adapter_names)
        grad_map = dict(zip(adapter_names, requires_grads))
        for module in self.model.modules():
            if isinstance(module, OFTNullLayer):
                for name, param in module.oft_null_r.items():
                    param.requires_grad = bool(grad_map.get(name, False))

    def merge_adapter(self):
        for module in self.model.modules():
            if isinstance(module, OFTNullLayer):
                module.merge()

    def unmerge_adapter(self):
        for module in self.model.modules():
            if isinstance(module, OFTNullLayer):
                module.unmerge()

    def _unload_and_optionally_merge(self, merge: bool = True):
        key_list = [key for key, _ in self.model.named_modules() if key and self.prefix not in key]
        for key in key_list:
            try:
                parent, target, target_name, _ = _get_submodules(self.model, key)
            except (AttributeError, ValueError):
                continue
            if isinstance(target, OFTNullLayer):
                if merge:
                    target.merge()
                setattr(parent, target_name, target.get_base_layer())
        return self.model

    def merge_and_unload(self):
        return self._unload_and_optionally_merge(merge=True)

    def unload(self):
        return self._unload_and_optionally_merge(merge=False)
