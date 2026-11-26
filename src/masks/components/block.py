"""Block mask sampling for I-JEPA."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class MaskOutput:
    context_masks: list[torch.Tensor]
    target_masks: list[torch.Tensor]


class BlockMaskGenerator:
    """Sample context and target block masks on a 2D patch grid.

    Masks are index tensors with shape [B, K], compatible with token gathering.
    """

    def __init__(
        self,
        input_size: int | tuple[int, int] = 224,
        patch_size: int = 14,
        num_context_masks: int = 1,
        num_target_masks: int = 4,
        context_scale: tuple[float, float] = (0.85, 1.0),
        target_scale: tuple[float, float] = (0.15, 0.2),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        min_keep: int = 10,
        allow_overlap: bool = False,
    ) -> None:
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        self.height = input_size[0] // patch_size
        self.width = input_size[1] // patch_size
        self.num_patches = self.height * self.width
        self.num_context_masks = num_context_masks
        self.num_target_masks = num_target_masks
        self.context_scale = context_scale
        self.target_scale = target_scale
        self.aspect_ratio = aspect_ratio
        self.min_keep = min_keep
        self.allow_overlap = allow_overlap

    def _sample_block(
        self, generator: torch.Generator, scale: tuple[float, float]
    ) -> torch.Tensor:
        min_s, max_s = scale
        for _ in range(32):
            target_area = torch.empty(1).uniform_(min_s, max_s, generator=generator).item()
            aspect = torch.empty(1).uniform_(*self.aspect_ratio, generator=generator).item()
            h = int(round(math.sqrt(target_area * self.num_patches / aspect)))
            w = int(round(math.sqrt(target_area * self.num_patches * aspect)))
            if 0 < h < self.height and 0 < w < self.width:
                top = int(torch.randint(0, self.height - h + 1, (1,), generator=generator).item())
                left = int(torch.randint(0, self.width - w + 1, (1,), generator=generator).item())
                mask = torch.zeros(self.height, self.width, dtype=torch.bool)
                mask[top : top + h, left : left + w] = True
                return mask.flatten()
        mask = torch.zeros(self.num_patches, dtype=torch.bool)
        mask[: self.min_keep] = True
        return mask

    def _ids_from_bool(self, mask: torch.Tensor) -> torch.Tensor:
        ids = mask.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() < self.min_keep:
            extra = (~mask).nonzero(as_tuple=False).squeeze(-1)[: self.min_keep - ids.numel()]
            ids = torch.cat([ids, extra], dim=0)
        if ids.numel() == 0:
            ids = torch.arange(self.min_keep, dtype=torch.long)
        return ids

    @staticmethod
    def _stack_padded(
        masks: list[torch.Tensor], device: torch.device | None, max_k: int | None = None
    ) -> torch.Tensor:
        max_k = max(int(m.numel()) for m in masks) if max_k is None else max_k
        out = []
        for m in masks:
            m = m.to(device)
            if m.numel() < max_k:
                pad = m[-1:].expand(max_k - m.numel())
                m = torch.cat([m, pad], dim=0)
            out.append(m)
        return torch.stack(out, dim=0)

    def __call__(
        self, batch_size: int, device: torch.device | None = None, seed: int | None = None
    ) -> MaskOutput:
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)

        context_masks: list[list[torch.Tensor]] = [[] for _ in range(self.num_context_masks)]
        target_masks: list[list[torch.Tensor]] = [[] for _ in range(self.num_target_masks)]

        for _ in range(batch_size):
            target_union = torch.zeros(self.num_patches, dtype=torch.bool)
            targets = []
            for _ in range(self.num_target_masks):
                t = self._sample_block(generator, self.target_scale)
                targets.append(t)
                target_union |= t
            for i, t in enumerate(targets):
                target_masks[i].append(self._ids_from_bool(t))

            for i in range(self.num_context_masks):
                c = self._sample_block(generator, self.context_scale)
                if not self.allow_overlap:
                    c = c & ~target_union
                if c.sum().item() < self.min_keep:
                    c = ~target_union
                if c.sum().item() < self.min_keep:
                    c = torch.ones(self.num_patches, dtype=torch.bool)
                context_masks[i].append(self._ids_from_bool(c))

        max_k = max(int(m.numel()) for group in context_masks + target_masks for m in group)
        return MaskOutput(
            context_masks=[self._stack_padded(m, device, max_k) for m in context_masks],
            target_masks=[self._stack_padded(m, device, max_k) for m in target_masks],
        )
