from __future__ import annotations

from collections.abc import Sequence
from typing import List, Optional

import torch


class TextDataParallel(torch.nn.DataParallel):
    def __init__(
        self,
        module: torch.nn.Module,
        device_ids: Optional[List[int]] = None,
        output_device: Optional[int | torch.device] = None,
    ) -> None:
        super().__init__(module, device_ids=device_ids, output_device=output_device)

    def scatter(self, inputs, kwargs, device_ids):
        if (
            inputs
            and len(inputs) == 1
            and isinstance(inputs[0], Sequence)
            and inputs[0]
            and isinstance(inputs[0][0], str)
        ):
            text_batch: Sequence[str] = inputs[0]
            chunks = self._split_text_batch(text_batch, len(device_ids))
            scattered_inputs = tuple((chunk,) for chunk in chunks)
            scattered_kwargs = tuple({} if kwargs is None else dict(kwargs) for _ in chunks)
            return scattered_inputs, scattered_kwargs

        return super().scatter(inputs, kwargs, device_ids)

    @staticmethod
    def _split_text_batch(texts: Sequence[str], num_chunks: int) -> List[List[str]]:
        if num_chunks <= 0:
            return [list(texts)]
        total = len(texts)
        base = total // num_chunks
        remainder = total % num_chunks
        chunks: List[List[str]] = []
        start = 0
        for idx in range(num_chunks):
            extra = 1 if idx < remainder else 0
            end = start + base + extra
            chunks.append(list(texts[start:end]))
            start = end
        return chunks
