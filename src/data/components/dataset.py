from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import EuroSAT

ROOT = "./storage"

CM93_MEAN = [0.3445, 0.3803, 0.4077]
CM93_STD = [0.0915, 0.0652, 0.0553]
# https://github.com/chathumal93/EuroSat-RGB-Classifiers


def pre_download_dataset(root: str = ROOT) -> None:
    _ = EuroSAT(root=root, download=True)


def long_target_transform(label: int) -> torch.Tensor:
    return torch.tensor(label, dtype=torch.long)


class EuroSATDataset(Dataset):
    def __init__(
        self,
        root: str = ROOT,
        download: bool = False,
        transform: Any | None = None,
        return_labels: bool = True,
    ) -> None:
        super().__init__()
        if download:
            pre_download_dataset(root=root)

        self.return_labels = return_labels
        self.dataset = EuroSAT(
            root=root,
            download=download,
            transform=transform if transform is not None else transforms.ToTensor(),
            target_transform=long_target_transform,
        )

        self.classes: list[str] = self.dataset.classes
        self.id_to_class: dict[int, str] = {
            idx: name for idx, name in enumerate(self.classes)
        }
        self.class_to_id: dict[str, int] = {
            name: idx for idx, name in self.id_to_class.items()
        }

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        image, label = self.dataset[idx]
        sample = {"image": image, "label": torch.as_tensor(label, dtype=torch.long)}
        if self.return_labels:
            return sample
        return {"image": sample["image"]}
