"""PyTorch Dataset implementation for UTKFace age estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from agedet.data.splits import assign_age_bin
from agedet.utils.config import get_project_root, resolve_path


class UTKFaceDataset(Dataset):
    """PyTorch Dataset returning ``(image_tensor, age_float, age_bin)`` tuples."""

    def __init__(
        self,
        csv_path: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        root: Path | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.root = root if root is not None else get_project_root()
        resolved_csv = resolve_path(csv_path, root=self.root)
        if not resolved_csv.is_file():
            raise FileNotFoundError(f"Split CSV not found: {resolved_csv}")

        df = pd.read_csv(resolved_csv)
        if max_samples is not None and max_samples > 0:
            df = df.head(max_samples).copy()

        if "age_bin" not in df.columns:
            df["age_bin"] = [assign_age_bin(a)[0] for a in df["age"]]

        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]
        img_path = resolve_path(str(row["path"]), root=self.root)
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")

        if self.transform is not None:
            image_tensor = self.transform(rgb_img)
        else:
            import numpy as np

            arr = np.asarray(rgb_img, dtype="float32") / 255.0
            image_tensor = torch.from_numpy(arr).permute(2, 0, 1)

        age_float = torch.tensor(float(row["age"]), dtype=torch.float32)
        age_bin = torch.tensor(int(row["age_bin"]), dtype=torch.long)
        return image_tensor, age_float, age_bin

    def get_metadata(self, index: int) -> dict[str, Any]:
        """Return raw metadata fields for a sample index."""
        row = self.df.iloc[index]
        return row.to_dict()
