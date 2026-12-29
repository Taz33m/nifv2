import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, random_split


class PointwiseDataset(Dataset):
    def __init__(self, data_path, n_feature=3, n_target=3):
        values = np.load(data_path, allow_pickle=False)
        if values.ndim != 2 or values.shape[1] != n_feature + n_target:
            raise ValueError(f"Expected an N x {n_feature + n_target} matrix")
        if values.dtype.kind not in "fiu":
            raise ValueError("Expected real-valued point-normal pairs")
        values = values.astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite values in point cloud")
        self.features = torch.from_numpy(values[:, :n_feature])
        self.targets = torch.from_numpy(values[:, n_feature:])
        lengths = self.targets.norm(dim=1)
        if not torch.allclose(lengths, torch.ones_like(lengths), atol=1e-4):
            raise ValueError("Targets must be unit normals")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


class NIFDataModule(pl.LightningDataModule):
    def __init__(
        self, data_path, n_feature=3, n_target=3, batch_size=32, num_workers=0, seed=42
    ):
        super().__init__()
        self.data_path = data_path
        self.n_feature = n_feature
        self.n_target = n_target
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

    def setup(self, stage=None):
        data = PointwiseDataset(self.data_path, self.n_feature, self.n_target)
        holdout = len(data) // 10
        if not holdout:
            raise ValueError(
                "At least 10 rows are required for train, validation and test splits"
            )
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            data,
            [len(data) - 2 * holdout, holdout, holdout],
            generator=torch.Generator().manual_seed(self.seed),
        )

    def _loader(self, dataset, shuffle=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset)

    def test_dataloader(self):
        return self._loader(self.test_dataset)
