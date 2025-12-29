from pathlib import Path


class Paths:
    def __init__(self, root: Path):
        self.root = root

    @classmethod
    def from_repo_root(cls) -> "Paths":
        root = Path(__file__).resolve().parents[2]
        return cls(root=root)

    @property
    def data_processed_dir(self) -> Path:
        return self.root / "data" / "processed"
