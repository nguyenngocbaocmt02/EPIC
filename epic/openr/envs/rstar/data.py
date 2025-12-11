from pathlib import Path
import jsonlines
from torch.utils.data import Dataset


def get_subset_dataset(subset: str, *args, **kwargs):
    env_dir = Path(__file__).parent
    if subset == "math_train":
        ds = JsonlMathDataset(env_dir / "dataset/train.jsonl")
    elif subset == "math_test500":
        ds = JsonlMathDataset(env_dir / "dataset/test500.jsonl")
    elif subset == "math_test":
        ds = JsonlMathDataset(env_dir / "dataset/test.jsonl")
    elif subset == "aime_train":
        ds = JsonlMathDataset(env_dir / "dataset/aime_train.jsonl")
    elif subset == "aime_test":
        ds = JsonlMathDataset(env_dir / "dataset/aime_test.jsonl")
    else:
        raise Exception("Subset does not exist")
    return ds


class JsonlMathDataset(Dataset):
    def __init__(self, data_path):
        super().__init__()
        self.data = []
        with jsonlines.open(data_path, "r") as reader:
            for obj in reader:
                self.data.append(obj)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = self.data[index]
        return {"question": x["problem"], "answer": x["solution"]}
