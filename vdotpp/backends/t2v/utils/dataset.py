"""Curated dataset definitions; preprocessing semantics preserved from source."""
from torch.utils.data import Dataset
import pandas as pd


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        file = prompt_path
        df = pd.read_csv(file)
        self.prompt_list = df['prompt'].tolist()

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


def cycle(dl):
    while True:
        for data in dl:
            yield data
