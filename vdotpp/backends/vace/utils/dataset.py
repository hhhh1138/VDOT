"""Curated dataset definitions; preprocessing semantics preserved from source."""
from torch.utils.data import Dataset
import pandas as pd


class TextMultiTaskVideoDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        # with open(prompt_path, encoding="utf-8") as f:
        #     self.prompt_list = [line.rstrip() for line in f]
        file = prompt_path
        df = pd.read_csv(file)
        self.task_list = df['task_name'].tolist()
        self.src_video_path = df['src_video_path'].tolist()
        self.mask_video_path = df['mask_video_path'].tolist()
        self.ref_image_path = df['ref_image_path'].tolist()
        self.prompt_list = df['internvl_short'].tolist()


    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "task_name": self.task_list[idx],
            "prompts": self.prompt_list[idx],
            "video_path": self.src_video_path[idx],
            "mask_video_path": self.mask_video_path[idx],
            "ref_image_path": self.ref_image_path[idx],
            "idx": idx,
        }
        # batch = {
        #     "prompts": "test prompt",
        #     "idx": idx,
        # }
        return batch


def cycle(dl):
    while True:
        for data in dl:
            yield data
