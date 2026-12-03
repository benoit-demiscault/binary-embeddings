import numpy as np
import torch
from torch.utils.data import Dataset

class MPMDataset(Dataset):

    def __init__(self,patches_path, max_samples = None):
        self.data = np.load(patches_path, mmap_mode='r')

        if max_samples is not None:
            self.data = self.data[:max_samples]

        self.num_samples, self.num_patches, self.dim = self.data.shape

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        #Récupère uniquement une image
        sample = np.array(self.data[idx], dtype=np.float32)
        return torch.from_numpy(sample)
