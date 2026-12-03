import torch
import torch.nn as nn
import torch.nn.functional as F

class GeometricEmbeddingLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(selfself, z_binnary, e_fp):
        """
        :param z_binnary:
        :param e_fp: c'est la matrice dont les lignes sont les embedding et les colonnes sont les features des embedding.
        :return:
        """
        e_fp_norm = F.normalize(e_fp, p=2, dim=1)
        sim_e_fp = e_fp_norm @ e_fp_norm.t()

        z_binnary_norm = F.normalize(z_binnary, p=2, dim=1)
        sim_z_binnary = z_binnary_norm @ z_binnary_norm.t()

        return F.mse_loss(sim_e_fp, sim_z_binnary)



