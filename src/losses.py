import torch
import torch.nn as nn
import torch.nn.functional as F

class GeometricEmbeddingLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, z_binnary, e_fp):
        """
        :param z_binnary:
        :param e_fp: c'est la matrice dont les lignes sont les embedding et les colonnes sont les features des embedding.
        :return: l'erreur MSE de non allignement géométrique
        """
        e_fp_norm = F.normalize(e_fp, p=2, dim=1)
        sim_e_fp = e_fp_norm @ e_fp_norm.t()

        z_binnary_norm = F.normalize(z_binnary, p=2, dim=1)
        sim_z_binnary = z_binnary_norm @ z_binnary_norm.t()

        loss = F.mse_loss(sim_e_fp, sim_z_binnary)
        return loss, {"loss_geometric" : loss}


class DensityEmbeddingLoss(nn.Module):

    def __init__(self, rmin, rmax):
        super().__init__()
        self.rmin = rmin
        self.rmax = rmax

    def forward(self, z_dens, e_fp):
        e_fp_norm = torch.norm(e_fp, p=2, dim=1)
        y_fp_dens = torch.clamp((e_fp_norm - self.rmin) / (self.rmax - self.rmin), 0, 1)

        y_bin_dens = (z_dens.mean(dim=1) + 1.0) / 2.0

        loss = F.mse_loss(y_fp_dens, y_bin_dens)
        return loss, {"loss_density": loss}

class GeometricDensityEmbeddingLoss(nn.Module):
    def __init__(self,k_density : int, rmin, rmax, lambda_dens):
        super().__init__()
        self.k_density = k_density
        self.lambda_dens = lambda_dens

        self.loss_density = DensityEmbeddingLoss(rmin, rmax)
        self.loss_geometric = GeometricEmbeddingLoss()

    def forward(self, z_binnary, e_fp):
        z_dens = z_binnary[:, :self.k_density]
        z_geometric = z_binnary[:, self.k_density:]

        loss_geometric, _ = self.loss_geometric(z_geometric, e_fp)
        loss_density, _ = self.loss_density(z_dens, e_fp)

        loss_global = loss_geometric + self.lambda_dens * loss_density
        detail = {
            "loss_geometric": loss_geometric.item(),
            "loss_density": loss_density.item(),
        }

        return loss_global, detail