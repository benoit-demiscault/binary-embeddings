import argparse
import os
import torch
from torch.utils.data import DataLoader

from src.dataset import MPMDataset
from src.models import BinaryEncoder
from src.losses import GeometricEmbeddingLoss, GeometricDensityEmbeddingLoss


def get_loss_strategy(name: str):
    """Retourne la fonction de perte associée à la stratégie choisie."""
    strategies = {
        "geom_only": lambda: GeometricEmbeddingLoss(),
        "geom_dens_full": lambda: GeometricDensityEmbeddingLoss(
            k_density=16, rmin=0.25, rmax=3.79, lambda_dens=0.2
        ),
        "geom_dens_high": lambda: GeometricDensityEmbeddingLoss(
            k_density=16, rmin=1.11, rmax=3.79, lambda_dens=0.2
        ),
    }
    return strategies[name]()


def run_epoch(model, loader, criterion, optimizer, device, is_train: bool):
    """Exécute une époque complète (entraînement ou validation)."""
    model.train() if is_train else model.eval()
    total_loss = 0.0
    details_sum = {}

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            e_fp = batch.reshape(-1, 768).to(device)

            if is_train:
                optimizer.zero_grad()

            z_binary = model(e_fp)
            loss, detail = criterion(z_binary, e_fp)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            for key, val in detail.items():
                details_sum[key] = details_sum.get(key, 0.0) + val

    n_batches = len(loader)
    avg_details = {k: v / n_batches for k, v in details_sum.items()}
    return total_loss / n_batches, avg_details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        type=str,
        default="geom_dens_full",
        choices=["geom_only", "geom_dens_full", "geom_dens_high"],
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max_samples", type=int, default=2000)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Entraînement sur : {device} | Stratégie : {args.strategy}")

    train_dataset = MPMDataset("data/mem_patches/train_patches.npy", max_samples=args.max_samples)
    val_dataset = MPMDataset("data/mem_patches/test_patches.npy", max_samples=500)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = BinaryEncoder(e_fp_dim=768, degree_of_freedom=512, z_binary_dim=1024).to(device)
    criterion = get_loss_strategy(args.strategy)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    os.makedirs("results", exist_ok=True)
    best_val_loss = float("inf")
    save_path = f"results/best_{args.strategy}.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        val_loss, val_details = run_epoch(model, val_loader, criterion, optimizer, device, is_train=False)

        details_str = " | ".join(f"{k} : {v:.5f}" for k, v in val_details.items())
        print(f"Époque {epoch:02d}/{args.epochs} | Train : {train_loss:.5f} | Val : {val_loss:.5f} | {details_str}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)


if __name__ == "__main__":
    main()
