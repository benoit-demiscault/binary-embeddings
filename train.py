import os
import torch
from torch.utils.data import DataLoader

from src.dataset import MPMDataset
from src.models import BinaryEncoder
from src.losses import GeometricEmbeddingLoss

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Entraînement sur : {device}")

    train_patches_path = "data/mem_patches/train_patches.npy"
    test_patches_path = "data/mem_patches/test_patches.npy"

    train_dataset = MPMDataset(train_patches_path, max_samples=2000)
    val_dataset = MPMDataset(test_patches_path, max_samples=500)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    #On prépare le modèle, sa loss et l'optimizer
    model = BinaryEncoder(e_fp_dim=768, degree_of_freedom=512, z_binary_dim=1024).to(device)
    criterion = GeometricEmbeddingLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    os.makedirs("results", exist_ok=True)
    epochs = 15
    best_val_loss = float("inf")

    for epoch in range(epochs):
        # --- 1. Phase d'entraînement ---
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            # batch : [16, 196, 768] -> on aplatit en [3136, 768]
            e_fp = batch.reshape(-1, 768).to(device)

            optimizer.zero_grad()  # Vide les gradients précédents
            z_binary = model(e_fp)  # Projection binaire {-1, +1}^1024
            loss = criterion(z_binary, e_fp)  # Calcul de la perte géométrique
            loss.backward()  # Rétropropagation via QuantizeSTE
            optimizer.step()  # Mise à jour des poids FP32

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # --- 2. Phase de validation ---
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                e_fp = batch.reshape(-1, 768).to(device)
                z_binary = model(e_fp)
                val_loss += criterion(z_binary, e_fp).item()

        val_loss /= len(val_loader)
        print(f"Époque {epoch + 1:02d}/{epochs} | Train Loss : {train_loss:.5f} | Val Loss : {val_loss:.5f}")

        # Sauvegarde si le modèle bat son record sur la validation
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "results/best_binary_encoder.pth")


if __name__ == "__main__":
    main()


