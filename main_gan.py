import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt

# ==========================
# CONFIG: EDIT THIS PART
# ==========================

ROLL_NUMBER = 102303033  # <-- put your roll number here
CSV_PATH = "data.csv"  # data.csv in same folder
NO2_COLUMN = "no2"     # update if your NO2 column name differs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1024
EPOCHS = 500          # increase if training is unstable
Z_DIM = 16             # noise dimension
LR = 1e-4              # learning rate


# ==========================
# TRANSFORMATION
# ==========================

def get_ar_br(r: int):
    """
    a_r = 0.5 * (r mod 7)
    b_r = 0.3 * (r mod 5 + 1)
    """
    ar = 0.5 * (r % 7)
    br = 0.3 * ((r % 5) + 1)
    return ar, br


def transform_x_to_z(x: np.ndarray, ar: float, br: float):
    """
    z = Tr(x) = x + a_r * sin(b_r * x)
    """
    return x + ar * np.sin(br * x)


# ==========================
# GAN MODELS (1D)
# ==========================

class Generator(nn.Module):
    def __init__(self, noise_dim=Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1)   # output is 1D: z_f
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# ==========================
# DATA LOADING
# ==========================

def load_no2_and_transform(csv_path: str, roll_number: int):
    print("Loading data ...")
    # If you had encoding issues before, you can add encoding="ISO-8859-1" here
    df = pd.read_csv(csv_path,encoding="ISO-8859-1")   # or encoding="latin1"

    print("Columns:", list(df.columns))
    if NO2_COLUMN not in df.columns:
        raise ValueError(
            f"NO2 column '{NO2_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    x = df[NO2_COLUMN].dropna().values.astype(float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]

    ar, br = get_ar_br(roll_number)
    print(f"Using roll number: {roll_number}")
    print(f"a_r = {ar:.4f}, b_r = {br:.4f}")

    z = transform_x_to_z(x, ar, br)

    print(f"Number of z samples: {len(z)}")
    print(f"z min: {z.min():.4f}, z max: {z.max():.4f}")

    return z, ar, br


def get_data_loader(z: np.ndarray, batch_size=BATCH_SIZE):
    z_tensor = torch.tensor(z, dtype=torch.float32).view(-1, 1)
    dataset = torch.utils.data.TensorDataset(z_tensor)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)


# ==========================
# TRAINING LOOP
# ==========================

def train_gan(z_data: np.ndarray):
    data_loader = get_data_loader(z_data)

    G = Generator(Z_DIM).to(DEVICE)
    D = Discriminator().to(DEVICE)

    criterion = nn.BCELoss()
    optimizerD = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
    optimizerG = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))

    for epoch in range(1, EPOCHS + 1):
        for real_batch, in data_loader:
            real_batch = real_batch.to(DEVICE)
            batch_size = real_batch.size(0)

            # Real and fake labels
            real_labels = torch.ones(batch_size, 1, device=DEVICE)
            fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

            # -------------------------
            # 1. Train Discriminator
            # -------------------------
            D.zero_grad()

            # Real
            outputs_real = D(real_batch)
            loss_real = criterion(outputs_real, real_labels)

            # Fake
            noise = torch.randn(batch_size, Z_DIM, device=DEVICE)  # error ~ N(0,1)
            fake_samples = G(noise)
            outputs_fake = D(fake_samples.detach())
            loss_fake = criterion(outputs_fake, fake_labels)

            loss_D = loss_real + loss_fake
            loss_D.backward()
            optimizerD.step()

            # -------------------------
            # 2. Train Generator
            # -------------------------
            G.zero_grad()

            noise = torch.randn(batch_size, Z_DIM, device=DEVICE)
            fake_samples = G(noise)
            outputs = D(fake_samples)

            # Non-saturating generator loss: -log(D(G(z)))
            loss_G = criterion(outputs, real_labels)
            loss_G.backward()
            optimizerG.step()

        if epoch % 50 == 0 or epoch == 1:
          print(f"Epoch [{epoch}/{EPOCHS}]  Loss_D: {loss_D.item():.4f}  Loss_G: {loss_G.item():.4f}")


    return G, D


# ==========================
# PDF ESTIMATION FROM G
# ==========================

def estimate_pdf_from_generator(G: Generator, z_data: np.ndarray, num_samples=50000):
    G.eval()
    with torch.no_grad():
        noise = torch.randn(num_samples, Z_DIM, device=DEVICE)
        fake_samples = G(noise).cpu().numpy().reshape(-1)

    # KDE on generated samples
    kde = gaussian_kde(fake_samples)
    z_min = min(fake_samples.min(), z_data.min())
    z_max = max(fake_samples.max(), z_data.max())
    z_grid = np.linspace(z_min, z_max, 500)
    pdf_values = kde(z_grid)

    return z_grid, pdf_values, fake_samples


# ==========================
# MAIN
# ==========================

def main():
    # Step 1: Load NO2, transform to z
    z_data, ar, br = load_no2_and_transform(CSV_PATH, ROLL_NUMBER)

    # Step 2: Train GAN on z
    G, D = train_gan(z_data)

    # Step 3: Approximate PDF from generator samples
    z_grid, pdf_values, fake_samples = estimate_pdf_from_generator(G, z_data, num_samples=50000)

    # Print transformation parameters for report
    print("\nTransformation parameters:")
    print(f"a_r = {ar}")
    print(f"b_r = {br}")

    # Plot PDF estimate and compare to empirical histogram of real z
        # Create folder for plots
    os.makedirs("plots", exist_ok=True)

    # Plot 1: real z histogram + GAN-based KDE PDF
    plt.figure(figsize=(8, 5))
    plt.hist(z_data, bins=60, density=True, alpha=0.4, label="Real z (histogram)")
    plt.plot(z_grid, pdf_values, 'r-', label="GAN-based p_hat(z) via KDE")
    plt.xlabel("z")
    plt.ylabel("Density")
    plt.title("PDF of transformed variable z learned via GAN")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/pdf_real_vs_gan.png", dpi=300)
    plt.show()

    # Plot 2: histogram of generated samples
    plt.figure(figsize=(8, 5))
    plt.hist(fake_samples, bins=60, density=True, alpha=0.5, label="Generated z_f (hist)")
    plt.xlabel("z_f")
    plt.ylabel("Density")
    plt.title("Histogram of GAN-generated samples z_f")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/generated_z_hist.png", dpi=300)
    plt.show()



if __name__ == "__main__":
    main()
