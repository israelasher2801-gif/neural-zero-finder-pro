"""
Pont Neuronal-KKT (Fourier-SIREN v17.6 -> Système KKT Fischer-Burmeister)
Permet au cœur neuronal Fourier-SIREN d'explorer le paysage KKT avant le polissage machine.
"""
import glob, importlib.util
import numpy as np
import torch
import torch.nn as nn

class FourierSIRENNet(nn.Module):
    """Réseau spectral Fourier-SIREN (architecture v17.6) pour champs résiduels KKT."""
    def __init__(self, in_dim, out_dim, hidden_dim=64, omega_0=6.0):
        super().__init__()
        self.B = nn.Parameter(torch.randn(in_dim, hidden_dim // 2) * 1.5, requires_grad=False)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, out_dim)
        self.omega_0 = omega_0
        with torch.no_grad():
            nn.init.uniform_(self.fc1.weight, -np.sqrt(6 / hidden_dim) / omega_0, np.sqrt(6 / hidden_dim) / omega_0)
            nn.init.uniform_(self.fc2.weight, -np.sqrt(6 / hidden_dim) / omega_0, np.sqrt(6 / hidden_dim) / omega_0)

    def forward(self, x):
        proj = 2.0 * np.pi * (x @ self.B)
        h = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        h = torch.sin(self.omega_0 * self.fc1(h))
        h = torch.sin(self.omega_0 * self.fc2(h))
        return self.fc_out(h)

def fourier_siren_kkt_seeds(F_safe_fn, lows, highs, n_particles=64, train_steps=60):
    """
    Entraîne rapidement un surrogate Fourier-SIREN sur le système KKT normalisé [-1, 1]^D,
    puis effectue une descente de gradient spectrale sur ||SIREN(u)||^2 pour proposer
    des graines KKT haute précision à l'étage de polissage.
    """
    dim = len(lows)
    device = torch.device("cpu")
    rng = np.random.default_rng(42)

    # Échantillonnage d'apprentissage dans [-1, 1]^dim
    U_train = rng.uniform(-1.0, 1.0, size=(256, dim)).astype(np.float32)
    Z_train = lows + 0.5 * (U_train + 1.0) * (highs - lows)
    Y_raw = np.array([F_safe_fn(z) for z in Z_train], dtype=np.float32)
    scale_y = np.maximum(np.percentile(np.abs(Y_raw), 90, axis=0), 1.0)
    Y_train = np.clip(Y_raw / scale_y, -10.0, 10.0)

    u_t = torch.tensor(U_train, device=device)
    y_t = torch.tensor(Y_train, device=device)

    model = FourierSIRENNet(dim, dim, hidden_dim=64, omega_0=6.0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for _ in range(train_steps):
        opt.zero_grad()
        pred = model(u_t)
        loss = torch.mean((pred - y_t) ** 2)
        loss.backward()
        opt.step()

    # Descente de gradient sur le champ neuronal pour attirer n_particles vers les zéros KKT
    u_part = torch.tensor(rng.uniform(-1.0, 1.0, size=(n_particles, dim)).astype(np.float32),
                          device=device, requires_grad=True)
    opt_p = torch.optim.Adam([u_part], lr=0.05)
    for _ in range(40):
        opt_p.zero_grad()
        res_pred = model(u_part)
        energy = torch.mean(torch.sum(res_pred ** 2, dim=-1))
        energy.backward()
        opt_p.step()
        with torch.no_grad():
            u_part.clamp_(-1.0, 1.0)

    u_opt = u_part.detach().numpy()
    z_seeds = lows + 0.5 * (u_opt + 1.0) * (highs - lows)
    return z_seeds
