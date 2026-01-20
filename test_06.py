import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 3D plot support

# ------------------------------
# Device
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

torch.manual_seed(0)

# ------------------------------
# Gaussian3D
# ------------------------------
class Gaussian3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 2.5], device=device))
        self.log_scale = nn.Parameter(torch.log(torch.tensor([0.15, 0.15], device=device)))
        self.alpha = nn.Parameter(torch.tensor(5.0, device=device))
        self.color = torch.tensor([1.0, 0.0, 0.0], device=device)

# ------------------------------
# Create multiple Gaussians
# ------------------------------
num_gaussians = 12
gaussians = [Gaussian3D() for _ in range(num_gaussians)]

for i, g in enumerate(gaussians):
    g.mean.data[0] += (i % 4 - 1.5) * 0.15
    g.mean.data[1] += (i // 4 - 1.5) * 0.15

# ------------------------------
# 3D Visualization
# ------------------------------
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

for g in gaussians:
    x, y, z = g.mean.detach().cpu().numpy()
    # 球大小可以用 scale 或 alpha 表示
    sx, sy = torch.exp(g.log_scale).detach().cpu().numpy()
    ax.scatter(x, y, z, s=300, c='r', alpha=0.6)  # s=点大小, alpha=透明度

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Gaussians Position (small spheres)')

# 调整视角，方便观察
ax.view_init(elev=30, azim=45)

plt.show()
