import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ------------------------------
# Device setup
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

torch.manual_seed(0)

# ------------------------------
# 3D Gaussian primitive
# ------------------------------
class Gaussian3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 2.5], device=device))
        self.log_scale = nn.Parameter(torch.log(torch.tensor([0.15, 0.15], device=device)))
        self.alpha = nn.Parameter(torch.tensor(5.0, device=device))
        self.color = torch.tensor([1.0, 0.0, 0.0], device=device)  # 固定红色

    def project(self, f, cx, cy, cam_pos=torch.zeros(3, device=device)):
        X, Y, Z = self.mean - cam_pos
        x = f * X / Z + cx
        y = f * Y / Z + cy
        sx, sy = torch.exp(self.log_scale) * f / Z
        return x, y, sx, sy, Z

# ------------------------------
# Gaussian splatting
# ------------------------------
def splat(image, g, f=300, cam_pos=torch.zeros(3, device=device)):
    H, W, _ = image.shape
    cx, cy = W // 2, H // 2

    x0, y0, sx, sy, _ = g.project(f, cx, cy, cam_pos)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij"
    )

    dx = xx - x0
    dy = yy - y0

    weight = torch.exp(
        -(dx**2 / (2 * sx**2 + 1e-6) + dy**2 / (2 * sy**2 + 1e-6))
    )

    a = torch.sigmoid(g.alpha) * weight
    a = a.unsqueeze(-1)

    return image * (1 - a) + a * g.color

def render(gaussians, H=128, W=128, cam_pos=torch.zeros(3, device=device)):
    image = torch.zeros(H, W, 3, device=device)
    for g in gaussians:
        image = splat(image, g, cam_pos=cam_pos)
    return image

# ------------------------------
# Target images (红色方块)
# ------------------------------
target1 = torch.zeros(128, 128, 3, device=device)
target1[40:88, 40:88, 0] = 1.0

target2 = torch.zeros(128, 128, 3, device=device)
target2[42:90, 36:84, 0] = 1.0

targets = [target1, target2]

# ------------------------------
# Create Gaussians
# ------------------------------
num_gaussians = 12
gaussians = [Gaussian3D() for _ in range(num_gaussians)]

# 初始化高斯不同位置
for i, g in enumerate(gaussians):
    g.mean.data[0] += (i % 4 - 1.5) * 0.15
    g.mean.data[1] += (i // 4 - 1.5) * 0.15

params = []
for g in gaussians:
    params += list(g.parameters())

optimizer = torch.optim.Adam(params, lr=0.05)

# ------------------------------
# Camera positions for two views
# ------------------------------
cam_positions = [
    torch.tensor([0.0,0.0,0.0], device=device),
    torch.tensor([0.2,0.0,0.0], device=device)
]

# ------------------------------
# Training loop (multi-view, GPU)
# ------------------------------
for step in range(500):
    optimizer.zero_grad()
    loss = 0.0
    for cam_pos, target in zip(cam_positions, targets):
        img = render(gaussians, cam_pos=cam_pos)
        loss += ((img - target) ** 2).mean()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"step {step}, loss {loss.item():.4f}")

# ------------------------------
# Visualization
# ------------------------------
plt.figure(figsize=(10,5))
for i, cam_pos in enumerate(cam_positions):
    plt.subplot(1,2,i+1)
    img = render(gaussians, cam_pos=cam_pos)
    plt.title(f"View {i+1}")
    plt.imshow(img.detach().cpu().numpy())
    plt.axis("off")
plt.show()
