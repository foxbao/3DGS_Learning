import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ------------------------------
# Device
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

# ------------------------------
# Gaussian3D with SH(1st order) color
# ------------------------------
class Gaussian3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 2.5], device=device))
        self.log_scale = nn.Parameter(torch.log(torch.tensor([0.12, 0.12], device=device)))
        self.alpha = nn.Parameter(torch.tensor(6.0, device=device))
        # SH(1阶) 颜色参数: shape [3,4] (RGB x 1+c1,c2,c3)
        self.sh = nn.Parameter(torch.randn(3, 4, device=device) * 0.5)

    def project(self, f, cx, cy, cam_pos=torch.zeros(3, device=device)):
        X, Y, Z = self.mean - cam_pos
        x = f * X / Z + cx
        y = f * Y / Z + cy
        sx, sy = torch.exp(self.log_scale) * f / Z
        return x, y, sx, sy, Z

    def get_color(self, cam_pos=torch.zeros(3, device=device)):
        view_dir = self.mean - cam_pos
        view_dir = view_dir / (view_dir.norm() + 1e-6)
        sh = self.sh  # shape [3,4]
        color = sh[:,0] + sh[:,1]*view_dir[0] + sh[:,2]*view_dir[1] + sh[:,3]*view_dir[2]
        color = torch.sigmoid(color)  # clamp 0-1
        return color

# ------------------------------
# Splat & Render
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

    weight = torch.exp(-(dx**2 / (2*sx**2 + 1e-6) + dy**2 / (2*sy**2 + 1e-6)))
    a = torch.sigmoid(g.alpha) * weight
    a = a.unsqueeze(-1)
    # SH color
    color = g.get_color(cam_pos)
    # additive blending保持黑色背景
    return image + (1 - image) * a * color

def render(gaussians, H=128, W=128, cam_pos=torch.zeros(3, device=device)):
    image = torch.zeros(H, W, 3, device=device)
    for g in gaussians:
        image = splat(image, g, cam_pos=cam_pos)
    return torch.clamp(image, 0.0, 1.0)

# ------------------------------
# Multi-view Targets
# ------------------------------
target1 = torch.zeros(128, 128, 3, device=device)
target1[40:88, 40:88, 1] = 1.0
target2 = torch.zeros(128, 128, 3, device=device)
target2[42:90, 36:84, 1] = 1.0
targets = [target1, target2]

# ------------------------------
# Camera positions
# ------------------------------
cam_positions = [torch.tensor([0.0,0.0,0.0], device=device),
                 torch.tensor([0.2,0.0,0.0], device=device)]

# ------------------------------
# Create Gaussians
# ------------------------------
num_gaussians = 12
gaussians = [Gaussian3D() for _ in range(num_gaussians)]
for i, g in enumerate(gaussians):
    g.mean.data[0] += (i % 4 - 1.5) * 0.15
    g.mean.data[1] += (i // 4 - 1.5) * 0.15

params = [p for g in gaussians for p in g.parameters()]
optimizer = torch.optim.Adam(params, lr=0.05)

# ------------------------------
# Training loop (multi-view)
# ------------------------------
for step in range(500):
    optimizer.zero_grad()
    loss = 0.0
    for cam_pos, target in zip(cam_positions, targets):
        img = render(gaussians, cam_pos=cam_pos)
        loss += ((img - target)**2).mean()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"step {step}, loss {loss.item():.4f}")

# ------------------------------
# Visualization
# ------------------------------
fig = plt.figure(figsize=(18,6))

# 左右视角
for i, cam_pos in enumerate(cam_positions):
    # Target
    plt.subplot(3, len(cam_positions), i+1)
    plt.imshow(targets[i].cpu().numpy())
    plt.title(f"Target View {i+1}")
    plt.axis("off")

    # Render
    plt.subplot(3, len(cam_positions), i+1+len(cam_positions))
    img = render(gaussians, cam_pos=cam_pos)
    plt.imshow(img.detach().cpu().numpy())
    plt.title(f"Render View {i+1} (SH)")
    plt.axis("off")

# 3D Gaussians
ax = fig.add_subplot(3, len(cam_positions), 2*len(cam_positions)+1, projection='3d')
for g in gaussians:
    x, y, z = g.mean.detach().cpu().numpy()
    ax.scatter(x, y, z, s=300, c='r', alpha=0.6)
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title('3D Gaussians (small spheres)')
ax.view_init(elev=30, azim=45)

plt.show()
