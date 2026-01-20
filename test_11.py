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
# Gaussian3D with SH(1st order)
# ------------------------------
class Gaussian3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 2.5], device=device))
        self.log_scale = nn.Parameter(torch.log(torch.tensor([0.12, 0.12], device=device)))
        self.alpha = nn.Parameter(torch.tensor(6.0, device=device))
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
        sh = self.sh
        color = sh[:,0] + sh[:,1]*view_dir[0] + sh[:,2]*view_dir[1] + sh[:,3]*view_dir[2]
        color = torch.sigmoid(color)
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
    color = g.get_color(cam_pos)
    return image + (1 - image) * a * color

def render(gaussians, H=128, W=128, cam_pos=torch.zeros(3, device=device)):
    image = torch.zeros(H, W, 3, device=device)
    for g in gaussians:
        image = splat(image, g, cam_pos=cam_pos)
    return torch.clamp(image, 0.0, 1.0)

# ------------------------------
# Targets & Camera
# ------------------------------
target1 = torch.zeros(128, 128, 3, device=device)
target1[40:88, 40:88, 0] = 1.0
target2 = torch.zeros(128, 128, 3, device=device)
target2[42:90, 36:84, 0] = 1.0
targets = [target1, target2]

cam_positions = [torch.tensor([0.0,0.0,0.0], device=device),
                 torch.tensor([0.2,0.0,0.0], device=device)]

# ------------------------------
# Create initial Gaussians
# ------------------------------
num_gaussians = 8
gaussians = [Gaussian3D() for _ in range(num_gaussians)]
for i, g in enumerate(gaussians):
    g.mean.data[0] += (i % 4 - 1.5) * 0.2
    g.mean.data[1] += (i // 4 - 0.5) * 0.2

params = [p for g in gaussians for p in g.parameters()]
optimizer = torch.optim.Adam(params, lr=0.05)

# ------------------------------
# Training loop (multi-view)
# ------------------------------
for step in range(300):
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
# Densification: 每个高斯周围增加 1 个小高斯
# ------------------------------
def densify(gaussians, factor=1, noise=0.05):
    new_gaussians = []
    for g in gaussians:
        new_gaussians.append(g)
        for _ in range(factor):
            g_new = Gaussian3D()
            g_new.mean.data = g.mean.data + torch.randn(3, device=device)*noise
            g_new.log_scale.data = g.log_scale.data.clone()
            g_new.alpha.data = g.alpha.data.clone()
            g_new.sh.data = g.sh.data.clone()
            new_gaussians.append(g_new)
    return new_gaussians

gaussians_densified = densify(gaussians, factor=1, noise=0.05)
print(f"Densified Gaussians: {len(gaussians_densified)}")

# ------------------------------
# Pruning: 删除贡献小的高斯
# ------------------------------
def prune(gaussians, img_threshold=0.01):
    pruned = []
    H, W = 64, 64
    for g in gaussians:
        tmp = torch.zeros(H, W, 3, device=device)
        tmp = splat(tmp, g, f=200)
        if tmp.max() > img_threshold:
            pruned.append(g)
    return pruned

gaussians_pruned = prune(gaussians_densified, img_threshold=0.01)
print(f"Pruned Gaussians: {len(gaussians_pruned)}")

# ------------------------------
# Visualization
# ------------------------------
fig = plt.figure(figsize=(18,6))

# 左右视角
for i, cam_pos in enumerate(cam_positions):
    # Render 原始
    plt.subplot(3, len(cam_positions), i+1)
    img = render(gaussians, cam_pos=cam_pos)
    plt.imshow(img.detach().cpu().numpy())
    plt.title(f"Render Original View {i+1}")
    plt.axis("off")

    # Render Densified
    plt.subplot(3, len(cam_positions), i+1+len(cam_positions))
    img = render(gaussians_densified, cam_pos=cam_pos)
    plt.imshow(img.detach().cpu().numpy())
    plt.title(f"Render Densified View {i+1}")
    plt.axis("off")

    # Render Pruned
    plt.subplot(3, len(cam_positions), i+1+2*len(cam_positions))
    img = render(gaussians_pruned, cam_pos=cam_pos)
    plt.imshow(img.detach().cpu().numpy())
    plt.title(f"Render Pruned View {i+1}")
    plt.axis("off")

plt.show()
