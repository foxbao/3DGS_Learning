
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = "cpu"

# ------------------------------
# 3D Gaussian
# ------------------------------
class Gaussian3D(nn.Module):
    def __init__(self):
        super().__init__()

        # 初始化在画面中央附近（关键！）
        self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 2.5]))

        # 像素级可见大小
        self.log_scale = nn.Parameter(torch.log(torch.tensor([0.15, 0.15])))

        # 不透明度
        self.alpha = nn.Parameter(torch.tensor(5.0))

        # 固定红色
        self.color = torch.tensor([1.0, 0.0, 0.0])

    def project(self, f, cx, cy):
        X, Y, Z = self.mean
        x = f * X / Z + cx
        y = f * Y / Z + cy
        sx, sy = torch.exp(self.log_scale) * f / Z
        return x, y, sx, sy, Z


# ------------------------------
# Gaussian splatting
# ------------------------------
def splat(image, g, f=300):
    H, W, _ = image.shape
    cx, cy = W // 2, H // 2

    x0, y0, sx, sy, _ = g.project(f, cx, cy)

    yy, xx = torch.meshgrid(
        torch.arange(H),
        torch.arange(W),
        indexing="ij"
    )

    dx = xx - x0
    dy = yy - y0

    weight = torch.exp(
        -(dx**2 / (2 * sx**2 + 1e-6) +
          dy**2 / (2 * sy**2 + 1e-6))
    )

    a = torch.sigmoid(g.alpha) * weight
    a = a.unsqueeze(-1)

    return image * (1 - a) + a * g.color


def render(gaussians, H=128, W=128):
    image = torch.zeros(H, W, 3)
    for g in gaussians:
        image = splat(image, g)
    return image


# ------------------------------
# Target image (red square)
# ------------------------------
target = torch.zeros(128, 128, 3)
target[40:88, 40:88, 0] = 1.0


# ------------------------------
# Multiple Gaussians
# ------------------------------
num_gaussians = 12
gaussians = [Gaussian3D() for _ in range(num_gaussians)]

# 给每个高斯一个不同初始位置
for i, g in enumerate(gaussians):
    g.mean.data[0] += (i % 4 - 1.5) * 0.15
    g.mean.data[1] += (i // 4 - 1.5) * 0.15

params = []
for g in gaussians:
    params += list(g.parameters())

optimizer = torch.optim.Adam(params, lr=0.05)

# ------------------------------
# Training
# ------------------------------
for step in range(500):
    optimizer.zero_grad()
    img = render(gaussians)
    loss = ((img - target) ** 2).mean()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"step {step}, loss {loss.item():.4f}")

# ------------------------------
# Visualization
# ------------------------------
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.title("Target")
plt.imshow(target.numpy())
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Rendered (3DGS)")
plt.imshow(img.detach().numpy())
plt.axis("off")

plt.show()
