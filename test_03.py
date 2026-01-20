import torch
import torch.nn as nn
import matplotlib.pyplot as plt
class Gaussian3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 3.0]))
        # self.mean = nn.Parameter(torch.tensor([0.0, 0.0, 2.0]))
        self.log_scale = nn.Parameter(torch.log(torch.tensor([0.15, 0.15])))

        self.color = nn.Parameter(torch.rand(3))
        self.alpha = nn.Parameter(torch.tensor(0.5))
        
    def project(self, f, cx, cy):
        X, Y, Z = self.mean
        x = f * X / Z + cx
        y = f * Y / Z + cy
        scale = torch.exp(self.log_scale) * f / Z
        return x, y, scale[0], scale[1], Z
    
def splat(image, g, f=500):
    H, W, _ = image.shape
    cx, cy = W // 2, H // 2

    x0, y0, sx, sy, _ = g.project(f, cx, cy)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=image.device),
        torch.arange(W, device=image.device),
        indexing="ij"
    )

    dx = xx - x0
    dy = yy - y0

    weight = torch.exp(
        -(dx**2 / (2 * sx**2) + dy**2 / (2 * sy**2))
    )

    a = torch.sigmoid(g.alpha) * weight.unsqueeze(-1)
    color = torch.sigmoid(g.color)

    return image * (1 - a) + a * color

def render(gaussians, H=128, W=128):
    image = torch.zeros(H, W, 3, device=next(gaussians[0].parameters()).device)
    for g in sorted(gaussians, key=lambda g: g.mean[2], reverse=True):
        image = splat(image, g)
    return image

target = torch.zeros(128, 128, 3)
target[40:80, 40:80, 0] = 1.0   # 一个红色方块


gaussians = [Gaussian3D() for _ in range(3)]
params = []
for g in gaussians:
    params += list(g.parameters())

optimizer = torch.optim.Adam(params, lr=0.05)

for step in range(200):
    optimizer.zero_grad()
    img = render(gaussians)
    loss = ((img - target) ** 2).mean()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"step {step}, loss {loss.item():.4f}")
        
        
plt.subplot(1,2,1)
plt.title("Target")
plt.imshow(target.numpy())
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Rendered")
plt.imshow(img.detach().numpy())
plt.axis("off")
plt.show()