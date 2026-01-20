import numpy as np
import matplotlib.pyplot as plt

H, W = 480, 640
image = np.zeros((H, W, 3), dtype=np.float32)

f = 500
cx, cy = W // 2, H // 2

class Gaussian3D:
    def __init__(self, mean, scale_xyz, color, alpha):
        self.mean = np.array(mean)          # (3,)
        self.scale = np.array(scale_xyz)    # (3,)
        self.color = np.array(color)
        self.alpha = alpha

def project_gaussian(g):
    X, Y, Z = g.mean
    if Z <= 0:
        return None

    x = f * X / Z + cx
    y = f * Y / Z + cy

    # depth-aware size (VERY important)
    sx = g.scale[0] * f / Z
    sy = g.scale[1] * f / Z

    return int(x), int(y), sx, sy, Z

def splat_ellipse(img, cx, cy, sx, sy, color, alpha):
    h, w, _ = img.shape
    rx, ry = int(3 * sx), int(3 * sy)

    for dx in range(-rx, rx + 1):
        for dy in range(-ry, ry + 1):
            x = cx + dx
            y = cy + dy
            if x < 0 or x >= w or y < 0 or y >= h:
                continue

            wgt = np.exp(
                -(dx**2 / (2 * sx**2) + dy**2 / (2 * sy**2))
            )
            a = alpha * wgt
            img[y, x] = (1 - a) * img[y, x] + a * color

# define scene
gaussians = [
    Gaussian3D([0.0, 0.0, 2.5], [0.05, 0.08, 0.05], [1, 0, 0], 0.9),
    Gaussian3D([0.4, 0.2, 4.0], [0.08, 0.04, 0.05], [0, 1, 0], 0.9),
    Gaussian3D([-0.3, -0.2, 3.0], [0.06, 0.06, 0.05], [0, 0, 1], 0.9),
]

# project + sort by depth
proj = []
for g in gaussians:
    p = project_gaussian(g)
    if p is not None:
        proj.append((p, g))

proj.sort(key=lambda x: x[0][4], reverse=True)

# render
for (x, y, sx, sy, z), g in proj:
    splat_ellipse(image, x, y, sx, sy, g.color, g.alpha)

plt.imshow(np.clip(image, 0, 1))
plt.axis("off")
plt.show()
