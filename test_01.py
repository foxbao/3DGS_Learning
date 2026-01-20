import numpy as np
import matplotlib.pyplot as plt
class Gaussian3D:
    def __init__(self,mean,sigma,color,alpha):
        self.mean=np.array(mean)
        self.sigma=sigma
        self.color=np.array(color)
        self.alpha=alpha
        
def project_point(point_3d, f=500, cx=320, cy=240):
    X, Y, Z = point_3d
    if Z <= 0:
        return None
    x = f * X / Z + cx
    y = f * Y / Z + cy
    return int(x), int(y)

def splat_gaussian(image,center,sigma,color,alpha):
    h,w,_=image.shape
    cx, cy = center
    radius = int(3 * sigma)
    
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x = cx + dx
            y = cy + dy
            if x < 0 or x >= w or y < 0 or y >= h:
                continue
            weight = np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
            a = alpha * weight

            image[y, x] = (1 - a) * image[y, x] + a * color
    
# image canvas
H, W = 480, 640
image = np.zeros((H, W, 3), dtype=np.float32)

# define some 3D Gaussians
gaussians = [
    Gaussian3D([0.0, 0.0, 3.0], 6, [1.0, 0.0, 0.0], 0.8),
    Gaussian3D([0.5, 0.2, 4.0], 5, [0.0, 1.0, 0.0], 0.8),
    Gaussian3D([-0.4, -0.3, 2.5], 7, [0.0, 0.0, 1.0], 0.8),
]

# depth sort (important!)
gaussians.sort(key=lambda g: g.mean[2], reverse=True)

# render
for g in gaussians:
    pt = project_point(g.mean)
    if pt is not None:
        splat_gaussian(image, pt, g.sigma, g.color, g.alpha)
        
# show
plt.imshow(np.clip(image, 0, 1))
plt.axis("off")
plt.show()
