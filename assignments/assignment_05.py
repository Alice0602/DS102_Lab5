"""
Assignment 5: GMM for Image Background Filtering.

Use the Gaussian Mixture Model to filter out background of a given image.
"""

import numpy as np
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

# Add parent directory to path
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

# Import your custom Gaussian Mixture Model
from src.gaussian_mixture import GaussianMixture
from utils.visualization import ensure_output_dir


def remove_background_gmm(image_path, n_clusters=6, spatial_weight=0.005, target_coord=None):
    # 1. Load the image and convert to a numpy array
    print("Loading image...")
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img)
    h, w, _ = img_np.shape

    # 2. Downsample for training to save RAM and compute time
    scale_factor = 0.2
    small_img = img.resize((int(w * scale_factor), int(h * scale_factor)))
    small_img_np = np.array(small_img)
    h_s, w_s, _ = small_img_np.shape

    # --- BỔ SUNG TỌA ĐỘ (X, Y) ---
    x_s, y_s = np.meshgrid(np.linspace(0, 1, w_s), np.linspace(0, 1, h_s))
    rgb_train = small_img_np.reshape(-1, 3) / 255.0
    xy_train = np.column_stack((x_s.flatten(), y_s.flatten()))
    
    X_train = np.hstack((rgb_train, xy_train * spatial_weight))

    x_f, y_f = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    rgb_full = img_np.reshape(-1, 3) / 255.0
    xy_full = np.column_stack((x_f.flatten(), y_f.flatten()))
    X_full = np.hstack((rgb_full, xy_full * spatial_weight))

    # 3. Fit the custom Gaussian Mixture Model
    print(f"Fitting GMM with {n_clusters} clusters...")
    gmm = GaussianMixture(n_clusters=n_clusters, max_iter=50, random_state=42)
    gmm.fit(X_train)

    # 4. Predict clusters on the full-resolution image
    print("Predicting clusters...")
    labels = gmm.predict(X_full)
    segmented = labels.reshape(h, w)

    # 5. KẾT HỢP CẢ 2 PHƯƠNG PHÁP XÓA NỀN
    # Khởi tạo mask giữ lại toàn bộ ảnh (True = Foreground)
    mask = np.ones((h, w), dtype=bool)
    
    # 5.1. BƯỚC 1: Xóa theo Heuristic màu sắc (General Background)
    print("Applying color heuristic for general background...")
    bg_clusters = []
    means = gmm.means_
    for k in range(n_clusters):
        r, g, b = means[k, 0], means[k, 1], means[k, 2]
        if g > r * 1.15 and g > b * 1.15:
            bg_clusters.append(k)
            
    if not bg_clusters:
        green_ratios = means[:, 1] / (means[:, 0] + means[:, 2] + 1e-6)
        bg_clusters = np.argsort(green_ratios)[-2:].tolist()
        
    print(f"Identified general background clusters: {bg_clusters}")
    # Khoét mask dựa trên các cụm nền chung
    for bg_c in bg_clusters:
        mask = mask & (segmented != bg_c)

    # 5.2. BƯỚC 2: Xóa thêm vùng cụ thể bằng tọa độ (Surgical Strike)
    if target_coord is not None:
        tx, ty = target_coord
        if 0 <= tx < w and 0 <= ty < h:
            target_cluster = segmented[ty, tx]
            print(f"Targeting specific region at (x={tx}, y={ty}) in Cluster ID: {target_cluster}")
            
            # Thuật toán Loang màu (DFS) thuần túy
            region_mask = np.zeros((h, w), dtype=bool)
            stack = [(ty, tx)]
            region_mask[ty, tx] = True
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            
            while stack:
                cy, cx = stack.pop()
                for dy, dx in directions:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        if not region_mask[ny, nx] and segmented[ny, nx] == target_cluster:
                            region_mask[ny, nx] = True
                            stack.append((ny, nx))
            
            print("Specific region isolated. Removing it from the mask...")
            # Tiếp tục khoét thêm vùng này khỏi mask hiện tại
            mask[region_mask] = False
        else:
            print("Warning: Target coordinate is out of bounds! Skipping specific region removal.")

    # 6. TẠO 2 BẢN NỀN ĐEN VÀ TRẮNG
    print("Applying backgrounds...")
    result_img_black = np.zeros_like(img_np)
    for i in range(3):  
        result_img_black[:, :, i] = img_np[:, :, i] * mask

    result_img_white = np.ones_like(img_np) * 255 
    for i in range(3):  
        result_img_white[:, :, i] = np.where(mask, img_np[:, :, i], 255)

    # 7. TRỰC QUAN HÓA (4 ẢNH)
    print("Generating visualization...")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    axes[0].imshow(img_np)
    if target_coord is not None and 0 <= tx < w and 0 <= ty < h:
        axes[0].plot(tx, ty, 'rx', markersize=10, markeredgewidth=2)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(segmented, cmap='tab20')
    axes[1].set_title(f"GMM Clusters (n={n_clusters})")
    axes[1].axis('off')

    axes[2].imshow(result_img_black)
    axes[2].set_title("Background Filtered (Black)")
    axes[2].axis('off')

    axes[3].imshow(result_img_white)
    axes[3].set_title("Background Filtered (White)")
    axes[3].axis('off')

    plt.tight_layout()
    # Save figure to outputs
    output_dir = ensure_output_dir()
    filepath = output_dir / "assignment_05_background_filter.png"
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.show()

    return result_img_black, result_img_white

if __name__ == "__main__":
    # Điền tọa độ (x, y) của mảng cỏ nhiễu bạn muốn xóa thêm
    img_black, img_white = remove_background_gmm(
        'data/cow.jpg', 
        n_clusters=9,
        spatial_weight=0.001,
        target_coord=(25, 150) 
    )