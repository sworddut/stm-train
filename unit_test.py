import numpy as np
from libs.dataset.transform import TrainTransform  # 确保路径正确

# 创建 4 通道的 RGBA 测试图片
height, width = 92, 160
img_array = np.random.randint(0, 256, (height, width, 4), dtype=np.uint8)  # (92, 160, 4)

# 创建一个假的 annos，确保它是 NumPy 数组
annos = [np.zeros((height, width, 1), dtype=np.uint8)]  # (92, 160, 1)

# 打印输入数据形状
print(f"Original image shape: {img_array.shape}")  # 应该是 (92, 160, 4)
print(f"Original annos shape: {annos[0].shape}")  # 应该是 (92, 160, 1)

# 创建 Transform 实例
input_size = (92, 160)  # 这里要和 `TrainTransform(size)` 里的 size 对应
transform = TrainTransform(size=input_size)

# 测试 Transform
try:
    img_transformed, annos_transformed = transform([img_array], annos)
    print(f"Transformed image shape: {img_transformed.shape}")  # 观察输出形状
    print(f"Transformed annos shape: {annos_transformed[0].shape}")  # 观察 annos 形状
except Exception as e:
    print(f"Error during transformation: {e}")
