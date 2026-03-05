import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 【AI 辅助环节 1】：请求 DeepSeek 生成符合 NumPy 向量化规范的熵计算函数
def calculate_entropy_vectorized(sequence_array):
    """基于 NumPy 的向量化熵计算 (LO2: 提升计算思维)"""
    unique, counts = np.unique(sequence_array, return_counts=True)
    probs = counts / len(sequence_array)
    # 使用 NumPy 的 log2 函数进行高性能计算
    return -np.sum(probs * np.log2(probs))

# 1. 数据准备 (Pandas 模块)
# 模拟一段长 DNA 序列，包含基因编码区（高熵）和端粒重复区（低熵）
raw_data = "ATGC" * 100 + "AAAAA" * 40 + "GCAT" * 80
dna_list = list(raw_data)
# 使用 Pandas 管理序列数据 
df_seq = pd.DataFrame({"Base": dna_list})

# 2. 滑动窗口分析 (NumPy + Pandas 结合)
window_size = 30
step = 5
results = []

for i in range(0, len(df_seq) - window_size, step):
    # Pandas 切片获取子序列
    sub_slice = df_seq["Base"].iloc[i : i + window_size].values
    # NumPy 高性能计算
    entropy = calculate_entropy_vectorized(sub_slice)
    results.append({"Pos": i, "Entropy": entropy})

# 3. 结果整理 (Pandas DataFrame)
df_res = pd.DataFrame(results)

# 【AI 辅助环节 2】：请求 DeepSeek 优化可视化脚本，增加双子图对比
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# 子图1：原始序列示意（Matplotlib 散点图）
color_map = {'A':'red', 'T':'blue', 'G':'green', 'C':'orange'}
ax1.scatter(range(len(dna_list)), [1]*len(dna_list), 
            c=[color_map[b] for b in dna_list], s=2, alpha=0.5)
ax1.set_title("DNA Sequence Pattern Visualization", fontsize=12)
ax1.set_yticks([])

# 子图2：信息熵波动趋势（Matplotlib 折线图）
ax2.plot(df_res["Pos"], df_res["Entropy"], color='black', linewidth=1.5, label='Shannon Entropy')
ax2.fill_between(df_res["Pos"], df_res["Entropy"], color='skyblue', alpha=0.3)
ax2.axhline(y=df_res["Entropy"].mean(), color='red', linestyle='--', label='Average')

# 细节美化与标注 
ax2.set_xlabel("Sequence Position (bp)")
ax2.set_ylabel("Entropy (bits)")
ax2.legend()
plt.tight_layout()
plt.show()