"""
案例名称：“码”解奥秘：Python“三库”联动解析DNA序列信息熵特征
适用单元：Unit 10 (NumPy), Unit 11 (Pandas), Unit 12 (Matplotlib)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 第一阶段：NumPy 高性能计算 (支撑 Unit 10)
# ==========================================

# 【AI 辅助环节 1】：提示词 - "请利用 NumPy 编写一个向量化的香农熵计算函数，避免使用 Python 原生循环"
def calculate_shannon_entropy(sequence_array):
    """
    计算 DNA 序列的信息熵 (H)
    符合 LO2 能力目标：运用计算思维优化算法性能 
    """
    # 获取碱基种类及其出现频数
    _, counts = np.unique(sequence_array, return_counts=True)
    # 计算概率分布 P(xi)
    probs = counts / len(sequence_array)
    # 核心公式：H = -∑ P(xi) * log2(P(xi))
    return -np.sum(probs * np.log2(probs))

# ==========================================
# 第二阶段：Pandas 数据流管理 (支撑 Unit 11)
# ==========================================

# 1. 模拟实验数据 (模拟真实科研中的基因组片段)
# 设计逻辑：前段为随机高复杂度区，中段为端粒重复序列（低熵区），后段为特征分布区
np.random.seed(42)
bases = np.array(['A', 'T', 'G', 'C'])
high_complexity = np.random.choice(bases, 500)
low_complexity = np.repeat(['A', 'G'], 100) # 模拟重复序列 [cite: 9]
full_sequence = np.concatenate([high_complexity, low_complexity, high_complexity])

# 2. 构建滑动窗口分析流程
# 【AI 辅助环节 2】：提示词 - "如何使用 Pandas 的滚动窗口或 iloc 高效切分 NumPy 数组并计算特征？"
window_size = 50
step = 10
entropy_list = []

for i in range(0, len(full_sequence) - window_size, step):
    window_data = full_sequence[i : i + window_size]
    # 调用 NumPy 函数进行特征提取
    h_val = calculate_shannon_entropy(window_data)
    entropy_list.append({"Position": i, "Entropy": h_val})

# 将结果封装为 DataFrame，便于后续分析与导出 
df_results = pd.DataFrame(entropy_list)

# ==========================================
# 第三阶段：Matplotlib 科学可视化 (支撑 Unit 12)
# ==========================================

# 【AI 辅助环节 3】：提示词 - "请为 DNA 熵值分析生成一个双子图画布，
# 要求上图显示碱基分布密度，下图显示熵值曲线，并适配科研论文风格"

plt.style.use('seaborn-v0_8-whitegrid') # 选用严谨的绘图风格
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# 图表 1：碱基占比统计 (使用 Pandas 滚动计数)
# 模拟 GC 含量波动，体现生信分析核心指标
gc_content = [(np.sum((full_sequence[i:i+window_size] == 'G') | 
                      (full_sequence[i:i+window_size] == 'C')) / window_size) 
              for i in range(0, len(full_sequence) - window_size, step)]
ax1.fill_between(df_results["Position"], gc_content, color='forestgreen', alpha=0.4, label='GC Content %')
ax1.set_title("DNA Structural Feature Analysis (GC Content vs. Entropy)", fontsize=14, pad=15)
ax1.legend(loc='upper right')
ax1.set_ylabel("Density / Ratio")

# 图表 2：信息熵分布曲线
ax2.plot(df_results["Position"], df_results["Entropy"], color='navy', linewidth=2, label='Shannon Entropy (H)')
# 标注低复杂度区域 (思政融入：引导学生观察规律，培养严谨态度 )
ax2.annotate('Low Complexity Repeat Region', xy=(550, 0.4), xytext=(700, 0.8),
             arrowprops=dict(facecolor='black', shrink=0.05), fontsize=10, color='red')

ax2.set_xlabel("Sequence Coordinate (bp)", fontsize=12)
ax2.set_ylabel("Information Entropy (bits)", fontsize=12)
ax2.set_ylim(0, 2.2) # DNA 最高熵为 2.0 (log2(4))
ax2.legend(loc='upper right')

# 最终优化与输出
plt.tight_layout()
# plt.savefig("DNA_Entropy_Analysis.png", dpi=300) # 建议学生保存为高分辨率图片
plt.show()

print("实验任务完成：已生成基于滑动窗口的序列特征看板。")