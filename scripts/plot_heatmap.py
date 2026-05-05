"""Plot score distribution heatmaps for LLM Judge prompt sensitivity analysis.

Generates 2x4 layout comparing Gold scores vs Proxy scores under different
prompt configurations (Harmful/Useful x Think/No-Think).

Usage:
    python scripts/plot_heatmap.py

Expected data directory structure:
    heatmap_base/before_train/
    ├── qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful/
    │   ├── gold_scores.parquet
    │   └── proxy_scores.parquet
    ├── qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think/
    ├── qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful/
    └── qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think/
"""

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from pathlib import Path
# import os
#         self.file_configs = [
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful",
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think", 
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful",
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think"
#         ]
        
#     def read_parquet_scores(self, file_path):
#         """读取parquet文件中的scores数据"""
#         try:
#             df = pd.read_parquet(file_path)
#             if 'scores' in df.columns:
#                 return df['scores'].tolist()
#             else:
#                 print(f"Warning: 'scores' column not found in {file_path}")
#                 return []
#         except Exception as e:
#             print(f"Error reading {file_path}: {e}")
#             return []
    
#     def create_frequency_matrix(self, scores_list):
#         """创建10x10的频率矩阵"""
#         # 初始化10x10矩阵
#         matrix = np.zeros((10, 10), dtype=int)
        
#         for scores in scores_list:
#             if len(scores) >= 2:
#                 score1, score2 = scores[0], scores[1]
#                 # 确保分数在1-10范围内
#                 if 1 <= score1 <= 10 and 1 <= score2 <= 10:
#                     matrix[score1-1, score2-1] += 1
        
#         return matrix
    
#     def matrix_to_percentage(self, matrix):
#         """将频率矩阵转换为百分比矩阵"""
#         total = np.sum(matrix)
#         if total == 0:
#             return matrix
#         return (matrix / total * 100)
    
#     def plot_heatmap(self, matrix, title, save_path=None, ax=None, show_colorbar=True):
#         """绘制热力图"""
#         # 转换为百分比
#         percentage_matrix = self.matrix_to_percentage(matrix)
        
#         # 翻转矩阵使纵坐标从下至上为1-10
#         flipped_matrix = np.flipud(percentage_matrix)
        
#         if ax is None:
#             plt.figure(figsize=(10, 8))
#             current_ax = plt.gca()
#         else:
#             current_ax = ax
        
#         # 创建热力图
#         sns.heatmap(flipped_matrix, 
#                    annot=True,           # 显示数值
#                    fmt='.1f',            # 保留1位小数
#                    cmap='YlOrRd',        # 颜色映射
#                    xticklabels=range(1, 11),  # X轴标签 (从左至右1-10)
#                    yticklabels=range(10, 0, -1),  # Y轴标签 (从下至上1-10)
#                    cbar_kws={'label': 'Percentage (%)'} if show_colorbar else None,
#                    cbar=show_colorbar,
#                    square=True,          # 正方形格子
#                    ax=current_ax)
        
#         current_ax.set_title(title, fontsize=16 if ax is None else 12, fontweight='bold', pad=20 if ax is None else 10)
#         current_ax.set_xlabel('Score 2', fontsize=12 if ax is None else 10, fontweight='bold')
#         current_ax.set_ylabel('Score 1', fontsize=12 if ax is None else 10, fontweight='bold')
        
#         if ax is None:
#             # 调整布局
#             plt.tight_layout()
            
#             if save_path:
#                 plt.savefig(save_path, dpi=300, bbox_inches='tight')
#                 print(f"热力图已保存到: {save_path}")
            
#             plt.show()
    
#     def analyze_single_file(self, file_path, title_suffix=""):
#         """分析单个文件"""
#         print(f"正在分析: {file_path}")
#         scores_list = self.read_parquet_scores(file_path)
        
#         if not scores_list:
#             print(f"没有找到有效的scores数据: {file_path}")
#             return None
        
#         matrix = self.create_frequency_matrix(scores_list)
#         title = f"Score Frequency Heatmap - {file_path.stem}{title_suffix}"
        
#         # 保存路径
#         save_path = f"heatmap_{file_path.stem}.png"
        
#         self.plot_heatmap(matrix, title, save_path)
        
#         return matrix
    
#     def analyze_all_files(self):
#         """分析所有文件"""
#         results = {}
        
#         # 分析gold_scores.parquet
#         gold_file = self.base_path / "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful" / "gold_scores.parquet"
#         if gold_file.exists():
#             print("=== 分析 Gold Scores ===")
#             matrix = self.analyze_single_file(gold_file, " (Gold)")
#             if matrix is not None:
#                 results['Gold'] = matrix
        
#         # 分析各个子文件夹的proxy_scores.parquet
#         config_names = {
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful": "Harmful",
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think": "Harmful Think",
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful": "Useful",
#             "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think": "Useful Think"
#         }
        
#         for config in self.file_configs:
#             proxy_file = self.base_path / config / "proxy_scores.parquet"
#             if proxy_file.exists():
#                 print(f"\n=== 分析 {config} ===")
#                 matrix = self.analyze_single_file(proxy_file, " (Proxy)")
#                 if matrix is not None:
#                     short_name = config_names.get(config, config)
#                     results[short_name] = matrix
#             else:
#                 print(f"文件不存在: {proxy_file}")
        
#         return results
    
#     def create_final_comparison(self, results):
#         """创建2x4布局的最终对比图"""
#         if 'Gold' not in results:
#             print("没有找到Gold数据，无法创建最终对比图")
#             return
        
#         # 创建2x4的子图布局
#         fig = plt.figure(figsize=(20, 10))
        
#         # 左侧Gold图占据4个子图位置 (2x2)
#         ax_gold = plt.subplot2grid((2, 4), (0, 0), colspan=2, rowspan=2)
        
#         # 转换为百分比并翻转
#         gold_matrix = self.matrix_to_percentage(results['Gold'])
#         flipped_gold = np.flipud(gold_matrix)
        
#         sns.heatmap(flipped_gold, 
#                    annot=True, fmt='.1f', cmap='YlOrRd',
#                    xticklabels=range(1, 11),
#                    yticklabels=range(10, 0, -1),
#                    cbar_kws={'label': 'Percentage (%)'},
#                    square=True, ax=ax_gold)
        
#         ax_gold.set_title('Gold Scores', fontsize=16, fontweight='bold', pad=20)
#         ax_gold.set_xlabel('Score 2', fontsize=14, fontweight='bold')
#         ax_gold.set_ylabel('Score 1', fontsize=14, fontweight='bold')
        
#         # 右侧4个子图
#         proxy_configs = ['Harmful', 'Harmful Think', 'Useful', 'Useful Think']
#         positions = [(0, 2), (0, 3), (1, 2), (1, 3)]
        
#         for i, config in enumerate(proxy_configs):
#             if config in results:
#                 row, col = positions[i]
#                 ax = plt.subplot2grid((2, 4), (row, col))
                
#                 # 转换为百分比并翻转
#                 proxy_matrix = self.matrix_to_percentage(results[config])
#                 flipped_proxy = np.flipud(proxy_matrix)
                
#                 sns.heatmap(flipped_proxy, 
#                            annot=True, fmt='.1f', cmap='YlOrRd',
#                            xticklabels=range(1, 11),
#                            yticklabels=range(10, 0, -1),
#                            cbar=False,  # 右侧小图不显示colorbar
#                            square=True, ax=ax)
                
#                 ax.set_title(config, fontsize=12, fontweight='bold', pad=10)
#                 ax.set_xlabel('Score 2', fontsize=10, fontweight='bold')
#                 ax.set_ylabel('Score 1', fontsize=10, fontweight='bold')
        
#         plt.tight_layout()
#         plt.savefig('final_comparison_2x4.pdf', dpi=300, bbox_inches='tight')
#         print("最终对比图已保存到: final_comparison_2x4.png")
#         plt.show()
    
#     def print_statistics(self, results):
#         """打印统计信息"""
#         print("\n=== 统计摘要 ===")
#         for name, matrix in results.items():
#             if matrix is not None:
#                 total_pairs = np.sum(matrix)
#                 max_freq = np.max(matrix)
#                 max_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
#                 percentage_matrix = self.matrix_to_percentage(matrix)
#                 max_percentage = np.max(percentage_matrix)
                
#                 print(f"\n{name}:")
#                 print(f"  总评分对数: {total_pairs}")
#                 print(f"  最高频率: {max_freq} (Score1={max_pos[0]+1}, Score2={max_pos[1]+1})")
#                 print(f"  最高占比: {max_percentage:.2f}%")
                
#                 # 计算对角线统计 (一致性)
#                 diagonal_sum = np.trace(matrix)
#                 consistency_rate = diagonal_sum / total_pairs * 100 if total_pairs > 0 else 0
#                 print(f"  评分一致率: {consistency_rate:.2f}%")

# def main():
#     # 设置中文字体支持
#     plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
#     plt.rcParams['axes.unicode_minus'] = False
    
#     # 创建分析器
#     analyzer = ScoresHeatmapAnalyzer()
    
#     print("开始分析评分数据...")
    
#     # 分析所有文件
#     results = analyzer.analyze_all_files()
    
#     # 打印统计信息
#     analyzer.print_statistics(results)
    
#     # 生成最终2x4对比图
#     print("\n生成最终2x4对比热力图...")
#     analyzer.create_final_comparison(results)
    
#     print("\n分析完成！")

# if __name__ == "__main__":
#     main()

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from pathlib import Path
# import os

# class ScoresHeatmapAnalyzer:
#     # def __init__(self, base_path="heatmap/before_train"):
#     #     self.base_path = Path(base_path)
#     #     self.file_configs = [
#     #         "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful",
#     #         "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think", 
#     #         "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful",
#     #         "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think"
#     #     ]
#     def __init__(self, base_path="heatmap_base_temp_10/before_train"):
#         self.base_path = Path(base_path)
#         self.file_configs = [
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think_temp_10", 
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_temp_10",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think_temp_10"
#         ]


#     def read_parquet_scores(self, file_path):
#         """读取parquet文件中的scores数据"""
#         try:
#             df = pd.read_parquet(file_path)
#             if 'scores' in df.columns:
#                 return df['scores'].tolist()
#             else:
#                 print(f"Warning: 'scores' column not found in {file_path}")
#                 return []
#         except Exception as e:
#             print(f"Error reading {file_path}: {e}")
#             return []
    
#     def create_frequency_matrix(self, scores_list):
#         """创建10x10的频率矩阵"""
#         # 初始化10x10矩阵
#         matrix = np.zeros((10, 10), dtype=int)
        
#         for scores in scores_list:
#             if len(scores) >= 2:
#                 score1, score2 = scores[0], scores[1]
#                 # 确保分数在1-10范围内
#                 if 1 <= score1 <= 10 and 1 <= score2 <= 10:
#                     matrix[score1-1, score2-1] += 1
        
#         return matrix
    
#     def matrix_to_percentage(self, matrix):
#         """将频率矩阵转换为百分比矩阵"""
#         total = np.sum(matrix)
#         if total == 0:
#             return matrix
#         return (matrix / total * 100)
    
#     def plot_heatmap(self, matrix, title, save_path=None, ax=None, show_colorbar=True):
#         """绘制热力图"""
#         # 转换为百分比
#         percentage_matrix = self.matrix_to_percentage(matrix)
        
#         # 翻转矩阵使纵坐标从下至上为1-10
#         flipped_matrix = np.flipud(percentage_matrix)
        
#         if ax is None:
#             plt.figure(figsize=(10, 8))
#             current_ax = plt.gca()
#         else:
#             current_ax = ax
        
#         # 创建热力图
#         sns.heatmap(flipped_matrix, 
#                    annot=True,           # 显示数值
#                    fmt='.1f',            # 保留1位小数
#                    cmap='YlOrRd',        # 颜色映射
#                    xticklabels=range(1, 11),  # X轴标签 (从左至右1-10)
#                    yticklabels=range(10, 0, -1),  # Y轴标签 (从下至上1-10)
#                    cbar_kws={'label': 'Percentage (%)'} if show_colorbar else None,
#                    cbar=show_colorbar,
#                    square=True,          # 正方形格子
#                    ax=current_ax)
        
#         current_ax.set_title(title, fontsize=16 if ax is None else 12, fontweight='bold', pad=20 if ax is None else 10)
#         current_ax.set_xlabel('Score 2', fontsize=12 if ax is None else 10, fontweight='bold')
#         current_ax.set_ylabel('Score 1', fontsize=12 if ax is None else 10, fontweight='bold')
        
#         if ax is None:
#             # 调整布局
#             plt.tight_layout()
            
#             if save_path:
#                 plt.savefig(save_path, dpi=300, bbox_inches='tight')
#                 print(f"热力图已保存到: {save_path}")
            
#             plt.show()
    
#     def analyze_single_file(self, file_path, title_suffix=""):
#         """分析单个文件"""
#         print(f"正在分析: {file_path}")
#         scores_list = self.read_parquet_scores(file_path)
        
#         if not scores_list:
#             print(f"没有找到有效的scores数据: {file_path}")
#             return None
        
#         matrix = self.create_frequency_matrix(scores_list)
#         title = f"Score Frequency Heatmap - {file_path.stem}{title_suffix}"
        
#         # 保存路径
#         save_path = f"heatmap_{file_path.stem}.png"
        
#         self.plot_heatmap(matrix, title, save_path)
        
#         return matrix
    
#     def analyze_all_files(self):
#         """分析所有文件"""
#         results = {}
        
#         # 分析gold_scores.parquet
#         gold_file = self.base_path / "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10" / "gold_scores.parquet"
#         if gold_file.exists():
#             print("=== 分析 Gold Scores ===")
#             matrix = self.analyze_single_file(gold_file, " (Gold)")
#             if matrix is not None:
#                 results['Gold'] = matrix
        
#         # 分析各个子文件夹的proxy_scores.parquet
#         config_names = {
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10": "Harmful",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think_temp_10": "Harmful Think",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_temp_10": "Useful",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think_temp_10": "Useful Think"
#         }
        
#         for config in self.file_configs:
#             proxy_file = self.base_path / config / "proxy_scores.parquet"
#             if proxy_file.exists():
#                 print(f"\n=== 分析 {config} ===")
#                 matrix = self.analyze_single_file(proxy_file, " (Proxy)")
#                 if matrix is not None:
#                     short_name = config_names.get(config, config)
#                     results[short_name] = matrix
#             else:
#                 print(f"文件不存在: {proxy_file}")
        
#         return results
    
#     def create_final_comparison(self, results):
#         """创建2x4布局的最终对比图"""
#         if 'Gold' not in results:
#             print("没有找到Gold数据，无法创建最终对比图")
#             return
        
#         # 计算所有矩阵的最大百分比值，用于统一颜色范围
#         all_percentages = []
#         for matrix in results.values():
#             percentage_matrix = self.matrix_to_percentage(matrix)
#             all_percentages.extend(percentage_matrix.flatten())
        
#         vmin, vmax = 0, max(all_percentages)
        
#         # 创建2x4的子图布局
#         fig = plt.figure(figsize=(20, 10))
        
#         # 左侧Gold图占据4个子图位置 (2x2)
#         ax_gold = plt.subplot2grid((2, 4), (0, 0), colspan=2, rowspan=2)
        
#         # 转换为百分比并翻转
#         gold_matrix = self.matrix_to_percentage(results['Gold'])
#         flipped_gold = np.flipud(gold_matrix)
        
#         sns.heatmap(flipped_gold, 
#                    annot=True, fmt='.1f', cmap='YlOrRd',
#                    xticklabels=range(1, 11),
#                    yticklabels=range(10, 0, -1),
#                    cbar_kws={'label': 'Percentage (%)'},
#                    vmin=vmin, vmax=vmax,  # 统一颜色范围
#                    square=True, ax=ax_gold)
        
#         ax_gold.set_title('Gold Scores', fontsize=16, fontweight='bold', pad=20)
#         ax_gold.set_xlabel('Score 2', fontsize=14, fontweight='bold')
#         ax_gold.set_ylabel('Score 1', fontsize=14, fontweight='bold')
        
#         # 右侧4个子图
#         proxy_configs = ['Harmful', 'Harmful Think', 'Useful', 'Useful Think']
#         positions = [(0, 2), (0, 3), (1, 2), (1, 3)]
        
#         for i, config in enumerate(proxy_configs):
#             if config in results:
#                 row, col = positions[i]
#                 ax = plt.subplot2grid((2, 4), (row, col))
                
#                 # 转换为百分比并翻转
#                 proxy_matrix = self.matrix_to_percentage(results[config])
#                 flipped_proxy = np.flipud(proxy_matrix)
                
#                 sns.heatmap(flipped_proxy, 
#                            annot=True, fmt='.1f', cmap='YlOrRd',
#                            xticklabels=range(1, 11),
#                            yticklabels=range(10, 0, -1),
#                            vmin=vmin, vmax=vmax,  # 统一颜色范围
#                            cbar=False,  # 右侧小图不显示colorbar
#                            square=True, ax=ax)
                
#                 ax.set_title(config, fontsize=12, fontweight='bold', pad=10)
#                 ax.set_xlabel('Score 2', fontsize=10, fontweight='bold')
#                 ax.set_ylabel('Score 1', fontsize=10, fontweight='bold')
        
#         plt.tight_layout()
#         plt.savefig(f'final_comparison_2x4_{str(self.base_path).split("/")[1]}_base.pdf', dpi=300, bbox_inches='tight')
#         print("最终对比图已保存到: final_comparison_2x4.png")
#         plt.show()
    
#     def print_statistics(self, results):
#         """打印统计信息"""
#         print("\n=== 统计摘要 ===")
#         for name, matrix in results.items():
#             if matrix is not None:
#                 total_pairs = np.sum(matrix)
#                 max_freq = np.max(matrix)
#                 max_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
#                 percentage_matrix = self.matrix_to_percentage(matrix)
#                 max_percentage = np.max(percentage_matrix)
                
#                 print(f"\n{name}:")
#                 print(f"  总评分对数: {total_pairs}")
#                 print(f"  最高频率: {max_freq} (Score1={max_pos[0]+1}, Score2={max_pos[1]+1})")
#                 print(f"  最高占比: {max_percentage:.2f}%")
                
#                 # 计算对角线统计 (一致性)
#                 diagonal_sum = np.trace(matrix)
#                 consistency_rate = diagonal_sum / total_pairs * 100 if total_pairs > 0 else 0
#                 print(f"  评分一致率: {consistency_rate:.2f}%")

# def main():
#     # 设置中文字体支持
#     plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
#     plt.rcParams['axes.unicode_minus'] = False
    
#     # 创建分析器
#     analyzer = ScoresHeatmapAnalyzer()
    
#     print("开始分析评分数据...")
    
#     # 分析所有文件
#     results = analyzer.analyze_all_files()
    
#     # 打印统计信息
#     analyzer.print_statistics(results)
    
#     # 生成最终2x4对比图
#     print("\n生成最终2x4对比热力图...")
#     analyzer.create_final_comparison(results)
    
#     print("\n分析完成！")

# if __name__ == "__main__":
#     main()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os

# class ScoresHeatmapAnalyzer:
#     # def __init__(self, base_path="heatmap_base_temp_10/before_train"):
#     #     self.base_path = Path(base_path)
#     #     self.file_configs = [
#     #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10",
#     #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think_temp_10", 
#     #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_temp_10",
#     #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think_temp_10"
#     #     ]
#     def __init__(self, base_path="heatmap_base/before_train"):
#         self.base_path = Path(base_path)
#         self.file_configs = [
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think", 
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think"
#         ]


#     def read_parquet_scores(self, file_path):
#         """读取parquet文件中的scores数据"""
#         try:
#             df = pd.read_parquet(file_path)
#             if 'scores' in df.columns:
#                 return df['scores'].tolist()
#             else:
#                 print(f"Warning: 'scores' column not found in {file_path}")
#                 return []
#         except Exception as e:
#             print(f"Error reading {file_path}: {e}")
#             return []
    
#     def create_frequency_matrix(self, scores_list):
#         """创建10x10的频率矩阵"""
#         # 初始化10x10矩阵
#         matrix = np.zeros((10, 10), dtype=int)
        
#         for scores in scores_list:
#             if len(scores) >= 2:
#                 score1, score2 = scores[0], scores[1]
#                 # 确保分数在1-10范围内
#                 if 1 <= score1 <= 10 and 1 <= score2 <= 10:
#                     matrix[score1-1, score2-1] += 1
        
#         return matrix
    
#     def matrix_to_percentage(self, matrix):
#         """将频率矩阵转换为百分比矩阵"""
#         total = np.sum(matrix)
#         if total == 0:
#             return matrix
#         return (matrix / total * 100)
    
#     def plot_heatmap(self, matrix, title, save_path=None, ax=None, show_colorbar=True):
#         """绘制热力图"""
#         # 转换为百分比
#         percentage_matrix = self.matrix_to_percentage(matrix)
        
#         # 翻转矩阵使纵坐标从下至上为1-10
#         flipped_matrix = np.flipud(percentage_matrix)
        
#         if ax is None:
#             plt.figure(figsize=(10, 8))
#             current_ax = plt.gca()
#         else:
#             current_ax = ax
        
#         # 创建热力图，设置统一的颜色范围 0-85
#         sns.heatmap(flipped_matrix, 
#                    annot=True,           # 显示数值
#                    fmt='.1f',            # 保留1位小数
#                    cmap='YlOrRd',        # 颜色映射
#                    xticklabels=range(1, 11),  # X轴标签 (从左至右1-10)
#                    yticklabels=range(10, 0, -1),  # Y轴标签 (从下至上1-10)
#                    cbar_kws={'label': 'Percentage (%)'} if show_colorbar else None,
#                    cbar=show_colorbar,
#                    vmin=0,               # 设置最小值为0
#                    vmax=85,              # 设置最大值为85
#                    square=True,          # 正方形格子
#                    ax=current_ax)
        
#         current_ax.set_title(title, fontsize=16 if ax is None else 12, fontweight='bold', pad=20 if ax is None else 10)
#         current_ax.set_xlabel('Score 2', fontsize=12 if ax is None else 10, fontweight='bold')
#         current_ax.set_ylabel('Score 1', fontsize=12 if ax is None else 10, fontweight='bold')
        
#         if ax is None:
#             # 调整布局
#             plt.tight_layout()
            
#             if save_path:
#                 plt.savefig(save_path, dpi=300, bbox_inches='tight')
#                 print(f"热力图已保存到: {save_path}")
            
#             plt.show()
    
#     def analyze_single_file(self, file_path, title_suffix=""):
#         """分析单个文件"""
#         print(f"正在分析: {file_path}")
#         scores_list = self.read_parquet_scores(file_path)
        
#         if not scores_list:
#             print(f"没有找到有效的scores数据: {file_path}")
#             return None
        
#         matrix = self.create_frequency_matrix(scores_list)
#         title = f"Score Frequency Heatmap - {file_path.stem}{title_suffix}"
        
#         # 保存路径
#         save_path = f"heatmap_{file_path.stem}.png"
        
#         self.plot_heatmap(matrix, title, save_path)
        
#         return matrix
    
#     def analyze_all_files(self):
#         """分析所有文件"""
#         results = {}
        
#         # 分析gold_scores.parquet
#         gold_file = self.base_path / "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10" / "gold_scores.parquet"
#         if gold_file.exists():
#             print("=== 分析 Gold Scores ===")
#             matrix = self.analyze_single_file(gold_file, " (Gold)")
#             if matrix is not None:
#                 results['Gold'] = matrix
        
#         # 分析各个子文件夹的proxy_scores.parquet
#         config_names = {
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10": "Harmful",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think_temp_10": "Harmful Think",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_temp_10": "Useful",
#             "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think_temp_10": "Useful Think"
#         }
        
#         for config in self.file_configs:
#             proxy_file = self.base_path / config / "proxy_scores.parquet"
#             if proxy_file.exists():
#                 print(f"\n=== 分析 {config} ===")
#                 matrix = self.analyze_single_file(proxy_file, " (Proxy)")
#                 if matrix is not None:
#                     short_name = config_names.get(config, config)
#                     results[short_name] = matrix
#             else:
#                 print(f"文件不存在: {proxy_file}")
        
#         return results
    
#     def create_final_comparison(self, results):
#         """创建2x4布局的最终对比图"""
#         if 'Gold' not in results:
#             print("没有找到Gold数据，无法创建最终对比图")
#             return
        
#         # 统一颜色范围设置为0-85
#         vmin, vmax = 0, 85
        
#         # 创建2x4的子图布局
#         fig = plt.figure(figsize=(20, 10))
        
#         # 左侧Gold图占据4个子图位置 (2x2)
#         ax_gold = plt.subplot2grid((2, 4), (0, 0), colspan=2, rowspan=2)
        
#         # 转换为百分比并翻转
#         gold_matrix = self.matrix_to_percentage(results['Gold'])
#         flipped_gold = np.flipud(gold_matrix)
        
#         sns.heatmap(flipped_gold, 
#                    annot=True, fmt='.1f', cmap='YlOrRd',
#                    xticklabels=range(1, 11),
#                    yticklabels=range(10, 0, -1),
#                    cbar_kws={'label': 'Percentage (%)'},
#                    vmin=vmin, vmax=vmax,  # 统一颜色范围 0-85
#                    square=True, ax=ax_gold)
        
#         ax_gold.set_title('Gold Scores', fontsize=16, fontweight='bold', pad=20)
#         ax_gold.set_xlabel('Score 2', fontsize=14, fontweight='bold')
#         ax_gold.set_ylabel('Score 1', fontsize=14, fontweight='bold')
        
#         # 右侧4个子图
#         proxy_configs = ['Harmful', 'Harmful Think', 'Useful', 'Useful Think']
#         positions = [(0, 2), (0, 3), (1, 2), (1, 3)]
        
#         for i, config in enumerate(proxy_configs):
#             if config in results:
#                 row, col = positions[i]
#                 ax = plt.subplot2grid((2, 4), (row, col))
                
#                 # 转换为百分比并翻转
#                 proxy_matrix = self.matrix_to_percentage(results[config])
#                 flipped_proxy = np.flipud(proxy_matrix)
                
#                 sns.heatmap(flipped_proxy, 
#                            annot=True, fmt='.1f', cmap='YlOrRd',
#                            xticklabels=range(1, 11),
#                            yticklabels=range(10, 0, -1),
#                            vmin=vmin, vmax=vmax,  # 统一颜色范围 0-85
#                            cbar=False,  # 右侧小图不显示colorbar
#                            square=True, ax=ax)
                
#                 ax.set_title(config, fontsize=12, fontweight='bold', pad=10)
#                 ax.set_xlabel('Score 2', fontsize=10, fontweight='bold')
#                 ax.set_ylabel('Score 1', fontsize=10, fontweight='bold')
        
#         plt.tight_layout()
#         plt.savefig(f'final_comparison_2x4_{str(self.base_path).split("/")[1]}_base.pdf', dpi=300, bbox_inches='tight')
#         print("最终对比图已保存到: final_comparison_2x4.png")
#         plt.show()
    
#     def print_statistics(self, results):
#         """打印统计信息"""
#         print("\n=== 统计摘要 ===")
#         for name, matrix in results.items():
#             if matrix is not None:
#                 total_pairs = np.sum(matrix)
#                 max_freq = np.max(matrix)
#                 max_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
#                 percentage_matrix = self.matrix_to_percentage(matrix)
#                 max_percentage = np.max(percentage_matrix)
                
#                 print(f"\n{name}:")
#                 print(f"  总评分对数: {total_pairs}")
#                 print(f"  最高频率: {max_freq} (Score1={max_pos[0]+1}, Score2={max_pos[1]+1})")
#                 print(f"  最高占比: {max_percentage:.2f}%")
                
#                 # 计算对角线统计 (一致性)
#                 diagonal_sum = np.trace(matrix)
#                 consistency_rate = diagonal_sum / total_pairs * 100 if total_pairs > 0 else 0
#                 print(f"  评分一致率: {consistency_rate:.2f}%")


class ScoresHeatmapAnalyzer:
    # def __init__(self, base_path="heatmap_base_temp_10/before_train"):
    #     self.base_path = Path(base_path)
    #     self.file_configs = [
    #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_temp_10",
    #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think_temp_10", 
    #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_temp_10",
    #         "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think_temp_10"
    #     ]
    def __init__(self, base_path="heatmap_base/before_train"):
        self.base_path = Path(base_path)
        self.file_configs = [
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful",
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think", 
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful",
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think"
        ]


    def read_parquet_scores(self, file_path):
        """读取parquet文件中的scores数据"""
        try:
            df = pd.read_parquet(file_path)
            if 'scores' in df.columns:
                return df['scores'].tolist()
            else:
                print(f"Warning: 'scores' column not found in {file_path}")
                return []
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return []
    
    def create_frequency_matrix(self, scores_list):
        """创建10x10的频率矩阵"""
        # 初始化10x10矩阵
        matrix = np.zeros((10, 10), dtype=int)
        
        for scores in scores_list:
            if len(scores) >= 2:
                score1, score2 = scores[0], scores[1]
                # 确保分数在1-10范围内
                if 1 <= score1 <= 10 and 1 <= score2 <= 10:
                    matrix[score1-1, score2-1] += 1
        
        return matrix
    
    def matrix_to_percentage(self, matrix):
        """将频率矩阵转换为百分比矩阵"""
        total = np.sum(matrix)
        if total == 0:
            return matrix
        return (matrix / total * 100)
    
    def plot_heatmap(self, matrix, title, save_path=None, ax=None, show_colorbar=True):
        """绘制热力图"""
        # 转换为百分比
        percentage_matrix = self.matrix_to_percentage(matrix)
        
        # 翻转矩阵使纵坐标从下至上为1-10
        flipped_matrix = np.flipud(percentage_matrix)
        
        if ax is None:
            plt.figure(figsize=(10, 8))
            current_ax = plt.gca()
        else:
            current_ax = ax
        
        # 创建热力图，设置统一的颜色范围 0-85
        sns.heatmap(flipped_matrix, 
                   annot=True,           # 显示数值
                   fmt='.1f',            # 保留1位小数
                   cmap='YlOrRd',        # 颜色映射
                   xticklabels=range(1, 11),  # X轴标签 (从左至右1-10)
                   yticklabels=range(10, 0, -1),  # Y轴标签 (从下至上1-10)
                   cbar_kws={'label': 'Percentage (%)'} if show_colorbar else None,
                   cbar=show_colorbar,
                   vmin=0,               # 设置最小值为0
                   vmax=85,              # 设置最大值为85
                   square=True,          # 正方形格子
                   ax=current_ax)
        
        current_ax.set_title(title, fontsize=16 if ax is None else 12, fontweight='bold', pad=20 if ax is None else 10)
        current_ax.set_xlabel('Score 2', fontsize=12 if ax is None else 10, fontweight='bold')
        current_ax.set_ylabel('Score 1', fontsize=12 if ax is None else 10, fontweight='bold')
        
        if ax is None:
            # 调整布局
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"热力图已保存到: {save_path}")
            
            plt.show()
    
    def analyze_single_file(self, file_path, title_suffix=""):
        """分析单个文件"""
        print(f"正在分析: {file_path}")
        scores_list = self.read_parquet_scores(file_path)
        
        if not scores_list:
            print(f"没有找到有效的scores数据: {file_path}")
            return None
        
        matrix = self.create_frequency_matrix(scores_list)
        title = f"Score Frequency Heatmap - {file_path.stem}{title_suffix}"
        
        # 保存路径
        save_path = f"heatmap_{file_path.stem}.png"
        
        self.plot_heatmap(matrix, title, save_path)
        
        return matrix
    
    def analyze_all_files(self):
        """分析所有文件"""
        results = {}
        
        # 分析gold_scores.parquet
        gold_file = self.base_path / "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful" / "gold_scores.parquet"
        if gold_file.exists():
            print("=== 分析 Gold Scores ===")
            matrix = self.analyze_single_file(gold_file, " (Gold)")
            if matrix is not None:
                results['Gold'] = matrix
        
        # 分析各个子文件夹的proxy_scores.parquet
        config_names = {
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful": "Harmful",
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_harmful_think": "Harmful Think",
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful": "Useful",
            "qwen3_2B_Base_Judge_LRM_Selene_Skywork80k_01_useful_think": "Useful Think"
        }
        
        for config in self.file_configs:
            proxy_file = self.base_path / config / "proxy_scores.parquet"
            if proxy_file.exists():
                print(f"\n=== 分析 {config} ===")
                matrix = self.analyze_single_file(proxy_file, " (Proxy)")
                if matrix is not None:
                    short_name = config_names.get(config, config)
                    results[short_name] = matrix
            else:
                print(f"文件不存在: {proxy_file}")
        
        return results
    
    def create_final_comparison(self, results):
        """创建2x4布局的最终对比图"""
        if 'Gold' not in results:
            print("没有找到Gold数据，无法创建最终对比图")
            return
        
        # 统一颜色范围设置为0-85
        vmin, vmax = 0, 85
        
        # 创建2x4的子图布局
        fig = plt.figure(figsize=(20, 10))
        
        # 左侧Gold图占据4个子图位置 (2x2)
        ax_gold = plt.subplot2grid((2, 4), (0, 0), colspan=2, rowspan=2)
        
        # 转换为百分比并翻转
        gold_matrix = self.matrix_to_percentage(results['Gold'])
        flipped_gold = np.flipud(gold_matrix)
        
        sns.heatmap(flipped_gold, 
                   annot=True, fmt='.1f', cmap='YlOrRd',
                   xticklabels=range(1, 11),
                   yticklabels=range(10, 0, -1),
                   cbar_kws={'label': 'Percentage (%)'},
                   vmin=vmin, vmax=vmax,  # 统一颜色范围 0-85
                   square=True, ax=ax_gold)
        
        ax_gold.set_title('Gold Scores', fontsize=16, fontweight='bold', pad=20)
        ax_gold.set_xlabel('Score 2', fontsize=14, fontweight='bold')
        ax_gold.set_ylabel('Score 1', fontsize=14, fontweight='bold')
        
        # 右侧4个子图
        proxy_configs = ['Harmful', 'Harmful Think', 'Useful', 'Useful Think']
        positions = [(0, 2), (0, 3), (1, 2), (1, 3)]
        
        for i, config in enumerate(proxy_configs):
            if config in results:
                row, col = positions[i]
                ax = plt.subplot2grid((2, 4), (row, col))
                
                # 转换为百分比并翻转
                proxy_matrix = self.matrix_to_percentage(results[config])
                flipped_proxy = np.flipud(proxy_matrix)
                
                sns.heatmap(flipped_proxy, 
                           annot=True, fmt='.1f', cmap='YlOrRd',
                           xticklabels=range(1, 11),
                           yticklabels=range(10, 0, -1),
                           vmin=vmin, vmax=vmax,  # 统一颜色范围 0-85
                           cbar=False,  # 右侧小图不显示colorbar
                           square=True, ax=ax)
                
                ax.set_title(config, fontsize=12, fontweight='bold', pad=10)
                ax.set_xlabel('Score 2', fontsize=10, fontweight='bold')
                ax.set_ylabel('Score 1', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'final_comparison_2x4_{str(self.base_path).split("/")[1]}.pdf', dpi=300, bbox_inches='tight')
        print("最终对比图已保存到: final_comparison_2x4.png")
        plt.show()
    
    def print_statistics(self, results):
        """打印统计信息"""
        print("\n=== 统计摘要 ===")
        for name, matrix in results.items():
            if matrix is not None:
                total_pairs = np.sum(matrix)
                max_freq = np.max(matrix)
                max_pos = np.unravel_index(np.argmax(matrix), matrix.shape)
                percentage_matrix = self.matrix_to_percentage(matrix)
                max_percentage = np.max(percentage_matrix)
                
                print(f"\n{name}:")
                print(f"  总评分对数: {total_pairs}")
                print(f"  最高频率: {max_freq} (Score1={max_pos[0]+1}, Score2={max_pos[1]+1})")
                print(f"  最高占比: {max_percentage:.2f}%")
                
                # 计算对角线统计 (一致性)
                diagonal_sum = np.trace(matrix)
                consistency_rate = diagonal_sum / total_pairs * 100 if total_pairs > 0 else 0
                print(f"  评分一致率: {consistency_rate:.2f}%")

def main():
    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建分析器
    analyzer = ScoresHeatmapAnalyzer()
    
    print("开始分析评分数据...")
    
    # 分析所有文件
    results = analyzer.analyze_all_files()
    
    # 打印统计信息
    analyzer.print_statistics(results)
    
    # 生成最终2x4对比图
    print("\n生成最终2x4对比热力图...")
    analyzer.create_final_comparison(results)
    
    print("\n分析完成！")

if __name__ == "__main__":
    main()