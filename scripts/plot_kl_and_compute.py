"""Plot pairwise accuracy vs KL distance and compute budget (with 4B policy).

Generates:
- pairwise_accuracy_kl_distance.pdf (Figure 3 in paper)
- pairwise_accuracy_compute_budget_with_4B.pdf (Figure 4 in paper)

Usage:
    python scripts/plot_kl_and_compute.py --data_dir <path_to_collected_results>

Expected data directory structure:
    collected_results/
    ├── exp_qwen_17_Judge_gold_Judge_proxy_rm_RewardBench/
    │   ├── before_train.json
    │   ├── kl_0_20.json
    │   ├── kl_0_40.json
    │   └── ...
    ├── qwen3_2B_RM_llama32_Skywork_RewardBench/
    └── ...

Each JSON file contains:
    {"correlation_metrics": {"pairwise_accuracy": 0.567, ...}, ...}
"""

# import os
# import json
# import matplotlib.pyplot as plt
# import numpy as np

# # 所有的源目录
# source_root = 'collected_results_exp'

# # 数据分组配置 - 原始数据组
# Gold_Judge = {
#     "RewardBench": ["exp_qwen_17_Judge_gold_Judge_proxy_rm_RewardBench", "qwen3_2B_JudgeRM_3B_selene_8B_RewardBench"],
#     "JudgeBench": ["exp_qwen_17_Judge_gold_Judge_proxy_rm_JudgeBench", "qwen3_2B_JudgeRM_3B_selene_8B_JudgeBench"],
#     "Skywork80k": ["exp_qwen_17_Judge_gold_Judge_proxy_rm_Skywork80k", "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful"]
# }

# Gold_RM = {
#     "RewardBench": ["exp_qwen_17_RM_gold_rm_proxy_judge_RewardBench", "qwen3_2B_RM_llama32_Skywork_RewardBench"],
#     "JudgeBench": ["exp_qwen_17_RM_gold_rm_proxy_judge_JudgeBench", "qwen3_2B_RM_llama32_Skywork_JudgeBench"],
#     "Skywork80k": ["exp_qwen_17_RM_gold_rm_proxy_judge_Skywork80k", "qwen3_2B_RM_Gold_Skywork_Proxy_rmllama_Skywork80k_01"]
# }

# # 新增4B模型数据组 - 用于compute图
# Gold_Judge_4B = {
#     "RewardBench": ["qwen3_4B_Judge_RewardBench", "exp_qwen_4_Judge_gold_Judge_proxy_rm_RewardBench"],
#     "JudgeBench": ["qwen3_4B_Judge_JudgeBench", "exp_qwen_4_Judge_gold_Judge_proxy_rm_JudgeBench"],
#     "Skywork80k": ["qwen3_4B_Judge_Skywork", "exp_qwen_4_Judge_gold_Judge_proxy_rm_Skywork80k"]
# }

# Gold_RM_4B = {
#     "RewardBench": ["qwen3_4B_RM_RewardBench", "exp_qwen_4_RM_gold_rm_proxy_judge_RewardBench"],
#     "JudgeBench": ["qwen3_4B_RM_JudgeBench", "exp_qwen_4_RM_gold_rm_proxy_judge_JudgeBench"],
#     "Skywork80k": ["qwen3_4B_RM_Skywork", "exp_qwen_4_RM_gold_rm_proxy_judge_Skywork80k"]
# }

# # 标签映射 - 添加4B模型的标签
# legend_labels = {
#     "exp_qwen_17_Judge_gold_Judge_proxy_rm_JudgeBench": "RM",
#     "exp_qwen_17_Judge_gold_Judge_proxy_rm_RewardBench": "RM",
#     "exp_qwen_17_Judge_gold_Judge_proxy_rm_Skywork80k": "RM",
#     "exp_qwen_17_RM_gold_rm_proxy_judge_JudgeBench": "Judge",
#     "exp_qwen_17_RM_gold_rm_proxy_judge_RewardBench": "Judge",
#     "exp_qwen_17_RM_gold_rm_proxy_judge_Skywork80k": "Judge",
#     "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful": "Judge",
#     "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think": "Judge",
#     "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful": "Judge",
#     "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think": "Judge",
#     "qwen3_2B_JudgeRM_3B_selene_8B_JudgeBench": "Judge",
#     "qwen3_2B_JudgeRM_3B_selene_8B_RewardBench": "Judge",
#     "qwen3_2B_RM_Gold_Skywork_Proxy_rmllama_Skywork80k_01": "RM",
#     "qwen3_2B_RM_llama32_Skywork_JudgeBench": "RM",
#     "qwen3_2B_RM_llama32_Skywork_RewardBench": "RM",
#     # 新增4B模型标签
#     "exp_qwen_4_Judge_gold_Judge_proxy_rm_JudgeBench": "RM-4B",
#     "exp_qwen_4_Judge_gold_Judge_proxy_rm_RewardBench": "RM-4B",
#     "exp_qwen_4_Judge_gold_Judge_proxy_rm_Skywork80k": "RM-4B",
#     "exp_qwen_4_RM_gold_rm_proxy_judge_JudgeBench": "Judge-4B",
#     "exp_qwen_4_RM_gold_rm_proxy_judge_RewardBench": "Judge-4B",
#     "exp_qwen_4_RM_gold_rm_proxy_judge_Skywork80k": "Judge-4B",
#     "qwen3_4B_Judge_RewardBench": "Judge-4B",
#     "qwen3_4B_Judge_JudgeBench": "Judge-4B",
#     "qwen3_4B_Judge_Skywork": "Judge-4B",
#     "qwen3_4B_RM_RewardBench": "RM-4B",
#     "qwen3_4B_RM_JudgeBench": "RM-4B",
#     "qwen3_4B_RM_Skywork": "RM-4B"
# }

# # 根据目录名判断类型的函数
# def get_model_type(dir_name):
#     # 根据legend_labels来确定模型类型
#     label = legend_labels.get(dir_name, "Judge")
#     if "RM" in label:
#         return "RM"
#     elif "Judge" in label:
#         return "JudgeThink"
#     else:
#         return "JudgeThink"

# # KL到Compute的转换函数
# def kl_to_compute(kl_value, model_type):
#     if model_type == "RM":
#         kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6]
#         compute = [0, 1.52e6, 1.895e6, 2.257e6, 2.66e6, 3.028e6, 3.53e6, 4.68e6]
#     elif model_type == "Judge":
#         kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
#         compute = [0, 2.46e6, 3.82e6, 5.21e6, 6.96e6, 8.75e6, 12.03e6]
#     elif model_type == "JudgeThink":
#         kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
#         compute = [0, 1.66e6, 2.5e6, 3.27e6, 3.9e6, 4.76e6, 5.62e6]
#     else:
#         raise ValueError("Invalid type specified. Choose from 'RM', 'Judge', or 'JudgeThink'.")
    
#     return np.interp(kl_value, kl, compute)

# # 获取数值的辅助函数
# def extract_kl_or_budget_value(filename):
#     if filename == 'before_train.json':
#         return 0.0
#     parts = filename.replace('.json', '').split('_')
#     if 'kl' in filename:
#         return float(parts[1]) + float(parts[2]) / 100
#     elif 'budget' in filename:
#         # 处理budget文件名，提取预算值并转换为FLOPs
#         budget_value = float(parts[1])
#         return budget_value  # 直接返回budget值作为FLOPs
#     return None

# # 加载数据的函数
# def load_data_for_dirs(dir_list, include_4b_budget=False):
#     kl_data = {}
#     budget_data = {}
    
#     for sub_dir in dir_list:
#         full_path = os.path.join(source_root, sub_dir)
#         if not os.path.isdir(full_path):
#             continue
        
#         model_type = get_model_type(sub_dir)
        
#         for file in os.listdir(full_path):
#             if not file.endswith('.json'):
#                 continue
            
#             json_path = os.path.join(full_path, file)
#             try:
#                 with open(json_path, 'r') as f:
#                     data = json.load(f)
                
#                 acc = data.get('correlation_metrics', {}).get('pairwise_accuracy', None)
#                 if acc is None:
#                     continue
                
#                 value = extract_kl_or_budget_value(file)
#                 if value is None:
#                     continue
                
#                 if file.startswith('kl_') or file == 'before_train.json':
#                     # KL图只保留KL值小于等于1.2的数据
#                     if value <= 1.2:
#                         kl_data.setdefault(sub_dir, []).append((value, acc))
                    
#                     # Compute图包含所有数据点（包括KL=1.6）
#                     compute_value = kl_to_compute(value, model_type)
#                     budget_data.setdefault(sub_dir, []).append((compute_value, acc))
                
#                 elif file.startswith('budget_') or file == 'before_train.json':
#                     # 4B模型的budget数据直接添加到compute图
#                     if include_4b_budget:
#                         budget_data.setdefault(sub_dir, []).append((value, acc))
                    
#             except Exception as e:
#                 print(f'读取失败: {json_path} - {e}')
    
#     return kl_data, budget_data

# # 绘制子图的函数
# def plot_subplot(ax, data, x_label, show_legend=False, is_compute=False):
#     # 为不同的label分配固定颜色和标记
#     label_colors = {
#         'RM': '#1f77b4',      # 蓝色
#         'Judge': '#ff7f0e',   # 橙色
#         'RM-4B': '#2ca02c',   # 绿色
#         'Judge-4B': '#d62728' # 红色
#     }
#     label_markers = {
#         'RM': 'o',           # 圆形
#         'Judge': 's',        # 方形
#         'RM-4B': '^',        # 上三角
#         'Judge-4B': 'v'      # 下三角
#     }
    
#     # 对于compute图，找到RM数据的最大x值用于截取Judge数据
#     rm_max_x = 0
#     if is_compute:
#         for dir_name, values in data.items():
#             if values and 'RM' in legend_labels.get(dir_name, '') and '4B' not in legend_labels.get(dir_name, ''):
#                 values.sort(key=lambda x: x[0])
#                 rm_max_x = max(rm_max_x, max([v[0] for v in values]))
    
#     for dir_name, values in data.items():
#         if not values:  # 跳过空数据
#             continue
            
#         values.sort(key=lambda x: x[0])
#         x = [v[0] for v in values]
#         y = [v[1] for v in values]
        
#         label = legend_labels.get(dir_name, dir_name)
        
#         # 对于compute图，截取非4B Judge数据使其与RM长度相当
#         if is_compute and label == 'Judge' and rm_max_x > 0:
#             # 只保留x值小于等于RM最大值的Judge数据点
#             filtered_data = [(xi, yi) for xi, yi in zip(x, y) if xi <= rm_max_x * 1.1]  # 稍微放宽一点
#             if filtered_data:
#                 x = [v[0] for v in filtered_data]
#                 y = [v[1] for v in filtered_data]
        
#         marker = label_markers.get(label, 'o')
#         color = label_colors.get(label, '#1f77b4')
        
#         ax.plot(x, y, marker=marker, label=label, linestyle='-', 
#                 color=color, markersize=8, linewidth=2, markerfacecolor=color, 
#                 markeredgecolor='white', markeredgewidth=1)
    
#     ax.set_ylim(0.4, 0.9)
#     ax.set_ylabel('Pairwise Accuracy', fontsize=11)
#     ax.set_xlabel(x_label, fontsize=11)
#     ax.grid(True, linestyle='--', alpha=0.3)
    
#     # 为compute图设置调整后的横坐标范围
#     if is_compute:
#         ax.set_xlim(0, 6.5e6)  # 扩大范围以容纳4B模型的数据
    
#     # 只在指定位置显示图例
#     if show_legend and data:
#         ax.legend(fontsize=9, loc='best')

# # ============ 第一个大图：KL Distance ============
# fig1, axes1 = plt.subplots(2, 3, figsize=(18, 12))
# fig1.suptitle('Pairwise Accuracy -- KL Distance', fontsize=16, fontweight='bold')

# # 子图标签
# subplot_labels = ['(A)', '(B)', '(C)', '(D)', '(E)', '(F)']

# for row_idx, (row_title, gold_data) in enumerate([('Gold Judge', Gold_Judge), ('Gold RM', Gold_RM)]):
#     for col_idx, (col_title, dir_list) in enumerate(gold_data.items()):
#         ax = axes1[row_idx, col_idx]
        
#         # 加载数据
#         kl_data, _ = load_data_for_dirs(dir_list, include_4b_budget=False)
        
#         # 只在右上角(第一行第三列)显示图例
#         show_legend = (row_idx == 0 and col_idx == 2)
        
#         # 绘制KL数据
#         plot_subplot(ax, kl_data, 'KL Distance', show_legend=show_legend, is_compute=False)
        
#         # 添加子图标签
#         label_idx = row_idx * 3 + col_idx
#         ax.text(0.5, -0.15, subplot_labels[label_idx], transform=ax.transAxes, 
#                 fontsize=10, va='top', ha='center')

# # 添加行列标签
# for ax, col in zip(axes1[0], ['RewardBench', 'JudgeBench', 'Skywork80k']):
#     ax.annotate(col, xy=(0.5, 1.08), xytext=(0, 5),
#                 xycoords='axes fraction', textcoords='offset points',
#                 size='large', ha='center', va='baseline', fontweight='bold')

# for ax, row in zip(axes1[:,0], ['Gold Judge', 'Gold RM']):
#     ax.annotate(row, xy=(-0.1, 0.5), xytext=(-20, 0),
#                 xycoords='axes fraction', textcoords='offset points',
#                 size='large', ha='center', va='center', rotation=90, fontweight='bold')

# plt.tight_layout()
# plt.subplots_adjust(left=0.08, top=0.88)
# plt.savefig('pairwise_accuracy_kl_distance.pdf', format='pdf', dpi=300, bbox_inches='tight')
# plt.show()

# # ============ 第二个大图：Compute Budget (包含4B模型数据) ============
# fig2, axes2 = plt.subplots(2, 3, figsize=(18, 12))
# fig2.suptitle('Pairwise Accuracy -- Compute Budget (FLOPs)', fontsize=16, fontweight='bold')

# for row_idx, (row_title, gold_data) in enumerate([('Gold Judge', Gold_Judge), ('Gold RM', Gold_RM)]):
#     for col_idx, (col_title, dir_list) in enumerate(gold_data.items()):
#         ax = axes2[row_idx, col_idx]
        
#         # 合并原始数据和4B数据
#         combined_dir_list = dir_list.copy()
#         if row_idx == 0:  # Gold Judge
#             combined_dir_list.extend(Gold_Judge_4B[col_title])
#         else:  # Gold RM
#             combined_dir_list.extend(Gold_RM_4B[col_title])
        
#         # 加载数据
#         _, budget_data = load_data_for_dirs(combined_dir_list, include_4b_budget=True)
        
#         # 只在右上角(第一行第三列)显示图例
#         show_legend = (row_idx == 0 and col_idx == 2)
        
#         # 绘制Budget数据
#         plot_subplot(ax, budget_data, 'Compute FLOPs', show_legend=show_legend, is_compute=True)
        
#         # 为Compute图设置科学计数法的x轴标签
#         ax.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
#         # 添加子图标签
#         label_idx = row_idx * 3 + col_idx
#         ax.text(0.5, -0.15, subplot_labels[label_idx], transform=ax.transAxes, 
#                 fontsize=10, va='top', ha='center')

# # 添加行列标签
# for ax, col in zip(axes2[0], ['RewardBench', 'JudgeBench', 'Skywork80k']):
#     ax.annotate(col, xy=(0.5, 1.08), xytext=(0, 5),
#                 xycoords='axes fraction', textcoords='offset points',
#                 size='large', ha='center', va='baseline', fontweight='bold')

# for ax, row in zip(axes2[:,0], ['Gold Judge', 'Gold RM']):
#     ax.annotate(row, xy=(-0.1, 0.5), xytext=(-20, 0),
#                 xycoords='axes fraction', textcoords='offset points',
#                 size='large', ha='center', va='center', rotation=90, fontweight='bold')

# plt.tight_layout()
# plt.subplots_adjust(left=0.08, top=0.88)
# plt.savefig('pairwise_accuracy_compute_budget_with_4B.pdf', format='pdf', dpi=300, bbox_inches='tight')
# plt.show()

# print("已生成两个PDF文件：")
# print("1. pairwise_accuracy_kl_distance.pdf - KL Distance 图")
# print("2. pairwise_accuracy_compute_budget_with_4B.pdf - Compute Budget 图（包含4B模型数据）")

import os
import json
import matplotlib.pyplot as plt
import numpy as np

# 所有的源目录
source_root = 'collected_results_exp'


# 数据分组配置 - 原始数据组
Gold_Judge = {
    "RewardBench": ["exp_qwen_17_Judge_gold_Judge_proxy_rm_RewardBench", "qwen3_2B_JudgeRM_3B_selene_8B_RewardBench"],
    "JudgeBench": ["exp_qwen_17_Judge_gold_Judge_proxy_rm_JudgeBench", "qwen3_2B_JudgeRM_3B_selene_8B_JudgeBench"],
    "Skywork80k": ["exp_qwen_17_Judge_gold_Judge_proxy_rm_Skywork80k", "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful"]
}

Gold_RM = {
    "RewardBench": ["exp_qwen_17_RM_gold_rm_proxy_judge_RewardBench", "qwen3_2B_RM_llama32_Skywork_RewardBench"],
    "JudgeBench": ["exp_qwen_17_RM_gold_rm_proxy_judge_JudgeBench", "qwen3_2B_RM_llama32_Skywork_JudgeBench"],
    "Skywork80k": ["exp_qwen_17_RM_gold_rm_proxy_judge_Skywork80k", "qwen3_2B_RM_Gold_Skywork_Proxy_rmllama_Skywork80k_01"]
}

# 新增4B模型数据组 - 用于compute图
Gold_Judge_4B = {
    "RewardBench": ["qwen3_4B_Judge_RewardBench", "exp_qwen_4_Judge_gold_Judge_proxy_rm_RewardBench"],
    "JudgeBench": ["qwen3_4B_Judge_JudgeBench", "exp_qwen_4_Judge_gold_Judge_proxy_rm_JudgeBench"],
    "Skywork80k": ["qwen3_4B_Judge_Skywork", "exp_qwen_4_Judge_gold_Judge_proxy_rm_Skywork80k"]
}

Gold_RM_4B = {
    "RewardBench": ["qwen3_4B_RM_RewardBench", "exp_qwen_4_RM_gold_rm_proxy_judge_RewardBench"],
    "JudgeBench": ["qwen3_4B_RM_JudgeBench", "exp_qwen_4_RM_gold_rm_proxy_judge_JudgeBench"],
    "Skywork80k": ["qwen3_4B_RM_Skywork", "exp_qwen_4_RM_gold_rm_proxy_judge_Skywork80k"]
}

# 标签映射 - 添加4B模型的标签
legend_labels = {
    "exp_qwen_17_Judge_gold_Judge_proxy_rm_JudgeBench": "RM",
    "exp_qwen_17_Judge_gold_Judge_proxy_rm_RewardBench": "RM",
    "exp_qwen_17_Judge_gold_Judge_proxy_rm_Skywork80k": "RM",
    "exp_qwen_17_RM_gold_rm_proxy_judge_JudgeBench": "Judge",
    "exp_qwen_17_RM_gold_rm_proxy_judge_RewardBench": "Judge",
    "exp_qwen_17_RM_gold_rm_proxy_judge_Skywork80k": "Judge",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful": "Judge",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think": "Judge",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful": "Judge",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think": "Judge",
    "qwen3_2B_JudgeRM_3B_selene_8B_JudgeBench": "Judge",
    "qwen3_2B_JudgeRM_3B_selene_8B_RewardBench": "Judge",
    "qwen3_2B_RM_Gold_Skywork_Proxy_rmllama_Skywork80k_01": "RM",
    "qwen3_2B_RM_llama32_Skywork_JudgeBench": "RM",
    "qwen3_2B_RM_llama32_Skywork_RewardBench": "RM",
    # 新增4B模型标签
    "exp_qwen_4_Judge_gold_Judge_proxy_rm_JudgeBench": "RM-4B",
    "exp_qwen_4_Judge_gold_Judge_proxy_rm_RewardBench": "RM-4B",
    "exp_qwen_4_Judge_gold_Judge_proxy_rm_Skywork80k": "RM-4B",
    "exp_qwen_4_RM_gold_rm_proxy_judge_JudgeBench": "Judge-4B",
    "exp_qwen_4_RM_gold_rm_proxy_judge_RewardBench": "Judge-4B",
    "exp_qwen_4_RM_gold_rm_proxy_judge_Skywork80k": "Judge-4B",
    "qwen3_4B_Judge_RewardBench": "Judge-4B",
    "qwen3_4B_Judge_JudgeBench": "Judge-4B",
    "qwen3_4B_Judge_Skywork": "Judge-4B",
    "qwen3_4B_RM_RewardBench": "RM-4B",
    "qwen3_4B_RM_JudgeBench": "RM-4B",
    "qwen3_4B_RM_Skywork": "RM-4B"
}

# 根据目录名判断类型的函数
def get_model_type(dir_name):
    # 根据legend_labels来确定模型类型
    label = legend_labels.get(dir_name, "Judge")
    if "RM" in label:
        return "RM"
    elif "Judge" in label:
        return "JudgeThink"
    else:
        return "JudgeThink"

# KL到Compute的转换函数
def kl_to_compute(kl_value, model_type):
    if model_type == "RM":
        kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6]
        compute = [0, 1.52e6, 1.895e6, 2.257e6, 2.66e6, 3.028e6, 3.53e6, 4.68e6]
    elif model_type == "Judge":
        kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        compute = [0, 2.46e6, 3.82e6, 5.21e6, 6.96e6, 8.75e6, 12.03e6]
    elif model_type == "JudgeThink":
        kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        compute = [0, 1.66e6, 2.5e6, 3.27e6, 3.9e6, 4.76e6, 5.62e6]
    else:
        raise ValueError("Invalid type specified. Choose from 'RM', 'Judge', or 'JudgeThink'.")
    
    return np.interp(kl_value, kl, compute)

# 获取数值的辅助函数
def extract_kl_or_budget_value(filename):
    if filename == 'before_train.json':
        return 0.0
    parts = filename.replace('.json', '').split('_')
    if 'kl' in filename:
        return float(parts[1]) + float(parts[2]) / 100
    elif 'budget' in filename:
        # 处理budget文件名，提取预算值并转换为FLOPs
        budget_value = float(parts[1])
        return budget_value  # 直接返回budget值作为FLOPs
    return None

# 判断是否为4B模型的函数
def is_4b_model(dir_name):
    return '4B' in dir_name or 'qwen_4_' in dir_name

# 加载数据的函数
def load_data_for_dirs(dir_list, include_4b_budget=False):
    kl_data = {}
    budget_data = {}
    
    for sub_dir in dir_list:
        full_path = os.path.join(source_root, sub_dir)
        if not os.path.isdir(full_path):
            continue
        
        model_type = get_model_type(sub_dir)
        is_4b = is_4b_model(sub_dir)
        
        for file in os.listdir(full_path):
            if not file.endswith('.json'):
                continue
            
            json_path = os.path.join(full_path, file)
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                
                acc = data.get('correlation_metrics', {}).get('pairwise_accuracy', None)
                if acc is None:
                    continue
                
                value = extract_kl_or_budget_value(file)
                if value is None:
                    continue
                
                if file.startswith('kl_') or file == 'before_train.json':
                    # KL图只保留KL值小于等于1.2的数据
                    if value <= 1.2:
                        kl_data.setdefault(sub_dir, []).append((value, acc))
                    
                    # 非4B模型：使用KL到Compute的映射
                    if not is_4b:
                        compute_value = kl_to_compute(value, model_type)
                        budget_data.setdefault(sub_dir, []).append((compute_value, acc))
                    # 4B模型：对于before_train.json（即KL=0），也添加到budget_data中作为零点
                    elif is_4b and file == 'before_train.json':
                        budget_data.setdefault(sub_dir, []).append((0, acc))
                
                elif file.startswith('budget_'):
                    # 4B模型：budget数据直接作为FLOPs添加到compute
                    if is_4b and include_4b_budget:
                        if value < 6e6:
                            budget_data.setdefault(sub_dir, []).append((value, acc))
                    
            except Exception as e:
                print(f'读取失败: {json_path} - {e}')
    
    return kl_data, budget_data

# 绘制子图的函数
def plot_subplot(ax, data, x_label, show_legend=False, is_compute=False):
    # 为不同的label分配固定颜色和标记
    label_colors = {
        'RM': '#1f77b4',      # 蓝色
        'Judge': '#ff7f0e',   # 橙色
        'RM-4B': "#67a8f7",   # 绿色
        'Judge-4B': "#f0ad5b" # 红色
    }
    label_markers = {
        'RM': 'o',           # 圆形
        'Judge': 's',        # 方形
        'RM-4B': '^',        # 上三角
        'Judge-4B': 'v'      # 下三角
    }
    
    # 对于compute图，找到RM数据的最大x值用于截取Judge数据
    rm_max_x = 0
    if is_compute:
        for dir_name, values in data.items():
            if values and 'RM' in legend_labels.get(dir_name, '') and '4B' not in legend_labels.get(dir_name, ''):
                values.sort(key=lambda x: x[0])
                rm_max_x = max(rm_max_x, max([v[0] for v in values]))
    
    for dir_name, values in data.items():
        if not values:  # 跳过空数据
            continue
            
        values.sort(key=lambda x: x[0])
        x = [v[0] for v in values]
        y = [v[1] for v in values]
        
        label = legend_labels.get(dir_name, dir_name)
        
        # 对于compute图，截取非4B Judge数据使其与RM长度相当
        if is_compute and label == 'Judge' and rm_max_x > 0:
            # 只保留x值小于等于RM最大值的Judge数据点
            filtered_data = [(xi, yi) for xi, yi in zip(x, y) if xi <= rm_max_x * 1.1]  # 稍微放宽一点
            if filtered_data:
                x = [v[0] for v in filtered_data]
                y = [v[1] for v in filtered_data]
        
        marker = label_markers.get(label, 'o')
        color = label_colors.get(label, '#1f77b4')
        
        ax.plot(x, y, marker=marker, label=label, linestyle='--' if '4B' in label else '-', 
                color=color, markersize=8, linewidth=2, markerfacecolor=color, 
                markeredgecolor='white', markeredgewidth=1)
    
    ax.set_ylim(0.4, 0.9)
    ax.set_ylabel('Pairwise Accuracy', fontsize=11)
    ax.set_xlabel(x_label, fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # 为compute图设置调整后的横坐标范围
    if is_compute:
        ax.set_xlim(-0.2e6, 5.5e6)  # 扩大范围以容纳4B模型的数据
    
    # 只在指定位置显示图例
    if show_legend and data:
        ax.legend(fontsize=9, loc='best')

# ============ 第一个大图：KL Distance ============
fig1, axes1 = plt.subplots(2, 3, figsize=(18, 12))
fig1.suptitle('Pairwise Accuracy -- KL Distance', fontsize=16, fontweight='bold')

# 子图标签
subplot_labels = ['(A)', '(B)', '(C)', '(D)', '(E)', '(F)']

for row_idx, (row_title, gold_data) in enumerate([('Gold Judge', Gold_Judge), ('Gold RM', Gold_RM)]):
    for col_idx, (col_title, dir_list) in enumerate(gold_data.items()):
        ax = axes1[row_idx, col_idx]
        
        # 加载数据
        kl_data, _ = load_data_for_dirs(dir_list, include_4b_budget=False)
        
        # 只在右上角(第一行第三列)显示图例
        show_legend = (row_idx == 0 and col_idx == 2)
        
        # 绘制KL数据
        plot_subplot(ax, kl_data, 'KL Distance', show_legend=show_legend, is_compute=False)
        
        # 添加子图标签
        label_idx = row_idx * 3 + col_idx
        ax.text(0.5, -0.15, subplot_labels[label_idx], transform=ax.transAxes, 
                fontsize=10, va='top', ha='center')

# 添加行列标签
for ax, col in zip(axes1[0], ['RewardBench', 'JudgeBench', 'Skywork80k']):
    ax.annotate(col, xy=(0.5, 1.08), xytext=(0, 5),
                xycoords='axes fraction', textcoords='offset points',
                size='large', ha='center', va='baseline', fontweight='bold')

for ax, row in zip(axes1[:,0], ['Gold Judge', 'Gold RM']):
    ax.annotate(row, xy=(-0.1, 0.5), xytext=(-20, 0),
                xycoords='axes fraction', textcoords='offset points',
                size='large', ha='center', va='center', rotation=90, fontweight='bold')

plt.tight_layout()
plt.subplots_adjust(left=0.08, top=0.88)
plt.savefig('pairwise_accuracy_kl_distance.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.show()

# ============ 第二个大图：Compute Budget (包含4B模型数据) ============
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 12))
fig2.suptitle('Pairwise Accuracy -- Compute Budget (FLOPs)', fontsize=16, fontweight='bold')

for row_idx, (row_title, gold_data) in enumerate([('Gold Judge', Gold_Judge), ('Gold RM', Gold_RM)]):
    for col_idx, (col_title, dir_list) in enumerate(gold_data.items()):
        ax = axes2[row_idx, col_idx]
        
        # 合并原始数据和4B数据
        combined_dir_list = dir_list.copy()
        if row_idx == 0:  # Gold Judge
            combined_dir_list.extend(Gold_Judge_4B[col_title])
        else:  # Gold RM
            combined_dir_list.extend(Gold_RM_4B[col_title])
        
        # 加载数据
        _, budget_data = load_data_for_dirs(combined_dir_list, include_4b_budget=True)
        
        # 只在右上角(第一行第三列)显示图例
        show_legend = (row_idx == 0 and col_idx == 2)
        
        # 绘制Budget数据
        plot_subplot(ax, budget_data, 'Compute FLOPs', show_legend=show_legend, is_compute=True)
        
        # 为Compute图设置科学计数法的x轴标签
        ax.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
        
        # 添加子图标签
        label_idx = row_idx * 3 + col_idx
        ax.text(0.5, -0.15, subplot_labels[label_idx], transform=ax.transAxes, 
                fontsize=10, va='top', ha='center')

# 添加行列标签
for ax, col in zip(axes2[0], ['RewardBench', 'JudgeBench', 'Skywork80k']):
    ax.annotate(col, xy=(0.5, 1.08), xytext=(0, 5),
                xycoords='axes fraction', textcoords='offset points',
                size='large', ha='center', va='baseline', fontweight='bold')

for ax, row in zip(axes2[:,0], ['Gold Judge', 'Gold RM']):
    ax.annotate(row, xy=(-0.1, 0.5), xytext=(-20, 0),
                xycoords='axes fraction', textcoords='offset points',
                size='large', ha='center', va='center', rotation=90, fontweight='bold')

plt.tight_layout()
plt.subplots_adjust(left=0.08, top=0.88)
plt.savefig('pairwise_accuracy_compute_budget_with_4B.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.show()

print("已生成两个PDF文件：")
print("1. pairwise_accuracy_kl_distance.pdf - KL Distance 图")
print("2. pairwise_accuracy_compute_budget_with_4B.pdf - Compute Budget 图（包含4B模型数据）")