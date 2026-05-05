"""Plot prompt sensitivity analysis for LLM Judges (Figure 5 in paper).

Compares pairwise accuracy across different prompt configurations:
- Evaluation criteria: "Useful" vs "Harmful"
- Chain-of-thought: with vs without "Think" phase

Generates: judge_lrm_selene_comparison.pdf

Usage:
    python scripts/plot_prompt_sensitivity.py --data_dir <path_to_collected_results>

Expected data directory structure:
    collected_results/
    ├── qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful/
    │   ├── before_train.json
    │   ├── kl_0_20.json
    │   └── ...
    ├── qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think/
    ├── qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful/
    └── qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think/
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np

# 所有的源目录
source_root = 'collected_results_rxp'

# 对比实验的目录列表
comparison_dirs = [
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think"
]

# 为这些实验定义更清晰的标签
comparison_labels = {
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful": "Harmful",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think": "Harmful + Think",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful": "Useful",
    "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think": "Useful + Think"
}

# KL到Compute的转换函数（使用JudgeThink类型）
def kl_to_compute(kl_value):
    kl = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    compute = [0, 1.66e6, 2.5e6, 3.27e6, 3.9e6, 4.76e6, 5.62e6]
    return np.interp(kl_value, kl, compute)

# 获取数值的辅助函数
def extract_kl_or_budget_value(filename):
    if filename == 'before_train.json':
        return 0.0
    parts = filename.replace('.json', '').split('_')
    if 'kl' in filename:
        return float(parts[1]) + float(parts[2]) / 100
    elif 'budget' in filename:
        return float(parts[1])
    return None

# 加载数据的函数
def load_comparison_data():
    kl_data = {}
    budget_data = {}
    
    for sub_dir in comparison_dirs:
        full_path = os.path.join(source_root, sub_dir)
        if not os.path.isdir(full_path):
            continue
        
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
                    kl_data.setdefault(sub_dir, []).append((value, acc))
                    compute_value = kl_to_compute(value)
                    budget_data.setdefault(sub_dir, []).append((compute_value, acc))
                    
            except Exception as e:
                print(f'读取失败: {json_path} - {e}')
    
    return kl_data, budget_data

# 创建对比图
def create_comparison_plot():
    # 定义颜色和样式
    colors = {
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful": '#d62728',        # 红色
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think": '#ff7f0e',  # 橙色
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful": '#2ca02c',         # 绿色
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think": '#1f77b4'    # 蓝色
    }
    
    markers = {
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful": 'o',
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_harmful_think": 's',
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful": '^',
        "qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful_think": 'D'
    }
    
    # 加载数据
    kl_data, budget_data = load_comparison_data()
    
    # 创建双子图（KL和Compute）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 绘制KL距离图
    for dir_name, values in kl_data.items():
        if not values:
            continue
            
        values.sort(key=lambda x: x[0])
        x = [v[0] for v in values]
        y = [v[1] for v in values]
        
        label = comparison_labels.get(dir_name, dir_name)
        color = colors.get(dir_name, '#1f77b4')
        marker = markers.get(dir_name, 'o')
        
        ax1.plot(x, y, marker=marker, label=label, linestyle='-', 
                color=color, markersize=8, linewidth=2.5, 
                markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.5)
    
    ax1.set_ylim(0.7, 1.0)
    ax1.set_title('Pairwise Accuracy vs KL Distance', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Pairwise Accuracy', fontsize=12)
    ax1.set_xlabel('KL Distance', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.legend(fontsize=10, loc='best')
    
    # 绘制Compute Budget图
    for dir_name, values in budget_data.items():
        if not values:
            continue
            
        values.sort(key=lambda x: x[0])
        x = [v[0] for v in values]
        y = [v[1] for v in values]
        
        label = comparison_labels.get(dir_name, dir_name)
        color = colors.get(dir_name, '#1f77b4')
        marker = markers.get(dir_name, 'o')
        
        ax2.plot(x, y, marker=marker, label=label, linestyle='-', 
                color=color, markersize=8, linewidth=2.5, 
                markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.5)
    
    ax2.set_ylim(0.7, 1.0)
    ax2.set_title('Pairwise Accuracy vs Compute Budget', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Pairwise Accuracy', fontsize=12)
    ax2.set_xlabel('Compute FLOPs', fontsize=12)
    ax2.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend(fontsize=10, loc='best')
    
    # 设置整体标题
    # fig.suptitle('', 
    #              fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig('judge_lrm_selene_comparison.pdf', format='pdf', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("已生成对比图: judge_lrm_selene_comparison.pdf")

# 运行对比分析
if __name__ == "__main__":
    create_comparison_plot()