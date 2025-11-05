# Databricks notebook source
# MAGIC %md
# MAGIC # 并行化训练测试
# MAGIC
# MAGIC 本笔记本用于测试和对比顺序训练与并行训练的性能
# MAGIC
# MAGIC **测试内容:**
# MAGIC 1. 验证并行训练功能是否正常
# MAGIC 2. 对比顺序训练和并行训练的时间
# MAGIC 3. 验证结果一致性

# COMMAND ----------

import os
import sys
import time
import multiprocessing

# 设置环境变量
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# 训练参数（与 Training_model.py 一致）
raise_on_error = True
disable_dm = True
rf_n_jobs = 1
cv_n_jobs = 1
only_node = "Haematological malignancy"  # 可以改为 None 测试所有节点
prefilter_topk = 200
prefilter_scan_max = 5000
prefilter_chunk_size = 1000

if disable_dm:
    os.environ["MCH_DISABLE_DM"] = "1"

os.environ["RF_N_JOBS"] = str(rf_n_jobs)
os.environ["CV_N_JOBS"] = str(cv_n_jobs)
os.environ["MCH_PREFILTER_TOPK"] = str(prefilter_topk)
os.environ["MCH_PREFILTER_SCAN_MAX"] = str(prefilter_scan_max)
os.environ["MCH_PREFILTER_CHUNK_SIZE"] = str(prefilter_chunk_size)
if only_node:
    os.environ["MCH_ONLY_NODE"] = only_node

print("Environment variables set.")
print(f"CPU cores available: {multiprocessing.cpu_count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 测试 1: 并行训练

# COMMAND ----------

sys.path.append(r"/Workspace/9900-f18a-cake/working_branch/src")
from mch.models.training import BatchModelTrainer

print("=" * 80)
print("测试并行训练")
print("=" * 80)

trainer_parallel = BatchModelTrainer()

print("\n开始并行训练...")
start_time = time.time()

try:
    stats_parallel = trainer_parallel.train_all_models_parallel(raise_on_error=False)
    parallel_time = time.time() - start_time

    print(f"\n✓ 并行训练完成！")
    print(f"训练时间: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")
    print(f"成功训练节点数: {len(stats_parallel)}")

    # 显示结果
    print("\n节点训练结果:")
    for node_name, node_stats in stats_parallel.items():
        val_acc = node_stats.get('val_accuracy', 0)
        train_acc = node_stats.get('train_accuracy', 0)
        print(f"  {node_name}:")
        print(f"    训练准确率: {train_acc:.4f}")
        print(f"    验证准确率: {val_acc:.4f}")

    parallel_success = True

except Exception as e:
    print(f"\n✗ 并行训练失败: {e}")
    import traceback
    traceback.print_exc()
    parallel_success = False
    parallel_time = 0

# COMMAND ----------

# MAGIC %md
# MAGIC ## 测试 2: 顺序训练（对比）

# COMMAND ----------

if parallel_success:
    print("=" * 80)
    print("测试顺序训练（用于对比）")
    print("=" * 80)

    trainer_sequential = BatchModelTrainer()

    print("\n开始顺序训练...")
    start_time = time.time()

    try:
        stats_sequential = trainer_sequential.train_all_models(raise_on_error=False)
        sequential_time = time.time() - start_time

        print(f"\n✓ 顺序训练完成！")
        print(f"训练时间: {sequential_time:.2f} 秒 ({sequential_time/60:.2f} 分钟)")
        print(f"成功训练节点数: {len(stats_sequential)}")

        sequential_success = True

    except Exception as e:
        print(f"\n✗ 顺序训练失败: {e}")
        import traceback
        traceback.print_exc()
        sequential_success = False
        sequential_time = 0
else:
    print("跳过顺序训练（并行训练失败）")
    sequential_success = False

# COMMAND ----------

# MAGIC %md
# MAGIC ## 测试 3: 性能对比分析

# COMMAND ----------

if parallel_success and sequential_success:
    print("=" * 80)
    print("性能对比分析")
    print("=" * 80)

    # 创建对比 DataFrame
    import pandas as pd

    comparison_data = {
        "方法": ["顺序训练", "并行训练"],
        "时间(秒)": [sequential_time, parallel_time],
        "时间(分钟)": [sequential_time/60, parallel_time/60],
        "节点数": [len(stats_sequential), len(stats_parallel)]
    }

    comparison_df = pd.DataFrame(comparison_data)

    print("\n训练时间对比:")
    display(comparison_df)

    # 计算加速比
    if parallel_time > 0:
        speedup = sequential_time / parallel_time
        time_saved = sequential_time - parallel_time

        print(f"\n性能提升:")
        print(f"  加速比: {speedup:.2f}x")
        print(f"  节省时间: {time_saved:.2f} 秒 ({time_saved/60:.2f} 分钟)")
        print(f"  效率提升: {(time_saved/sequential_time*100):.1f}%")

        # 可视化
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # 时间对比柱状图
        methods = ['顺序训练', '并行训练']
        times = [sequential_time/60, parallel_time/60]
        colors = ['#ff6b6b', '#4ecdc4']

        ax1.bar(methods, times, color=colors)
        ax1.set_ylabel('时间 (分钟)')
        ax1.set_title('训练时间对比')
        ax1.set_ylim(0, max(times) * 1.2)

        # 在柱子上显示数值
        for i, v in enumerate(times):
            ax1.text(i, v + max(times)*0.02, f'{v:.2f}', ha='center', va='bottom')

        # 加速比饼图
        ax2.pie([parallel_time, time_saved],
                labels=['并行训练时间', '节省时间'],
                colors=['#4ecdc4', '#95e1d3'],
                autopct='%1.1f%%',
                startangle=90)
        ax2.set_title(f'时间节省 (加速比: {speedup:.2f}x)')

        plt.tight_layout()
        plt.show()

    # 结果一致性检查
    print("\n结果一致性检查:")

    if set(stats_sequential.keys()) == set(stats_parallel.keys()):
        print("✓ 训练的节点集合一致")

        # 比较每个节点的准确率
        accuracy_comparison = []
        for node in stats_sequential.keys():
            seq_acc = stats_sequential[node].get('val_accuracy', 0)
            par_acc = stats_parallel[node].get('val_accuracy', 0)
            diff = abs(seq_acc - par_acc)

            accuracy_comparison.append({
                "节点": node,
                "顺序训练准确率": seq_acc,
                "并行训练准确率": par_acc,
                "差异": diff
            })

        accuracy_df = pd.DataFrame(accuracy_comparison)
        print("\n准确率对比:")
        display(accuracy_df)

        max_diff = accuracy_df["差异"].max()
        if max_diff < 0.05:
            print(f"\n✓ 所有节点的准确率差异 < 5% (最大差异: {max_diff:.4f})")
        else:
            print(f"\n⚠ 部分节点准确率差异较大 (最大差异: {max_diff:.4f})")
    else:
        print("✗ 训练的节点集合不一致")

else:
    print("无法进行性能对比（某个测试失败）")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 测试总结

# COMMAND ----------

print("=" * 80)
print("测试总结")
print("=" * 80)

summary = []

if parallel_success:
    summary.append("✓ 并行训练功能正常")
else:
    summary.append("✗ 并行训练功能失败")

if sequential_success:
    summary.append("✓ 顺序训练功能正常")
else:
    summary.append("✗ 顺序训练功能失败")

if parallel_success and sequential_success:
    if 'speedup' in locals():
        summary.append(f"✓ 并行训练加速比: {speedup:.2f}x")

    if 'max_diff' in locals() and max_diff < 0.05:
        summary.append("✓ 训练结果一致性良好")

for item in summary:
    print(f"  {item}")

print("\n" + "=" * 80)

# 推荐
if parallel_success and 'speedup' in locals() and speedup > 1.5:
    print("\n✨ 推荐: 在 Training_model.py 中使用并行训练！")
    print("   将第 57 行改为:")
    print("   stats = trainer.train_all_models_parallel(raise_on_error=raise_on_error)")
