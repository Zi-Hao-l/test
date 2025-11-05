"""
快速测试代码片段
可以直接复制到 Training_model.py 的第 56-60 行来替换原有的训练代码
"""

# ============================================================================
# 快速测试并行训练（替换 Training_model.py 的第 56-60 行）
# ============================================================================

import time

sys.path.append(r"/Workspace/9900-f18a-cake/working_branch/src")
from mch.models.training import BatchModelTrainer

# 创建训练器
trainer = BatchModelTrainer()

# ============================================================================
# 选项 1: 仅测试并行训练
# ============================================================================
print("=" * 80)
print("开始并行训练...")
print("=" * 80)

start_time = time.time()
stats = trainer.train_all_models_parallel(raise_on_error=raise_on_error)
parallel_time = time.time() - start_time

print("\n" + "=" * 80)
print("并行训练完成！")
print("=" * 80)
print(f"训练时间: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")
print(f"成功训练节点数: {len(stats)}")
print(f"节点列表: {list(stats.keys())}")

# 显示每个节点的结果
print("\n节点训练结果:")
for node_name, node_stats in stats.items():
    val_acc = node_stats.get('val_accuracy', 0)
    train_acc = node_stats.get('train_accuracy', 0)
    print(f"  {node_name}:")
    print(f"    训练准确率: {train_acc:.4f}")
    print(f"    验证准确率: {val_acc:.4f}")

# 保留原有的 display(stats) 如果需要
display(stats)


# ============================================================================
# 选项 2: 对比测试（并行 vs 顺序）
# ============================================================================
"""
如果想对比性能，使用这段代码：

import time
import multiprocessing

trainer = BatchModelTrainer()

print("=" * 80)
print(f"系统信息: CPU 核心数 = {multiprocessing.cpu_count()}")
print("=" * 80)

# 并行训练
print("\n" + "=" * 80)
print("测试 1: 并行训练")
print("=" * 80)

start_time = time.time()
stats_parallel = trainer.train_all_models_parallel(raise_on_error=False)
parallel_time = time.time() - start_time

print(f"\n✓ 并行训练完成")
print(f"  时间: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")
print(f"  节点数: {len(stats_parallel)}")

# 顺序训练
print("\n" + "=" * 80)
print("测试 2: 顺序训练（对比）")
print("=" * 80)

trainer_seq = BatchModelTrainer()
start_time = time.time()
stats_sequential = trainer_seq.train_all_models(raise_on_error=False)
sequential_time = time.time() - start_time

print(f"\n✓ 顺序训练完成")
print(f"  时间: {sequential_time:.2f} 秒 ({sequential_time/60:.2f} 分钟)")
print(f"  节点数: {len(stats_sequential)}")

# 性能对比
print("\n" + "=" * 80)
print("性能对比结果")
print("=" * 80)

if parallel_time > 0:
    speedup = sequential_time / parallel_time
    time_saved = sequential_time - parallel_time

    print(f"\n顺序训练: {sequential_time:.2f} 秒 ({sequential_time/60:.2f} 分钟)")
    print(f"并行训练: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")
    print(f"\n性能提升:")
    print(f"  加速比: {speedup:.2f}x")
    print(f"  节省时间: {time_saved:.2f} 秒 ({time_saved/60:.2f} 分钟)")
    print(f"  效率提升: {(time_saved/sequential_time*100):.1f}%")

    if speedup > 1.5:
        print("\n✨ 推荐: 使用并行训练！")

# 使用并行训练的结果
stats = stats_parallel
display(stats)
"""


# ============================================================================
# 选项 3: 最简单的修改（只改一行）
# ============================================================================
"""
最简单的修改：只需要将 Training_model.py 的第 57 行：

    stats = trainer.train_all_models(raise_on_error=raise_on_error)

改为：

    stats = trainer.train_all_models_parallel(raise_on_error=raise_on_error)

就完成了！其他代码都不用改。
"""
