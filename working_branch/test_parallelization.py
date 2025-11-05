"""
测试并行化训练功能
对比顺序训练和并行训练的性能和结果
"""
import os
import sys
import time
from pathlib import Path

# 添加 src 到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

# 设置环境变量（与 Training_model.py 一致）
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# 训练参数
os.environ["MCH_DISABLE_DM"] = "1"
os.environ["RF_N_JOBS"] = "1"
os.environ["CV_N_JOBS"] = "1"
os.environ["MCH_PREFILTER_TOPK"] = "200"
os.environ["MCH_PREFILTER_SCAN_MAX"] = "5000"
os.environ["MCH_PREFILTER_CHUNK_SIZE"] = "1000"

# 如果只想测试特定节点，取消下面的注释
# os.environ["MCH_ONLY_NODE"] = "Haematological malignancy"

print("=" * 80)
print("并行化训练测试脚本")
print("=" * 80)

# 导入训练器
from mch.models.training import BatchModelTrainer

# ============================================================================
# 测试 1: 基本功能测试 - 验证并行训练能否正常运行
# ============================================================================
print("\n" + "=" * 80)
print("测试 1: 并行训练基本功能测试")
print("=" * 80)

trainer = BatchModelTrainer()

print("\n开始并行训练...")
try:
    start_time = time.time()
    stats_parallel = trainer.train_all_models_parallel(raise_on_error=False)
    parallel_time = time.time() - start_time

    print(f"\n✓ 并行训练完成！")
    print(f"  训练时间: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")
    print(f"  成功节点数: {len(stats_parallel)}")
    print(f"  节点列表: {list(stats_parallel.keys())}")

    # 显示每个节点的指标
    print("\n节点训练结果:")
    for node_name, node_stats in stats_parallel.items():
        val_acc = node_stats.get('val_accuracy', 0)
        train_acc = node_stats.get('train_accuracy', 0)
        print(f"  - {node_name}:")
        print(f"      训练准确率: {train_acc:.4f}")
        print(f"      验证准确率: {val_acc:.4f}")

    parallel_success = True

except Exception as e:
    print(f"\n✗ 并行训练失败: {e}")
    import traceback
    traceback.print_exc()
    parallel_success = False
    parallel_time = 0


# ============================================================================
# 测试 2: 性能对比 - 顺序训练 vs 并行训练
# ============================================================================
print("\n" + "=" * 80)
print("测试 2: 性能对比（顺序训练 vs 并行训练）")
print("=" * 80)

if parallel_success:
    print("\n开始顺序训练（用于对比）...")

    # 创建新的训练器实例
    trainer_seq = BatchModelTrainer()

    try:
        start_time = time.time()
        stats_sequential = trainer_seq.train_all_models(raise_on_error=False)
        sequential_time = time.time() - start_time

        print(f"\n✓ 顺序训练完成！")
        print(f"  训练时间: {sequential_time:.2f} 秒 ({sequential_time/60:.2f} 分钟)")
        print(f"  成功节点数: {len(stats_sequential)}")

        # 性能对比
        print("\n" + "=" * 80)
        print("性能对比结果")
        print("=" * 80)

        print(f"\n训练时间对比:")
        print(f"  顺序训练: {sequential_time:.2f} 秒 ({sequential_time/60:.2f} 分钟)")
        print(f"  并行训练: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")

        if parallel_time > 0:
            speedup = sequential_time / parallel_time
            time_saved = sequential_time - parallel_time
            print(f"\n性能提升:")
            print(f"  加速比: {speedup:.2f}x")
            print(f"  节省时间: {time_saved:.2f} 秒 ({time_saved/60:.2f} 分钟)")
            print(f"  时间减少: {(time_saved/sequential_time*100):.1f}%")

        # 结果一致性检查
        print(f"\n结果一致性检查:")
        print(f"  顺序训练节点数: {len(stats_sequential)}")
        print(f"  并行训练节点数: {len(stats_parallel)}")

        if set(stats_sequential.keys()) == set(stats_parallel.keys()):
            print(f"  ✓ 训练的节点一致")

            # 检查每个节点的准确率是否接近
            accuracy_match = True
            for node in stats_sequential.keys():
                seq_acc = stats_sequential[node].get('val_accuracy', 0)
                par_acc = stats_parallel[node].get('val_accuracy', 0)
                diff = abs(seq_acc - par_acc)

                # 由于随机性，允许小的差异
                if diff > 0.05:  # 5% 差异阈值
                    print(f"  ⚠ {node}: 准确率差异较大 (顺序: {seq_acc:.4f}, 并行: {par_acc:.4f}, 差异: {diff:.4f})")
                    accuracy_match = False

            if accuracy_match:
                print(f"  ✓ 所有节点的准确率基本一致")
        else:
            print(f"  ✗ 训练的节点不一致")
            print(f"    顺序训练: {set(stats_sequential.keys())}")
            print(f"    并行训练: {set(stats_parallel.keys())}")

    except Exception as e:
        print(f"\n✗ 顺序训练失败: {e}")
        import traceback
        traceback.print_exc()
else:
    print("\n跳过性能对比（并行训练失败）")


# ============================================================================
# 测试 3: CPU 利用率测试（仅显示建议）
# ============================================================================
print("\n" + "=" * 80)
print("测试 3: CPU 利用率监控建议")
print("=" * 80)

import multiprocessing
cpu_count = multiprocessing.cpu_count()

print(f"\nCPU 信息:")
print(f"  CPU 核心数: {cpu_count}")
print(f"  推荐并行度: {max(1, cpu_count - 1)}")

print(f"\n如需监控 CPU 利用率，可以:")
print(f"  Windows: 打开任务管理器 -> 性能 -> CPU")
print(f"  Linux: 运行 'htop' 或 'top' 命令")
print(f"  Python: 使用 'psutil' 库监控")


# ============================================================================
# 测试总结
# ============================================================================
print("\n" + "=" * 80)
print("测试总结")
print("=" * 80)

if parallel_success:
    print("\n✓ 并行化训练功能正常工作！")
    print(f"✓ 成功训练 {len(stats_parallel)} 个节点")
    if 'speedup' in locals() and speedup > 1:
        print(f"✓ 性能提升 {speedup:.2f}x")
else:
    print("\n✗ 并行化训练测试失败")
    print("请检查错误信息并修复问题")

print("\n" + "=" * 80)
print("测试完成")
print("=" * 80)
