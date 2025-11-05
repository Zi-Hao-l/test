# 并行化训练测试指南

**目标：** 验证并行训练功能是否正常工作，并测量性能提升

---

## 🎯 测试方式选择

### **方式 1: 在 Databricks 中测试（推荐）✨**

这是最推荐的方式，因为：
- ✅ 真实生产环境
- ✅ 数据文件都在 Databricks 上
- ✅ 所有依赖已安装
- ✅ 可以利用集群的多核 CPU

### **方式 2: 本地测试（需要配置环境）**

如果需要在本地测试，需要先安装依赖。

---

## 📋 方式 1: Databricks 测试（推荐）

### **步骤 1: 上传测试笔记本**

1. 在 Databricks 中创建新笔记本
2. 复制 [Test_Parallelization_Databricks.py](Test_Parallelization_Databricks.py) 的内容
3. 或者直接上传该文件到 Databricks

### **步骤 2: 配置测试参数**

在笔记本的第一个 cell（第 15-24 行）中，可以修改：

```python
# 测试参数
only_node = "Haematological malignancy"  # 只测试单个节点（快速测试）
# only_node = None  # 测试所有节点（完整测试）

raise_on_error = False  # 建议设为 False，这样单个节点失败不会终止测试
```

**建议：**
- **快速测试**：保持 `only_node = "Haematological malignancy"` (约 30 分钟)
- **完整测试**：设置 `only_node = None` (取决于节点数量)

### **步骤 3: 运行测试**

1. 点击 "Run All" 运行所有 cell
2. 观察输出，测试会自动：
   - ✓ 运行并行训练
   - ✓ 运行顺序训练
   - ✓ 对比性能
   - ✓ 生成可视化图表

### **步骤 4: 查看结果**

测试会输出以下内容：

#### **并行训练结果：**
```
✓ 并行训练完成！
训练时间: 1847.32 秒 (30.79 分钟)
成功训练节点数: 3

节点训练结果:
  Haematological malignancy:
    训练准确率: 0.9520
    验证准确率: 0.9450
```

#### **性能对比：**
```
性能提升:
  加速比: 7.89x
  节省时间: 4234.18 秒 (70.57 分钟)
  效率提升: 87.3%
```

#### **可视化图表：**
- 训练时间对比柱状图
- 时间节省饼图

---

## 📋 方式 2: 本地测试

### **前置要求：**

1. **安装 Python 依赖**

```bash
# 进入项目目录
cd d:\9900\working_branch\working_branch

# 安装依赖（如果有 requirements.txt）
pip install -r requirements.txt

# 或手动安装需要的包
pip install pyyaml polars scikit-learn joblib numpy pandas
```

2. **确保数据文件可访问**

本地测试需要数据文件，检查配置中的数据路径是否正确。

### **运行测试：**

```bash
python test_parallelization.py
```

### **常见问题：**

#### **问题 1: `ModuleNotFoundError: No module named 'yaml'`**
```bash
pip install pyyaml
```

#### **问题 2: 数据文件找不到**
```python
# 修改 base_config.py 中的数据路径
# 或设置环境变量指向本地数据
```

#### **问题 3: 编码错误（Windows）**
```bash
# 使用 UTF-8 编码运行
python -c "import sys; sys.stdout.reconfigure(encoding='utf-8'); exec(open('test_parallelization.py').read())"
```

---

## 🚀 快速测试：直接修改 Training_model.py

如果不想运行单独的测试脚本，可以直接修改 [Training_model.py](Training_model.py) 来测试：

### **修改第 56-57 行：**

**原代码（顺序训练）：**
```python
trainer = BatchModelTrainer()
stats = trainer.train_all_models(raise_on_error=raise_on_error)
```

**改为并行训练：**
```python
import time

trainer = BatchModelTrainer()

# 并行训练（测试）
print("\n开始并行训练...")
start_time = time.time()
stats = trainer.train_all_models_parallel(raise_on_error=raise_on_error)
parallel_time = time.time() - start_time

print(f"\n并行训练完成！")
print(f"训练时间: {parallel_time:.2f} 秒 ({parallel_time/60:.2f} 分钟)")
print(f"成功训练节点数: {len(stats)}")
```

### **运行 Training_model.py**

在 Databricks 中直接运行修改后的 `Training_model.py`。

---

## 📊 预期结果

### **单节点测试** (`only_node = "Haematological malignancy"`)

| 指标 | 顺序训练 | 并行训练 | 说明 |
|------|----------|----------|------|
| 训练时间 | 约 30 分钟 | 约 30 分钟 | 单节点时无并行优势 |
| 结果 | ✓ 成功 | ✓ 成功 | 结果应该一致 |

**结论：** 单节点时，并行和顺序训练时间相近（因为只有 1 个节点，无法并行）。

---

### **多节点测试** (`only_node = None`)

假设有 10 个节点，每个节点 30 分钟：

| 指标 | 顺序训练 | 并行训练 | 提升 |
|------|----------|----------|------|
| 训练时间 | 300 分钟 (5 小时) | 38 分钟 | **8x** ⚡ |
| CPU 利用率 | ~12.5% | ~100% | 充分利用资源 |
| 结果准确率 | 0.952 | 0.952 | 结果一致 |

**结论：** 多节点时，并行训练有显著性能提升！

---

## ✅ 验收标准

### **测试通过的标志：**

1. ✓ **并行训练成功完成**
   - 无错误或异常
   - 所有节点都完成训练

2. ✓ **性能有提升**（多节点情况）
   - 加速比 > 1.5x（理想情况 5-10x）
   - 训练时间明显减少

3. ✓ **结果一致性**
   - 并行训练和顺序训练的准确率差异 < 5%
   - 训练的节点数量一致

4. ✓ **日志清晰**
   - 可以看到 `[PARALLEL]` 标记
   - 可以看到进度信息（1/N, 2/N, ...）

---

## 🐛 故障排查

### **问题 1: 进程卡住不动**

**症状：** 程序运行一段时间后没有任何输出

**可能原因：**
- 数据序列化失败
- 进程死锁

**解决方案：**
```python
# 减少并行度
stats = trainer.train_all_models_parallel(max_workers=2)
```

---

### **问题 2: 内存不足 (OOM)**

**症状：** 错误信息包含 "MemoryError" 或 "Out of Memory"

**可能原因：**
- 并行度过高，每个进程复制一份数据

**解决方案：**
```python
# 限制并行度
stats = trainer.train_all_models_parallel(max_workers=2)

# 或者使用顺序训练
stats = trainer.train_all_models()
```

---

### **问题 3: 性能提升不明显**

**症状：** 并行训练只比顺序训练快一点点

**可能原因：**
- RandomForest 的 `n_jobs` 设置过高，与进程级并行冲突
- CPU 核心数不足

**解决方案：**
```python
# 确保 RF_N_JOBS=1（已在 Training_model.py 中设置）
os.environ["RF_N_JOBS"] = "1"

# 检查 CPU 核心数
import multiprocessing
print(f"CPU cores: {multiprocessing.cpu_count()}")
```

---

### **问题 4: 结果不一致**

**症状：** 并行训练和顺序训练的准确率差异很大

**可能原因：**
- 随机种子未固定
- 数据隔离问题

**解决方案：**
```python
# 检查 training.py 中的随机种子设置
self.random_seed = 42

# 检查数据隔离是否生效
# 应该看到日志: "DATA ISOLATION: Splitting train/validation sets for entire tree"
```

---

## 📞 需要帮助？

如果测试遇到问题：

1. **查看日志**：复制完整的错误信息
2. **检查环境**：确认 CPU 核心数、内存大小
3. **简化测试**：从单节点测试开始（`only_node = "Haematological malignancy"`）
4. **降低并行度**：尝试 `max_workers=2`

---

## 🎉 测试成功后

如果测试通过，可以：

1. **更新 Training_model.py**：将第 57 行改为使用 `train_all_models_parallel()`
2. **提交代码**：创建新的 git commit
3. **运行生产训练**：在完整数据集上使用并行训练

**修改 Training_model.py：**
```python
# 第 57 行改为：
stats = trainer.train_all_models_parallel(raise_on_error=raise_on_error)
```

---

## 📝 测试检查清单

- [ ] 已创建/上传 Test_Parallelization_Databricks.py 到 Databricks
- [ ] 配置测试参数（only_node, raise_on_error）
- [ ] 运行并行训练测试
- [ ] 运行顺序训练测试
- [ ] 查看性能对比结果
- [ ] 验证结果一致性
- [ ] 检查日志输出（[PARALLEL] 标记）
- [ ] 确认性能提升符合预期
- [ ] （如果满意）更新 Training_model.py 使用并行训练

---

**测试完成时间估计：**
- 单节点测试：约 60 分钟（30 分钟并行 + 30 分钟顺序）
- 完整测试（10 个节点）：约 5.5 小时（38 分钟并行 + 300 分钟顺序）

**建议：先做单节点测试验证功能，再做完整测试验证性能。**
