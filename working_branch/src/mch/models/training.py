import os, time, math, logging, heapq,sys

from pathlib import Path
from typing import Dict, Optional
import polars as pl
import pandas as pd
# ============================================================================
# 【DATA ISOLATION FIX - 修改】train_test_split 已不再使用，改用预定义的训练/验证集
# ============================================================================
# from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV  # 原代码
from sklearn.model_selection import StratifiedKFold, GridSearchCV  # 新代码：移除 train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import FunctionTransformer
import numpy as np

# ============================================================================
# 【PARALLELIZATION - 新增】添加并行化训练所需的导入
# ============================================================================
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

sys.path.append("/Workspace/9900-f18a-cake/working_branch/src")
from mch.models.differentialMethylationClassifier import DifferentialMethylation
from mch.config.settings import mvalue_df, main_tree, DATA_DIR
from mch.config.modelTrainingParameters import parameter_grid, resultsDirectory

logger = logging.getLogger("mch.training")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    (DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(str(DATA_DIR / "logs" / "training.log"), encoding="utf-8")
    fh.setFormatter(fmt); fh.setLevel(logging.INFO)
    sh = logging.StreamHandler(); sh.setFormatter(fmt); sh.setLevel(logging.INFO)
    logger.addHandler(fh); logger.addHandler(sh)

def _replace_inf(X):
    X = np.asarray(X, dtype=np.float64)
    mask = ~np.isfinite(X)  # True for nan/inf/-inf
    X[mask] = np.nan
    X = np.clip(X, -3.4e38, 3.4e38)
    return X

def _prefilter_polars_chunked(df_pl: pl.DataFrame, topk: int, id_col: str = "biosample_id"):
    """
    Select the top k features by column variance, 
    perform block scanning, and limit the scan to reduce peak memory usage. 
    Return the streamlined df file, preserving column names.
    """
    scan_max = int(os.getenv("MCH_PREFILTER_SCAN_MAX", "20000"))   # Max columns to scan
    chunk_size = int(os.getenv("MCH_PREFILTER_CHUNK_SIZE", "5000"))  # Max columns per chunk
    feat_cols = [c for c in df_pl.columns if c != id_col]
    logger.info(
        "Prefilter start: input shape=(%d,%d), candidates=%d, topk=%d, scan_max=%d, chunk_size=%d",
        df_pl.height, df_pl.width, len(feat_cols), topk, scan_max, chunk_size
    )
    if topk <= 0 or len(feat_cols) <= topk:
        kept = feat_cols if topk <= 0 else feat_cols[:topk]
        logger.info("Prefilter bypass: kept=%d", len(kept))
        return df_pl.select([id_col, *kept]), kept

    if scan_max > 0:
        feat_cols = feat_cols[:min(scan_max, len(feat_cols))]

    heap: list[tuple[float, str]] = []  # min-heap of (variance, column_name)
    scanned = 0
    for i in range(0, len(feat_cols), chunk_size):
        cols = feat_cols[i:i + chunk_size]
        # calculate variance for the chunk
        var_row = df_pl.select([pl.col(c).cast(pl.Float64, strict=False).var().alias(c) for c in cols]).to_dicts()[0]
        for c, v in var_row.items():
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                continue
            if len(heap) < topk:
                heapq.heappush(heap, (v, c))
            elif v > heap[0][0]:
                heapq.heapreplace(heap, (v, c))
        scanned = i + len(cols)
        logger.info("Prefilter progress: scanned %d/%d columns", scanned, len(feat_cols))

    kept_cols = [c for _, c in sorted(heap, key=lambda x: x[0], reverse=True)]
    df_small = df_pl.select([id_col, *kept_cols])
    logger.info("Prefilter done: kept %d features", len(kept_cols))
    return df_small, kept_cols

class BatchModelTrainer:
    """Handles training of multiple models across the disease tree."""

    def __init__(self, tree=main_tree):
        self.tree = tree
        self.models: Dict[str, RandomForestClassifier] = {}
        self.training_stats: Dict[str, Dict] = {}
        self.dataDirectory = DATA_DIR
        self.resultsDirectory = resultsDirectory
        self.filteredMValueFile = mvalue_df
        # Configuration environment variables (set by run_training.py)
        self.disable_dm = (os.getenv("MCH_DISABLE_DM", "0") == "1")
        self.rf_n_jobs = int(os.getenv("RF_N_JOBS", "1"))
        self.cv_n_jobs = int(os.getenv("CV_N_JOBS", "1"))
        self.prefilter_topk = int(os.getenv("MCH_PREFILTER_TOPK", "200"))
        self.only_node = os.getenv("MCH_ONLY_NODE")
        self.rf_params = {
            "n_estimators": int(os.getenv("RF_N_ESTIMATORS", "50")),
            "max_depth": int(os.getenv("RF_MAX_DEPTH", "10")),
        }

        # ============================================================================
        # 【DATA ISOLATION FIX - 新增】标志，用于追踪是否已经分割训练/验证集
        # ============================================================================
        self.validation_split_done = False
        self.validation_ratio = 0.2  # 默认20%作为验证集
        self.random_seed = 42  # 固定随机种子保证可重复性

    # ============================================================================
    # 【PARALLELIZATION - 新增】单节点训练方法，用于并行执行
    # ============================================================================
    def _train_single_node(self, node: str, save_dir: Optional[Path] = None) -> Dict:
        """
        Train a single node's classifier.

        This method contains all the logic for training one node, extracted from
        train_all_models to enable parallel execution.

        Args:
            node: Name of the node to train
            save_dir: Optional directory to save the model

        Returns:
            Dictionary containing training statistics for this node
        """
        try:
            logger.info(f"[PARALLEL] Training model for node: {node}")

            # 步骤1: 准备节点数据
            result = self._prepare_node_data(node)
            if result is None:
                logger.warning(f"[PARALLEL] No data prepared for {node}, skipping")
                return {}
            nodeData, design = result

            # 步骤2: 预过滤特征
            effective_topk = self.prefilter_topk if self.disable_dm else 0
            nodeData_pf, kept_cols = _prefilter_polars_chunked(nodeData, topk=effective_topk, id_col="biosample_id")
            X_all = nodeData_pf.select(kept_cols).to_pandas().astype("float32")
            y_all = design["cancerType"].to_pandas()

            # 步骤3: 移除稀有类别
            cls_counts = y_all.value_counts()
            rare = cls_counts[cls_counts < 2].index.tolist()
            if rare:
                shown = ", ".join(map(str, rare[:5])) + ("..." if len(rare) > 5 else "")
                logger.warning(f"[PARALLEL] {node}: Drop rare classes (<2 samples): {shown}")
                mask = ~y_all.isin(rare)
                X_all = X_all[mask]
                y_all = y_all[mask]

            if y_all.nunique() < 2:
                logger.warning(f"[PARALLEL] {node}: fewer than 2 classes, skipping")
                return {}

            # 步骤4: 使用预定义的训练/验证集分割
            diseaseTree = self.tree.find_node_by_name(node)
            if diseaseTree is None:
                logger.error(f"[PARALLEL] {node} not found in tree, skipping")
                return {}

            train_sample_ids = diseaseTree.training_samples
            val_sample_ids = diseaseTree.validation_samples
            logger.info(f"[PARALLEL] {node}: Using predefined split - train: {len(train_sample_ids)}, val: {len(val_sample_ids)}")

            biosample_ids = nodeData_pf["biosample_id"].to_pandas()
            train_mask = biosample_ids.isin(train_sample_ids)
            val_mask = biosample_ids.isin(val_sample_ids)

            X_train = X_all[train_mask]
            X_test = X_all[val_mask]
            y_train = y_all[train_mask]
            y_test = y_all[val_mask]

            logger.info(f"[PARALLEL] {node}: Train/Test shapes: X_train={X_train.shape}, X_test={X_test.shape}")

            if len(X_train) == 0:
                logger.error(f"[PARALLEL] {node}: No training samples, skipping")
                return {}
            if len(X_test) == 0:
                logger.warning(f"[PARALLEL] {node}: No validation samples")

            # 步骤5: 构建训练pipeline
            rf = RandomForestClassifier(
                random_state=42,
                n_jobs=self.rf_n_jobs,
                n_estimators=self.rf_params["n_estimators"],
                max_depth=self.rf_params["max_depth"],
            )

            if self.disable_dm:
                pipeline = Pipeline([("modelGeneration", rf)])
            else:
                pipeline = Pipeline([
                    ("replace_inf", FunctionTransformer(_replace_inf, validate=False)),
                    ("differentialMethylation", DifferentialMethylation()),
                    ("modelGeneration", rf),
                ])

            # 步骤6: 训练模型
            if not parameter_grid:
                pipeline.fit(X_train, y_train)
                trained_model = pipeline
                best_params = None
            else:
                min_cls_train = y_train.value_counts().min()
                n_splits = max(2, min(3, int(min_cls_train))) if min_cls_train >= 2 else 2
                stratified_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

                search = GridSearchCV(
                    pipeline,
                    param_grid=parameter_grid,
                    scoring='accuracy',
                    cv=stratified_cv,
                    verbose=2,
                    n_jobs=self.cv_n_jobs,
                    error_score='raise',
                )
                search.fit(X_train, y_train)
                trained_model = search.best_estimator_
                best_params = search.best_params_
                logger.info(f"[PARALLEL] {node}: Best params: {best_params}")

            # 步骤7: 评估模型
            metrics = {}
            if X_test is not None and len(X_test) > 0:
                y_pred = trained_model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                metrics = {
                    "accuracy": float(acc),
                    "macro_f1": float(report.get("macro avg", {}).get("f1-score", float("nan"))),
                    "weighted_f1": float(report.get("weighted avg", {}).get("f1-score", float("nan"))),
                }
                logger.info(f"[PARALLEL] {node}: Test accuracy={metrics['accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}")

            # 步骤8: 提取特征重要性
            top_features = None
            try:
                importances = trained_model.named_steps["modelGeneration"].feature_importances_
                idx = np.argsort(importances)[::-1][:10]
                top_features = [{"feature": kept_cols[i], "importance": float(importances[i])} for i in idx]
            except Exception:
                top_features = None

            # 步骤9: 收集统计信息
            stats = {
                "node_name": node,
                "n_samples_total": int(len(y_all)),
                "n_samples_train": int(len(y_train)),
                "n_samples_test": int(len(X_test)) if X_test is not None else 0,
                "n_features": int(len(kept_cols)),
                "classes": sorted(map(str, y_all.unique())),
                "metrics": metrics,
                "top_features": top_features,
                "best_params": best_params,
                "model": trained_model,  # 返回训练好的模型
            }

            logger.info(f"[PARALLEL] {node}: Training completed successfully")
            return stats

        except Exception as e:
            logger.exception(f"[PARALLEL] Error training node {node}: {e}")
            return {"node_name": node, "error": str(e)}

    def train_all_models(self, save_dir: Optional[Path] = None, raise_on_error: bool = False) -> Dict:
        """
        Trains models for all nodes in the disease tree.
        """
        # ============================================================================
        # 【DATA ISOLATION FIX - 新增】在训练开始前，预先分配所有节点的训练/验证集
        # 这样可以确保验证集不会泄露到训练数据中，并且在层次结构中保持一致性
        # ============================================================================
        if not self.validation_split_done:
            logger.info("=" * 80)
            logger.info("DATA ISOLATION: Splitting train/validation sets for entire tree")
            logger.info("Validation ratio: %.2f, Random seed: %d", self.validation_ratio, self.random_seed)
            logger.info("=" * 80)

            # 调用 DiseaseTree 的 split_validation_training 方法
            # 该方法会递归地为树的每个节点分配训练和验证样本
            self.tree.split_validation_training(
                tree=self.tree,
                validation_ratio=self.validation_ratio,
                random_seed=self.random_seed
            )
            self.validation_split_done = True
            logger.info("DATA ISOLATION: Train/validation split completed successfully")

        nodes = self.tree.get_child_names()
        if self.only_node:
            nodes = [n for n in nodes if n == self.only_node]
            logger.info("Only training specified node: %s", self.only_node)

        for node in nodes:
            try:
                logger.info("Training model for node: %s", node)
                result = self._prepare_node_data(node)
                if result is None:
                    continue
                nodeData, design = result  # nodeData: pl.DataFrame, design: pl.DataFrame

                # only use top-k features after prefiltering
                effective_topk = self.prefilter_topk if self.disable_dm else 0
                nodeData_pf, kept_cols = _prefilter_polars_chunked(nodeData, topk=effective_topk, id_col="biosample_id")
                # only keep samples present in both nodeData and design
                X_all = nodeData_pf.select(kept_cols).to_pandas().astype("float32")
                y_all = design["cancerType"].to_pandas()

                # throw away rare classes (<2 samples)
                cls_counts = y_all.value_counts()
                rare = cls_counts[cls_counts < 2].index.tolist()
                if rare:
                    shown = ", ".join(map(str, rare[:5])) + ("..." if len(rare) > 5 else "")
                    logger.warning("Drop rare classes (<2 samples): %s", shown)
                    mask = ~y_all.isin(rare)
                    X_all = X_all[mask]
                    y_all = y_all[mask]
                # at least 2 classes needed
                if y_all.nunique() < 2:
                    logger.warning("Skip %s: fewer than 2 classes after dropping rare classes", node)
                    continue

                # ============================================================================
                # 【DATA ISOLATION FIX - 修改】使用预定义的训练/验证集，而不是随机分割
                # 原代码：随机分割可能导致验证集在不同层级间泄露
                # 新代码：使用已预先分配的训练和验证样本ID
                # ============================================================================

                # 原代码（已注释）：
                # X_train, X_test, y_train, y_test = train_test_split(
                #     X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
                # )
                # logger.info("Train/Test shapes: X_train=%s, X_test=%s", X_train.shape, X_test.shape)

                # 新代码：从当前节点获取预定义的训练和验证样本ID
                diseaseTree = self.tree.find_node_by_name(node)
                if diseaseTree is None:
                    logger.error("Node %s not found in tree, skipping", node)
                    continue

                train_sample_ids = diseaseTree.training_samples
                val_sample_ids = diseaseTree.validation_samples

                logger.info("DATA ISOLATION: Using predefined split - train: %d, validation: %d samples",
                           len(train_sample_ids), len(val_sample_ids))

                # 获取 biosample_id 列用于过滤
                biosample_ids = nodeData_pf["biosample_id"].to_pandas()

                # 根据预定义的样本ID分割数据
                train_mask = biosample_ids.isin(train_sample_ids)
                val_mask = biosample_ids.isin(val_sample_ids)

                X_train = X_all[train_mask]
                X_test = X_all[val_mask]
                y_train = y_all[train_mask]
                y_test = y_all[val_mask]

                logger.info("Train/Test shapes: X_train=%s, X_test=%s", X_train.shape, X_test.shape)

                # 验证数据分割的正确性
                if len(X_train) == 0:
                    logger.error("No training samples found for node %s, skipping", node)
                    continue
                if len(X_test) == 0:
                    logger.warning("No validation samples found for node %s", node)

                # build pipeline with/without DM step
                rf = RandomForestClassifier(
                    random_state=42,
                    n_jobs=self.rf_n_jobs,
                    n_estimators=self.rf_params["n_estimators"],
                    max_depth=self.rf_params["max_depth"],
                )
                if self.disable_dm:
                    logger.info("DM disabled")
                    pipeline = Pipeline([("modelGeneration", rf)])
                else:
                    # pipeline = Pipeline([
                        # ("differentialMethylation", DifferentialMethylation()),
                        # ("modelGeneration", rf),
                    # ])
                    logger.info("DM enabled")
                    pipeline = Pipeline([("replace_inf", FunctionTransformer(_replace_inf, validate=False)),
                                         ("differentialMethylation", DifferentialMethylation()),
                                         ("modelGeneration", rf),
                                         ])
                logger.info("Pipeline steps: %s", list(pipeline.named_steps.keys()))

                # set up cross-validation dynamically based on training data
                if not parameter_grid:
                    stratified_cv = None
                else:
                    min_cls_train = y_train.value_counts().min()
                    n_splits = max(2, min(3, int(min_cls_train))) if min_cls_train >= 2 else 2
                    stratified_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

                if not parameter_grid:
                    logger.warning("parameter_grid is None/empty, fit pipeline without grid search")
                    pipeline.fit(X_train, y_train)
                    self.models[node] = pipeline

                    # assess and collect stats
                    metrics = {}
                    if X_test is not None:
                        y_pred = pipeline.predict(X_test)
                        acc = accuracy_score(y_test, y_pred)
                        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                        metrics = {
                            "accuracy": float(acc),
                            "macro_f1": float(report.get("macro avg", {}).get("f1-score", float("nan"))),
                            "weighted_f1": float(report.get("weighted avg", {}).get("f1-score", float("nan"))),
                        }
                        logger.info("Test accuracy: %.4f, macro_f1: %.4f, weighted_f1: %.4f",
                                    metrics["accuracy"], metrics["macro_f1"], metrics["weighted_f1"])
                    # top 10 features by importance
                    top_features = None
                    try:
                        import numpy as np
                        importances = pipeline.named_steps["modelGeneration"].feature_importances_
                        idx = np.argsort(importances)[::-1][:10]
                        top_features = [{"feature": kept_cols[i], "importance": float(importances[i])} for i in idx]
                    except Exception:
                        top_features = None

                    self.training_stats[node] = {
                        "n_samples_total": int(len(y_all)),
                        "n_samples_train": int(len(y_train)),
                        "n_samples_test": int(0 if X_test is None else len(y_test)),
                        "n_features": int(len(kept_cols)),
                        "classes": sorted(map(str, y_all.unique())),
                        "metrics": metrics,
                        "top_features": top_features,
                    }
                else:
                    search = GridSearchCV(
                        pipeline,
                        param_grid=parameter_grid,
                        scoring='accuracy',
                        cv=stratified_cv,
                        verbose=2,
                        n_jobs=self.cv_n_jobs,
                        error_score='raise',
                    )
                    search.fit(X_train, y_train)
                    self.models[node] = search.best_estimator_

                    # assess and collect stats (after GridSearch)
                    metrics = {}
                    if X_test is not None:
                        y_pred = self.models[node].predict(X_test)
                        acc = accuracy_score(y_test, y_pred)
                        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                        metrics = {
                            "accuracy": float(acc),
                            "macro_f1": float(report.get("macro avg", {}).get("f1-score", float("nan"))),
                            "weighted_f1": float(report.get("weighted avg", {}).get("f1-score", float("nan"))),
                        }
                        logger.info("[GS] Test accuracy: %.4f, macro_f1: %.4f, weighted_f1: %.4f",
                                    metrics["accuracy"], metrics["macro_f1"], metrics["weighted_f1"])
                    top_features = None
                    try:
                        import numpy as np
                        importances = self.models[node].named_steps["modelGeneration"].feature_importances_
                        idx = np.argsort(importances)[::-1][:10]
                        top_features = [{"feature": kept_cols[i], "importance": float(importances[i])} for i in idx]
                    except Exception:
                        top_features = None
                    self.training_stats[node] = {
                        "n_samples_total": int(len(y_all)),
                        "n_samples_train": int(len(y_train)),
                        "n_samples_test": int(0 if X_test is None else len(y_test)),
                        "n_features": int(len(kept_cols)),
                        "classes": sorted(map(str, y_all.unique())),
                        "metrics": metrics,
                        "top_features": top_features,
                        "best_params": getattr(search, "best_params_", None),
                    }

                if save_dir:
                    logger.info("Model trained for %s, save_dir=%s", node, save_dir)
                else:
                    logger.info("Model trained for %s, not saved", node)

            except Exception:
                logger.exception("Error training model for %s", node)
                if raise_on_error:
                    raise
        return self.training_stats

    # ============================================================================
    # 【PARALLELIZATION - 新增】并行训练方法
    # ============================================================================
    def train_all_models_parallel(self, save_dir: Optional[Path] = None, raise_on_error: bool = False, max_workers: Optional[int] = None) -> Dict:
        """
        Train models for all nodes in parallel using ProcessPoolExecutor.

        This is the RECOMMENDED method for training multiple nodes as it can significantly
        reduce training time by utilizing multiple CPU cores.

        Args:
            save_dir: Optional directory to save models
            raise_on_error: If True, raise exception on first error; otherwise log and continue
            max_workers: Maximum number of parallel workers. If None, uses min(num_nodes, cpu_count-1)

        Returns:
            Dictionary mapping node names to their training statistics

        Performance:
            Sequential: N nodes × T minutes = N*T total minutes
            Parallel:   T minutes (with N workers)
            Speedup:    Up to Nx faster!
        """
        logger.info("=" * 80)
        logger.info("PARALLELIZATION: Starting parallel training")
        logger.info("=" * 80)

        # 步骤1: 数据隔离（与顺序训练相同）
        if not self.validation_split_done:
            logger.info("DATA ISOLATION: Splitting train/validation sets for entire tree")
            logger.info("Validation ratio: %.2f, Random seed: %d", self.validation_ratio, self.random_seed)

            self.tree.split_validation_training(
                tree=self.tree,
                validation_ratio=self.validation_ratio,
                random_seed=self.random_seed
            )
            self.validation_split_done = True
            logger.info("DATA ISOLATION: Train/validation split completed successfully")

        # 步骤2: 获取要训练的节点列表
        nodes = self.tree.get_child_names()
        if self.only_node:
            nodes = [n for n in nodes if n == self.only_node]
            logger.info("Only training specified node: %s", self.only_node)

        num_nodes = len(nodes)
        if num_nodes == 0:
            logger.warning("No nodes to train!")
            return {}

        # 步骤3: 确定并行度
        if max_workers is None:
            # 默认：使用 min(节点数, CPU核心数-1)
            max_workers = min(num_nodes, max(1, multiprocessing.cpu_count() - 1))

        logger.info("=" * 80)
        logger.info(f"PARALLELIZATION: Training {num_nodes} nodes using {max_workers} parallel workers")
        logger.info(f"CPU cores available: {multiprocessing.cpu_count()}")
        logger.info(f"Nodes to train: {', '.join(nodes)}")
        logger.info("=" * 80)

        # 步骤4: 并行训练
        training_stats = {}
        failed_nodes = []
        start_time = time.time()

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有训练任务
            future_to_node = {
                executor.submit(self._train_single_node, node, save_dir): node
                for node in nodes
            }

            logger.info(f"Submitted {len(future_to_node)} training tasks to executor")

            # 收集结果（按完成顺序）
            completed = 0
            for future in as_completed(future_to_node):
                node = future_to_node[future]
                completed += 1

                try:
                    stats = future.result()

                    if "error" in stats:
                        # 训练过程中发生错误
                        failed_nodes.append(node)
                        logger.error(f"[{completed}/{num_nodes}] {node}: FAILED - {stats['error']}")

                        if raise_on_error:
                            raise RuntimeError(f"Training failed for node {node}: {stats['error']}")
                    elif stats:
                        # 训练成功
                        training_stats[node] = stats

                        # 保存模型到实例变量
                        if "model" in stats:
                            self.models[node] = stats["model"]
                            # 从stats中移除model对象（避免序列化问题）
                            stats_copy = {k: v for k, v in stats.items() if k != "model"}
                            training_stats[node] = stats_copy

                        logger.info(f"[{completed}/{num_nodes}] {node}: COMPLETED " +
                                  f"(acc={stats.get('metrics', {}).get('accuracy', 0):.3f})")
                    else:
                        # 空结果（节点被跳过）
                        logger.warning(f"[{completed}/{num_nodes}] {node}: SKIPPED (no data or insufficient samples)")

                except Exception as e:
                    failed_nodes.append(node)
                    logger.exception(f"[{completed}/{num_nodes}] {node}: EXCEPTION - {e}")

                    if raise_on_error:
                        raise

        # 步骤5: 汇总结果
        elapsed_time = time.time() - start_time
        success_count = len(training_stats)
        fail_count = len(failed_nodes)

        logger.info("=" * 80)
        logger.info("PARALLELIZATION: Training completed")
        logger.info(f"Total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        logger.info(f"Success: {success_count}/{num_nodes} nodes")
        if failed_nodes:
            logger.warning(f"Failed: {fail_count} nodes - {', '.join(failed_nodes)}")
        logger.info("=" * 80)

        # 更新实例的 training_stats
        self.training_stats = training_stats

        return training_stats

    def _prepare_node_data(self, node: str):
        """Prepare training data for a specific node."""
        #print(f"Constructing dataset for {node}")
        # truthValues = pd.Series(["otherCancerType"] * len(mvalue_df["biosample_id"]))
        # design = pd.DataFrame({"biosample_id": mvalue_df["biosample_id"], "cancerType": truthValues.values})

        print(f"{node} origin data count:", mvalue_df.height)
        print(f"{node} mvalue_df columns:", mvalue_df.columns[:5])

        truthValues = ["otherCancerType"] * mvalue_df.height
        design = pl.DataFrame({
            "biosample_id": mvalue_df["biosample_id"],
            "cancerType": truthValues
        })


        # find the node in the main tree corresponding to this particular cancer type.
        diseaseTree = main_tree.find_node_by_name(node)
        if diseaseTree is None:
            logger.warning("%s: node not found in disease tree, skip", node)
            return None

        diseaseSamples = diseaseTree.get_samples_recursive()
        print(f"{node} diseaseTree count:", len(diseaseSamples))

        # get the names of the children of that cancer type and the samples associated with each of them
        for cancer in diseaseTree.get_child_names():
            cancerTree = diseaseTree.find_node_by_name(cancer)
            if cancerTree is None:
                logger.warning("%s: child not found: %s, skip", node, cancer)
                continue
            try:
                samples = cancerTree.get_samples_recursive()
            except Exception as ce:
                logger.warning("%s: get_samples_recursive failed for child %s: %s", node, cancer, ce)
                continue
            #print(len(samples), cancer)
            # if the child node has at least 3 samples (this should probaby be 4?), then change the cancertype in the 
            # design dataframe to be the child node name. Otherwise it get's left as "otherCancerType"
            # this means that the samples of the child node remain in the training data, but it will never be used 
            # as a comparator in the differential methylation step. 
            if len(samples) >= 3:
                # design.loc[design['biosample_id'].isin(samples), 'cancerType'] = cancer
                mask = design["biosample_id"].is_in(samples)
                design = design.with_columns(
                    pl.when(mask)
                      .then(pl.lit(cancer))
                      .otherwise(pl.col("cancerType"))
                      .alias("cancerType")
                )

        # this records the samples that we have data for, but are missing from the oncotree. I don't think we need this. 
        # it will only record those few samples that have been missed on the latest update of the oncotree
        # with open("/media/storage/bcurran/classifiers/methylation/data/samplesMissingFromOncotree.csv", "wt") as file:
        #    filteredData[design.cancerType == "otherCancerType"].to_csv(file)

        # remove samples that don't have a cancer type - this prepares the dataset for differential methylation. 
        # actually. Hold on. I want the ones with "otherCancerType", but not the ones that are not in the sample list. 
        # this should be filtering on the sample_id. 
        # filteredData = filteredData[design.cancerType != "otherCancerType"]
        # design = design[design.cancerType != "otherCancerType"]

        biosample_ids = set(mvalue_df["biosample_id"].to_list())
        diseaseSamples_set = set(diseaseSamples)
        intersection = biosample_ids & diseaseSamples_set
        print(f"{node} joint count: {len(intersection)}")
        print(f"{node} joint samples: {list(intersection)[:5]}")

        # filteredData = mvalue_df[mvalue_df["biosample_id"].isin(diseaseSamples)]
        filteredData = mvalue_df.filter(pl.col("biosample_id").is_in(diseaseSamples))
        # design = design[design["biosample_id"].isin(filteredData["biosample_id"])]
        design = design.filter(pl.col("biosample_id").is_in(filteredData["biosample_id"].to_list()))

        print(f"{node} Data after filter:", filteredData.height)
        print(f"{node} Data after design filter:", design.height)

        print(node, filteredData.height, design.height)

        # an entire category with only ten samples isn't sufficiently informative.
        # this should filter any small cancer types and cancers/oncotree nodes with no children types.
        if filteredData["biosample_id"].len() < 10:
            print(f"Skipping, {node} has fewer than 10 samples")
            return None

        
        # filteredDataset = filteredData.dropna(axis="columns")
        filteredDataset = filteredData.drop_nulls()

        # there was another filter here ...
        # making sure there were at least nfolds number of samples for each child category?
        # valueCounts = design.cancerType.value_counts()
        valueCounts = design["cancerType"].value_counts()

        # make sure there are at least two groups being passed back
        if len(design["cancerType"].unique()) <2:
            print(f"Skipping, there is only one subgroup of {diseaseTree.name}")
            return None

        print(f"design type：", type(design))
        return filteredData, design
            # Implementation from your existing code
    
    def _save_model(self, node: str, model: RandomForestClassifier, save_dir: Path):
        """Save a single model to disk."""
        model_path = save_dir / f"{node}_model.joblib"
        joblib.dump(model, model_path)
        
    def get_training_summary(self) -> pd.DataFrame:
        """Returns a DataFrame summarizing all model training results."""
        return pd.DataFrame.from_dict(self.training_stats, orient='index')