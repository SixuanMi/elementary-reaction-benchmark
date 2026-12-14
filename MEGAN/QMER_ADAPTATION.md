# QMER-7 最小适配实现

该目录是固定官方版本 `bd6179e42052521e46728adb2bb80dea6905bf40` 的独立适配副本（依赖版本见 `requirements.txt`）。

## 修改边界

网络模块、输入字段列表、动作类型、forward DFS、原生损失（包括原固定归一化）、Adam、按行抽样和 beam 路径概率排序保持原定义。新代码集中在任务数据接入、表示、严格监督验收、缓存和评测。

两种模式：

- `implicit`：折叠普通附着 H，保留独立 H₂ 的原生处理；完整产物判定仍保留总 H 和片段重数。
- `explicit`：保留输入已有完整映射 H，所有入口及解码器采用一致的 NoImplicit 约定。模型字段和动作类型不增加，但输入图与监督序列改变，属于需披露的表示适配。

不添加推断出的 H₂、不删除标签中的 H₂、不合并两种模式的词表或缓存。只在离线评分阶段读取目标。

## 代码位置

| 文件 | 职责 |
|---|---|
| `src/qmer/public_adapter.py` | 发布版 R-only 适配器副本；RDKit atom order 安全解析及排列校验 |
| `src/qmer/core.py` | 两种 H 模式、完整端点身份、原生动作重放、无静默 fallback 的解码 |
| `src/datasets/qmer7.py` | 固定 train/val/test 数据读取；不重划分或改原文件 |
| `qmer_prepare.py` | train 端点拟合词表；全 train 动作审计及冻结动作词表/L/M；验证测试只转换 |
| `qmer_endpoints.py` | 全量端点、实际生产解码及 ravel/unravel 回环 |
| `src/qmer/cache.py` / `qmer_build_cache.py` | 原生稀疏格式、实际 train/inference mask 验收、缓存放行门槛 |
| `configs/qmer7_forward.gin` | 原 USPTO-MIT mixed 模型/优化默认配置，替换 dataset/featurizer |
| `bin/train.py` | 继承环境兼容；torch seed、禁止意外续训、缓存门槛、首次零准确率 checkpoint 保存 |
| `qmer_predict.py` | 只接收 query_id/R_smiles，每个唯一 R 一次原生 beam 推理 |
| `src/qmer/scoring.py` / `qmer_evaluate.py` | 完整系统唯一候选、宏/微/行指标、缺预测保留在分母 |
| `qmer_regression.py` | H₂ 双向、评分、词表/长度、实际 mask、R-only、芳香标记回归 |

`src/feat/reaction_actions.py` 的两个局部修复：非芳香动作不提前读取芳香类别；修改键型时同步 RDKit 键的芳香标记。原子芳香字段仍由原有规则处理，不增加逐步 sanitize 或价态 mask。

## 数据和独立输出

默认且本轮唯一数据源：

`<DATA_ROOT>/QMER-7/splits/QMER-7-2.3M_query_cold_no_strict_spectators_20261104/`

原始行数：train 2,808,778；val 351,080；test 351,114。fit 端点 661,386；全端点 861,888。完整训练缓存必须对账，不允许静默过滤 train 失败行。val 的不可编码监督单独导出，只影响辅助 teacher-forced 覆盖；完整预测评测仍包括所有原始查询和目标。

正式基准与 CPU pilot 目录隔离，pilot 缓存只能在显式设置 `QMER_PILOT=1` 时加载。`QMER_RESUME=1` 只用于明确的续训；从头训练必须用新模型目录。

## 执行顺序

以下命令需在已调度的相应 CPU/GPU 任务中执行，不要把全量处理放到主节点。变量指向新版本目录；示例不意味着已通过全量验收。

```bash
export PROJECT_ROOT=<DATA_ROOT>/2dto2d/benchmark/MEGAN/adaptations/qmer7_minimal_v1/code
export PYTHONPATH="$PROJECT_ROOT"
export QMER_SOURCE=<DATA_ROOT>/QMER-7/splits/QMER-7-2.3M_query_cold_no_strict_spectators_20261104
export DATA_DIR=/path/to/new/version/data
export LOGS_DIR=/path/to/new/version/logs
export RANDOM_SEED=20261106
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 N_JOBS=1
```

先建立 train-only 属性词表并验证源文件发布 hash：

```bash
python "$PROJECT_ROOT/qmer_prepare.py" fit --source "$QMER_SOURCE" --out /path/to/audit --mode explicit --workers 4
python "$PROJECT_ROOT/qmer_endpoints.py" --source "$QMER_SOURCE" --properties /path/to/audit/properties.json --mode explicit --out /path/to/endpoint_audit --workers 4
python "$PROJECT_ROOT/qmer_prepare.py" audit --source "$QMER_SOURCE" --out /path/to/audit --mode explicit --split train --workers 4
```

train 全部通过后才生成 `actions.json` 和 `cache_config.json`；L/M 按 train 正确轨迹最大值向上取 8 的倍数。128 是诊断上限，若有截断，不能把它当作已确定的最大正确长度。

```bash
python "$PROJECT_ROOT/qmer_prepare.py" audit --source "$QMER_SOURCE" --out /path/to/audit --mode explicit --split val --workers 4
python "$PROJECT_ROOT/qmer_prepare.py" audit --source "$QMER_SOURCE" --out /path/to/audit --mode explicit --split test --workers 4
export QMER_CACHE_CONFIG=/path/to/audit/cache_config.json
```

缓存目录名由原 featurizer 规则决定，例如 L=24 的 explicit 模式为 `$DATA_DIR/qmer7/feat/qmer7_explicit_for_default_24_dfs`；应按实际冻结 L 使用对应目录，不预设 24 已通过全量统计。

```bash
python "$PROJECT_ROOT/qmer_build_cache.py" --audit /path/to/audit --endpoint-audit /path/to/endpoint_audit/summary.json --source "$QMER_SOURCE" --out /path/to/correct/cache/directory --workers 4
python "$PROJECT_ROOT/bin/train.py" "$PROJECT_ROOT/configs/qmer7_forward.gin" /path/to/new/model
```

缓存 release 文件只有在写入完成、全部 train 重放及实际训练/推理 mask 通过后生成。全量缓存合并会加载稀疏矩阵，需根据 pilot 实测规划 RAM；没有未经验证地替换原 loader。GPU 正式训练前另做原尺寸模型的显存/吞吐验收。

R-only 预测与完整离线评分：

```bash
python "$PROJECT_ROOT/qmer_evaluate.py" export --source "$QMER_SOURCE" --split test --out /path/to/queries.jsonl
python "$PROJECT_ROOT/qmer_predict.py" --model /path/to/model --queries /path/to/queries.jsonl --out /path/to/predictions.jsonl --beam 10
python "$PROJECT_ROOT/qmer_evaluate.py" score --source "$QMER_SOURCE" --split test --predictions /path/to/predictions.jsonl --out /path/to/metrics.json --k 10
```

K/B=10 在这里仅示范入口语法；正式 benchmark 应冻结与其他模型一致的共同协议。当前 scorer 按原 beam 顺序保留可解析、完整端点唯一候选，重复不累加概率、不补 beam；守恒性作为指标而非过滤器。正式主榜前需与项目共同 scorer 对同一预测文件交叉核对。

## 已验证与尚待验收

真实 train reservoir 4,096 条，在修复芳香标记后：implicit 3,421 条严格通过，explicit 4,096 条严格通过。675 条 implicit 失败均仅差纯氢组分；含重原子的组分全部匹配。该结果是监督构造诊断，不是学习后准确率或全库精确覆盖率。

定向回归已覆盖完整产物匹配、显式/隐式水身份一致、H₂ 不可省略、重复片段、多余片段、同位素差异、R-only map/遍历扰动、芳香词表边界以及实际训练/推理 mask。

全量端点、全 train 监督、正式缓存、原尺寸神经 pilot、共同 scorer 等验收状态以对应运行的报告为准。仅有本文件和代码不代表全量 benchmark 已放行；禁止跳过 release 门槛。
