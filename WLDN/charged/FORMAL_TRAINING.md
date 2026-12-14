# QMER-7 WLDN-Coley 正式选模与 Ranker 训练

2026-12-05 修订。历史 seed 42 的 Core 第 15 轮由正式 ID 测试子集参与选出；其候选库、Ranker 和三拆分指标归为探索性结果。新的 seed 42 已按完整验证集冻结 Core 第 23 轮。新协议的端到端性能须由重新生成候选并从头训练的 Ranker 给出。[历史结果](../FULL_TRAINING_REVIEW_20261204.md) · [Core 冻结证据](formal_core_seed42_validation.json)

## 选模和数据

训练和验证沿用 `../WLDN/runs/fulltrain_20261106/{train,val}.proc`。Core 每个 seed 固定比较 50 个完整轮次，每轮以全部 351,080 条验证记录的键、形式电荷 BCE 之和计分，取损失最低轮，同分取早。模型 300 维、3 层，batch 128，整轮 21,944 步，初始学习率 0.001，每整轮乘 0.9。实现核验训练、验证拆分的内容哈希和记录数、逐轮完整性以及所选权重的哈希。选模只读训练报告与训练/验证清单。[Core 入口](formal_core.py)

seed 42 第 23 轮的验证 BCE 为 **29.176462**，累计 **504,712** 步。远端前缀为 `runs/formal-validation-bce-seed42-20261205/core/model-504712`。22 个推理张量与同轮归档完全相同。在生产打分与搜索入口，两个验证反应各生成 1,500 个自然候选；尝试配入旧第 15 轮权重时入口报错。[验收记录](formal_core_seed42_validation.json)

正式 Ranker 全程使用本 seed 所选 Core 的候选。Ranker 500 维、3 层，3 轮（共 2,106,585 次更新），将每条反应完整候选池上的 CE 等权平均。每 4 条反应执行一次全局范数裁剪（50）与 Adam 更新；跨缓存分片继续累积，每轮最后的 2 条按实际条数平均。学习率初始为 0.001，每 35,000 次更新乘 0.9（3 轮共衰减 60 次，轮末为 1.80×10⁻⁶，与原版 Coley 的 60 次衰减和终值一致），每轮共 702,195 次更新。CPU 以 4 个线程预取 6 组，GPU 可用 1 张或 4 张。候选分块共享同一条反应的 softmax 分母。恢复时从同一组权重、Adam 槽和已提交行游标继续。[Ranker 入口](formal_rank_train.py) · [回归测试](test_formal_rank_train.py)

每轮在完整验证集的 74,041 个独立反应物上计算多参考 Hit@1。先取命中最多轮，同分取覆盖记录条件 CE 最低轮，再同分取早。正式测试入口核对两级选模、训练/测试候选生成配置、缓存来源及检查点后才允许读取测试数据。已经公开、诊断过的基准仍须标注使用历史。如需独立的盲测结论，应在锁定方案后使用此前未参与决策的样本。[评测入口](formal_infer.sh) · [验证规则](final_infer/gate.py)

每轮验证还记录覆盖行的最大 CE 和反应物候选的最大分数跨度，便于在训练过程中发现异常。四条真实反应的整批与累积计算之间，26 个 Adam 槽最大绝对差为 1.49×10⁻⁷；CPU 模拟一塔和四塔，断点与连续运行的 41 个数组逐位一致。实际四卡吞吐与 GPU 利用率需在新配置的 GPU 作业中测量。[优化器验收](formal_rank_verification.json)

## 远端运行入口

以下路径相对远端 `<DATA_ROOT>/2dto2d/benchmark/WLDN_coley`。seed 42 可直接使用已冻结的运行目录。其他 seed 使用各自的新目录，在 GPU 训练作业中先执行 `CORE_SEED=<seed> bash charged/run_full_rank.sh "$PWD" "$run" core`。各阶段按顺序完成；重成本阶段由平台计算任务运行。

```bash
run="$PWD/runs/formal-validation-bce-seed42-20261205"
bash charged/run_full_rank.sh "$PWD" "$run" index
bash charged/run_full_rank.sh "$PWD" "$run" prepare
bash charged/run_full_rank.sh "$PWD" "$run" train
bash charged/formal_infer.sh "$run" select
bash charged/formal_infer.sh "$run" index
bash charged/formal_infer.sh "$run" prepare
bash charged/formal_infer.sh "$run" rank
```

正式 Ranker 的默认训练作业使用 4 卡，最后的 `rank` 推理也使用 4 卡。候选准备支持通过任务序号和总任务数并行。最终评测输出到本次运行的 `test-evaluation/`；原第 15 轮运行的权重、原始预测和指标保留供复核。

## 历史数值异常和训练证据

历史 Ranker 首轮 2,808,778 条记录执行了 2,291,319 次更新，平均每次 1.226 条。4 轮共 9,164,689 次，Adam 学习率始终为 0.001。完整验证集条件 CE 为 5.720、3.998、5.874、4.032；多参考 Hit@1 为 18.75%、21.76%、20.23%、21.66%。中途 523 个反应物的评测使用了更小的样本，轮末选模使用完整验证集。[逐轮权重与原始指标](final_infer/training_audit.json)

旧训练集中 2,380,660 条记录（84.76%）需补入指定产物。抽查第 0 个训练分片的 491 条记录，以“池内最高先验减指定产物先验”衡量分数差距。补入的 414 条中位差为 9.53，自然覆盖的 77 条为 4.04。这是局部分片的观测。现有对照尚不能区分目标补入比例、步数、学习率或有效批大小各自对 OOD 的因果影响。[抽查方法](final_infer/inspect_training.py) · [观测值](final_infer/training_audit.json)

OOD-element 的 2,256 条覆盖记录中，单用图差分的条件 CE 为 132,106.63，单用先验为 5.49。20 个最差反应物的真实、首位候选在原生特征路径上逐项核对后均复现。含训练未见元素的输入经过训练后的差分网络，产生百万级候选分差。此次修订保留模型和原始分数尺度；学习率衰减、批大小修正的实际泛化效果需重训验证。[OOD 逐例诊断和分支对照](final_infer/ood_audit/RESULTS.md)
