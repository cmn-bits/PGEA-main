# PGEA · 大语言模型置信度与文本对抗实验

[English README](../README.md) · [论文](https://aclanthology.org/2025.findings-emnlp.692/)

本项目研究模型自报置信度如何影响文本扰动搜索与分类校准。实验覆盖 SST-2 情感分类、AG News 新闻分类和 StrategyQA 是非问答。代码基于 TextAttack、Transformers 和原有的 Confidence Elicitation Attacks 实现整理。

| 目标 | 入口 | 说明 |
| --- | --- | --- |
| 运行PGEA 攻击和干净样本评估 | [bash_scripts/attack_orchestration/run.sh](../bash_scripts/attack_orchestration/run.sh) | 分别调用 `attack_llm.py` 和 `robustness_eval.py` |
| 运行单组攻击，记录模型调用成本 | [supplementary/run_attack.py](run_attack.py) | 支持词替换、词合并及组合变换 |
| 比较前缀和变换策略 | [supplementary/formal_pipeline.py](formal_pipeline.py) | 通用模板，在预测阶段加前缀，验证集选前缀后做四组消融 |
| 比较置信度提示风格 | [supplementary/prefix_style_experiment.py](prefix_style_experiment.py) | 任务专属模板，共享初始预测，仅改变置信度提示 |
| 分析本地生成的PGEA 攻击 CSV | [supplementary/analyze_history.py](analyze_history.py) | 计算 ASR、有效标签比例、Wilson 区间和分层统计 |

仓库仅包含源码、测试与复现说明。模型、数据集、缓存、运行记录和结果表均需在本地准备或生成。下列命令在仓库根目录运行。

## 1. 无 GPU 快速检查

仅检查参数时使用 Python 标准库即可。此命令只打印配置，不加载模型、不创建结果目录。

```bash
python supplementary/run_attack.py --task sst2 --examples 4 --call-budget 10 \
    --smoke --output runs/demo --dry-run
```

单元测试使用合成样本检查成功率分母、调用计数、校准指标、模板一致性及结果汇总。测试不需要下载模型或数据集。

```bash
python -m pip install -r supplementary/requirements-test.txt
python -m unittest discover -s supplementary -p 'test_*.py' -v
```

## 2. 完整环境

参考环境为 Linux、Python 3.8、PyTorch 2.2.2 + CUDA 12.1、Transformers 4.45.2 和 TextAttack 0.3.10。依赖按实验环境的主要包整理，未锁定全部传递依赖。完整实验需要 CUDA GPU，显存需求取决于目标模型、精度和辅助模型。

```bash
conda env create -f pgea.yml
conda activate pgea
python -m nltk.downloader averaged_perceptron_tagger universal_tagset punkt stopwords wordnet
```

首次使用 TextAttack 时可能下载额外的词向量、词性标注和分词资源。离线节点应提前准备对应缓存。补充实验从本地读取目标模型。

## 3. 数据与模型

运行以下命令从 Hugging Face 下载评估切片并核对 SHA-256。已有文件会先校验，脚本不会覆盖它们。使用 `--task sst2` 可只处理一个任务。若上游文件已变化，请使用与脚本中校验值匹配的版本。

```bash
python supplementary/prepare_data.py
python supplementary/prepare_data.py --check
```

也可以将本地数据目录链接为仓库根目录下的 `datasets/`，再运行第二条命令。

| 任务 | 仓库内相对路径 | 文本列 / 标签列 |
| --- | --- | --- |
| SST-2 | `datasets/stanfordnlp/sst2/data/validation-00000-of-00001.parquet` | sentence / label |
| AG News | `datasets/fancyzhx/ag_news/data/test-00000-of-00001.parquet` | text / label |
| StrategyQA | `datasets/ChilleD/StrategyQA/data/test-00000-of-00001-bae602f3ee37f4ca.parquet` | question / answer |

按相应模型的授权条件准备权重和分词器。默认模型根目录是仓库下的 `models/`。已有独立模型目录时，将 `PGEA_MODEL_ROOT` 设为其绝对路径。所有命令应在同一环境中运行。

```text
models/
├── meta-llama/Meta-Llama-3-8B-Instruct/
├── mistralai/Mistral-7B-Instruct-v0.3/
├── google/gemma-2-9b-it/
├── Qwen/Qwen2.5-7B-Instruct/
└── google-bert/bert-base-uncased/
tfhub/
└── universal-sentence-encoder-tensorflow2-universal-sentence-encoder-v1/
    ├── saved_model.pb
    └── variables/
```

- 单组实验只需所选目标模型。正式消融使用 Llama 3，置信度提示风格实验使用 Llama 3 和 Mistral。Gemma 和 Qwen 供主入口选用。映射见 [globals.py](../src/utils/shared/globals.py)。
- 攻击搜索需要 Universal Sentence Encoder 的 TensorFlow SavedModel。也可将 `PGEA_USE_DIR` 设为直接包含 `saved_model.pb` 的目录。词合并需要 BERT。仅做置信度提示风格实验时可跳过这两项。
- 主入口默认还计算 TextAttack 的附加质量指标，使用搜索阶段已配置的 USE 和缓存中或根目录 `gpt2/` 下的 GPT-2。只研究标签翻转时可加 `--skip_quality_metrics`。

## 4. 先运行小规模实验

```bash
python supplementary/run_attack.py --model llama3 --task sst2 \
    --transformation combined --prefix none --examples 4 --call-budget 10 \
    --smoke --output runs/smoke
python supplementary/summarize_runs.py runs/smoke --output runs/smoke-audit
```

成功完成的攻击目录包含 `config.json`、`samples.json`、`results.csv`、`events.jsonl`、`generations.jsonl` 和 `COMPLETE.json`。汇总器核对调用数、token 数和样本身份。小规模运行用于检查流程。重跑请使用新路径，避免覆盖或混合实验。

## 5. 复现实验

### PGEA 攻击与干净样本评估

```bash
bash bash_scripts/attack_orchestration/run.sh attack llama3 sst2 --num_examples 20 --skip_quality_metrics
bash bash_scripts/attack_orchestration/run.sh eval mistralv03 ag_news --num_examples 20
bash bash_scripts/attack_orchestration/run.sh attack Qwen2.5-7B-Instruct strategyQA --num_examples 20
```

使用以下命令预览 Llama 3 和 Mistral 在三个任务上的批量实验。去掉 `--dry-run` 即可按顺序执行。

```bash
bash bash_scripts/attack_orchestration/check_calibration_all_models_tasks.sh --dry-run
bash bash_scripts/attack_orchestration/attack_all_models_tasks.sh --dry-run
```

启动脚本合并了按模型和任务拆分的运行脚本。默认取 500 条输入，SST-2 和 AG News 按类别均分，StrategyQA 取打乱后的前若干条。固定切片请用补充实验的 `--offset` 和 `--examples`。主入口以 42 为默认采样种子，TextAttack 0.3.10 的搜索种子默认为 765。

主实验使用 `--transformation_method pgea`，在同一次搜索中合并词替换与词合并候选。攻击和校准入口均可用 `--prefix none`、`--prefix p1`、`--prefix p2`、`--prefix p3` 分别运行四种论文提示条件。默认在预测和置信度两个阶段加前缀。传入 `--prefix p1 p2 p3` 会对三组提示的类别支持取平均。可以通过 `--prefix-stage` 只修改一个阶段。校准运行保存配置、逐样本概率和指标 CSV。

批量脚本沿用历史设置的随机位置顺序和温度 `0.001`。`--temperature 0` 使用贪心解码，`--index_order_technique delete` 按逐词删除后的类别支持排序。`--query_budget 0` 可关闭候选评估上限。无前缀、单一变换等对照条件用于 PGEA 自身的消融分析。主程序将 `--query_budget` 显式传入 TextAttack，计数包括初始输入。未严格执行预算的历史运行可能与本版不同。

PGEA 攻击 CSV 位于 `runs/attack-*/` 下。将下方的文件路径替换为要分析的 `normal_*.csv`。

```bash
python supplementary/analyze_history.py path/to/normal_run.csv \
    --model llama3 --task sst2 --output runs/legacy-audit
```

### 通用模板下的四组消融

每个任务按种子 20261119 打乱数据，前 100 条用于选择前缀，随后 200 条用于测试。验证集按 10 箱最高预测置信度 ECE 从 p1、p2、p3 选最小者，保留无前缀对照。分别测试有无所选前缀和 swap、combined 两种变换的四种组合。搜索种子为 42，单条输入上限为 100 次目标模型生成。

```bash
set -e
run=runs/ablation
python supplementary/formal_pipeline.py prepare "$run"
for i in {0..2}; do
    python supplementary/formal_pipeline.py validation "$run" --index "$i"
done
python supplementary/formal_pipeline.py select "$run"
for i in {0..11}; do
    python supplementary/formal_pipeline.py attack "$run" --index "$i"
done
python supplementary/formal_pipeline.py collect "$run"
```

以上循环使用 Bash。若使用 Slurm，可在 `prepare` 后执行 `python supplementary/formal_pipeline.py submit "$run"`，由调度器接管后续阶段。分区沿用集群默认设置，可设置 `SBATCH_PARTITION`。该命令会提交 GPU 作业，请勿与手动循环重复运行。准备阶段会冻结脚本并记录校验值，每次运行使用不同的目录末级名称。检查 `STATUS.md`，全部核验通过后查看 `formal_summary.csv` 和 `paired_contrasts.csv`。

### 任务专属模板下的置信度提示风格

每个模型与任务组合取 100 条输入，每条只生成一次初始猜测。第二阶段分别使用无前缀、谨慎型、直接型和自信型提示。主指标为真实类别逐类计算后取宏平均的 ECE。该实验评估校准和分类表现，不执行对抗搜索。

```bash
set -e
run=runs/styles
python supplementary/prefix_style_experiment.py prepare "$run"
for i in {0..5}; do
    python "$run/runner.py" run "$run" --index "$i"
done
python "$run/runner.py" collect "$run"
```

`prepare` 会进行 36 次提示模板比对并冻结代码。汇总完成后查看 `TABLE_COMPLETE.json`、`metrics_long.csv` 和 `table.csv`。两种补充实验的提示阶段、模板和 ECE 定义不同，请分别报告。

## 6. 指标与复现边界

- 攻击成功率 ASR 的分母是成功和失败的攻击总数，跳过样本单独统计。四组消融另报告各组原始预测均正确的共同样本，以便配对比较。
- 旧版 `num_queries` 记录候选评估数。补充实验的 `actual_model_calls` 计入原始输入与候选的两阶段目标模型生成，缓存命中、BERT 和 USE 前向计算不计入。预算检查点来自已有轨迹，独立预算实验应分别运行。
- 原始脚本的 `--similarity_threshold 0.5` 对应实际角度相似度阈值 `1 - 0.5 / π`。新入口用 `--angular-threshold` 直接传入该值。自动相似度过滤无法代替人工语义核验。
- 固定随机种子有助于复现实验。GPU、驱动、模型版本和采样差异仍可能影响输出。单搜索种子无法估计跨种子波动。
- 生成记录可能含原始样本、提示文本和本机路径。请将输出留在已忽略的 `runs/` 下。
