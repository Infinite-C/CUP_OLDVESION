# Frozen-LLM Agent Harness and Operator Optimization

[简体中文版（含 AutoDL 同机部署 Qwen3.5 9B 说明）](README.zh-CN.md)

项目目标是在冻结 Qwen 等基础模型权重的前提下，构建基础 Harness 与动态重规划，并在推理运行时优化矩阵乘法、注意力、归一化、KV cache 等计算算子。这里的算子优化面向计算性能，不是任务动作优化。新 Harness 不使用向量化 Skill；仓库中的 SkillBank 命令仍是旧向量化原型，推理后端也尚未做 kernel 优化。详见[研究任务定义](docs/research_task.zh-CN.md)和[历史架构](docs/architecture.md)。

## 云实例怎么选

| 用途 | CPU / 内存建议 | 建议可用磁盘 | GPU |
|---|---|---|---|
| 新版符号 Harness 闭环评测 | 4 vCPU / 8 GB | 10 GB 起 | 无需 |
| 旧 SkillBank demo、重建向量库、训练和三折验证 | 8 vCPU / 16 GB | 40 GB 持久盘 | 无需 |
| 同机构建官方双容器并调用远程执行模型 | 8 vCPU / 16 GB 起 | 60 GB 起 | 无需 |

以上为容量建议。目标平台为 Linux x86_64、Python 3.11、glibc 2.28+，建议使用 Ubuntu 22.04/24.04。依赖文件直接指定 CPU 版 PyTorch。公开压缩包约 5.58 GB，解压 18.10 GB，编码器加 tokenizer 约 625 MB。Docker 缓存、系统环境和实验输出另占空间。官方本地评测默认限制为 4 CPU、8 GB；自托管执行模型需单独核算其资源。[官方说明](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/tree/main/starter-kit)

## 新方法入口

官方算法容器默认运行无向量的动态 Harness。也可以显式指定方法：

```bash
python docker/launch.py run --dataset alfworld \
  --method algorithms/methods/harness_dynamic.py \
  --config config.local.yaml
```

该方法读取每轮公开目标、环境观察、可用动作和任务内历史，不加载向量编码器或 SkillBank 资产。

## 冻结模型推理性能基准

在 AutoDL 的 Ollama 服务终端中，每次只启动一个 profile。固定模型检查点和生成设置，分开比较 Flash Attention 与 KV cache 类型。它们是推理运行时设置，不更新模型权重；KV cache 量化可能影响输出，因此要同时比较任务得分与输出差异。具体支持情况见 [Ollama Flash Attention 与 KV cache 说明](https://github.com/ollama/ollama/blob/main/docs/faq.mdx)。

~~~bash
# 基线：标准注意力，FP16 KV cache
OLLAMA_MODELS=/root/autodl-tmp/ollama-models OLLAMA_HOST=127.0.0.1:11434 \
OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=0 OLLAMA_KV_CACHE_TYPE=f16 \
/usr/local/bin/ollama serve

# 候选：Flash Attention，FP16 KV cache
OLLAMA_MODELS=/root/autodl-tmp/ollama-models OLLAMA_HOST=127.0.0.1:11434 \
OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 \
/usr/local/bin/ollama serve

# 另一个候选：Flash Attention，Q8 KV cache
OLLAMA_MODELS=/root/autodl-tmp/ollama-models OLLAMA_HOST=127.0.0.1:11434 \
OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
/usr/local/bin/ollama serve
~~~

每换一个 profile，停止 Ollama 后再启动，并用相同的 prompt、模型与生成上限复测。

`scripts/benchmark_inference.py` 对 Ollama 流式推理进行预热和固定负载测量，记录 TTFT、prefill/decode 吞吐、服务器耗时和可选 GPU 采样。它建立运行时基线，不会修改权重或 CUDA kernel。

```bash
python scripts/benchmark_inference.py \
  --endpoint v100=http://127.0.0.1:11434 \
  --model qwen3.5:9b \
  --profile flash-attention-f16 --context-length 8192 \
  --runtime-setting OLLAMA_FLASH_ATTENTION=1 \
  --runtime-setting OLLAMA_KV_CACHE_TYPE=f16 \
  --runtime-setting OLLAMA_NUM_PARALLEL=1 \
  --prompt-file examples/inference_benchmark_prompt.txt \
  --runs 8 --warmup 2 --num-predict 128 \
  --gpu-sample-interval 1 \
  --output results/inference-flash-attention-f16.json
```

要对比运行时版本，固定同一个模型检查点和请求负载；同一块 GPU 上一次只运行一个后端版本。

## 旧 SkillBank 原型：快速 Demo（不属于新方法）

上传并解压仓库 ZIP 或克隆仓库，进入包含本 README 的目录。确保 `python3.11` 可用。以下命令只在首次安装依赖和下载编码器时联网。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m algorithms.skillbank.fetch_encoder
python cloud_example.py
```

预期输出两行 JSON，分别含 `"route": "composition"` 和 `"route": "fallback"`。输入来自 `examples/states.json`，来源 ID 取自已训练技能卡。这个例子无需数据集或 LLM 密钥。

## 旧 SkillBank 原型：挂载数据与运行实验（不属于新方法）

已有比赛数据时，把整个 `agentic-search` 目录上传到持久盘，保留同级的 `data/` 和 `resources/`。HotpotQA 搜索需要 `resources/hotpotqa/documents.sqlite`。云平台挂载点由使用者选择，以下以 `/mnt/persist` 为例。

只有压缩包时，可以从[官方数据页](https://huggingface.co/datasets/agentic-search-review-team/agentic-search)申请访问并下载 `data-resources.zip`。运行下列可选命令可校验归档并解压到一个新目录。

```bash
python scripts/unpack_data.py /mnt/persist/data-resources.zip /mnt/persist/agentic-search
```

使用随仓库提供的规划器运行三域 demo。结果写入持久盘。

```bash
export SKILLBANK_DATA=/mnt/persist/agentic-search/data
export SKILLBANK_RUNS=/mnt/persist/skillbank/runs
python skillbank_demo.py
```

如需从头建库和训练，设置单独的实验权重目录。保留上面的两个环境变量，在同一终端依次运行。编码器继续使用首次下载的副本。

```bash
export SKILLBANK_ASSETS=/mnt/persist/skillbank/trained-assets
python skillbank_prepare.py
python skillbank_train.py
python skillbank_holdout.py
python skillbank_demo.py
```

`SKILLBANK_ASSETS` 选中的目录须包含完整的领域权重才能推理。运行 `unset SKILLBANK_ASSETS` 可切回随仓库提供的版本。可另设 `SKILLBANK_ENCODER` 将大编码器存放在持久盘；首次设置后运行下载命令。公开数据默认位置为本仓库 `data/`，也可用 `--data` 覆盖环境变量。

## 旧 SkillBank 原型：Docker Demo 与训练（不属于新方法）

在有 Docker Engine 和 Compose v2 的 Linux 平台运行。本镜像用于 demo 和离线训练，构建时安装依赖并下载编码器，运行时关闭外部网络。

```bash
docker compose build
docker compose run --rm demo
export DATASET_DIR=/mnt/persist/agentic-search
export WORK_DIR=/mnt/persist/skillbank
mkdir -p "$WORK_DIR"
docker compose run --rm --user "$(id -u):$(id -g)" demo python skillbank_demo.py
```

容器内数据目录为 `/dataset/data`，运行记录写入 `/work/runs`。在容器中重训并持久化产物：

```bash
docker compose run --rm --user "$(id -u):$(id -g)" -e SKILLBANK_ASSETS=/work/trained-assets demo sh -ec 'python skillbank_prepare.py && python skillbank_train.py && python skillbank_holdout.py && python skillbank_demo.py'
```

## 配置执行 LLM

运行官方 Agent 闭环评测时，在仓库根目录的 `config.yaml` 配置执行模型。建议复制为 `config.local.yaml`，保留其他字段。修改 `model.base_url` 和 `model.name`，保留 `provider: OpenAI`。端点须支持 Chat Completions、工具调用及非流式响应。新 Harness 不需要技能编码器。

```yaml
model:
  provider: OpenAI
  base_url: "https://your-provider.example/v1"
  name: "your-deployed-Qwen3.5-9B-model-id"
  api_key_env: MODEL_API_KEY
```

上面是相关字段示例。先复制配置、编辑，再在同一终端输入密钥并运行官方双容器。密钥由启动器传给官方执行容器。示例域可改为 `all`。新方法不需要下载编码器或技能向量资产。

```bash
export DATASET_DIR=/mnt/persist/agentic-search
cp config.yaml config.local.yaml
# 编辑 config.local.yaml 中 model.base_url 和 model.name
read -rsp 'Model API key: ' MODEL_API_KEY; echo
export MODEL_API_KEY
python docker/launch.py build
python docker/launch.py check --data "$DATASET_DIR/data" --resources "$DATASET_DIR/resources"
python docker/launch.py run --dataset hotpotqa --method algorithms/methods/harness_dynamic.py --config config.local.yaml --data "$DATASET_DIR/data" --resources "$DATASET_DIR/resources"
```

以上官方流程使用 `DATASET_DIR=/mnt/persist/agentic-search`。官方镜像默认包含仓库自带规划器。若提交自行训练的版本，请先将选定的三个领域资产放入 `algorithms/skillbank/assets/` 的对应子目录，再构建算法镜像。

## 项目入口

| 路径 | 用途 |
|---|---|
| [研究任务定义](docs/research_task.zh-CN.md) | 冻结模型、动态 Harness、推理计算算子优化 |
| [动态 Harness](algorithms/methods/harness_dynamic.py) | 无向量、逐轮状态反馈指导 |
| [推理性能基准](scripts/benchmark_inference.py) | Ollama 固定负载性能测量 |
| [历史架构](docs/architecture.md) | 旧 SkillBank 向量化实验记录 |
| [三折结果](reports/cross_validation.json) | 预测历史轨迹中下一技能和技能序列的指标 |
| [未见组合实验](reports/composition_holdout.json) | 三个领域严格留出有序技能对后的预测结果 |
| [上游运行指南](README.official.md) | 官方评测、执行限制和提交物 |
| [来源](NOTICE.md) | 引用、上游版本与第三方许可 |

已有实验中，严格留出的三个技能对两步预测命中数均为 0。普通三折数据衡量轨迹预测，官方闭环分数要用执行 LLM 另行评测。仓库内的 GitHub Actions 工作流会在推送后构建 CPU 镜像并离线运行预训练示例。


