# SkillBank Agentic Search

用离线轨迹建立技能向量库，再用小型 Transformer 为比赛 Agent 提供逐步指导。支持 ALFWorld、WebShop 和 HotpotQA。仓库附三个领域的规划器、技能卡和向量。Qwen3-Embedding-0.6B INT8 首次使用时从固定版本下载并验证 SHA-256。

## 同机部署 Qwen3.5 9B

如果在同一台云实例上用 Ollama 运行量化版 qwen3.5:9b，建议单张 RTX 4090D 24 GB，单任务从 8K 上下文开始。普通 AutoDL 容器可以使用下文的原生 Python 方式。官方双容器评测需要支持 Docker Engine 和 Compose 的主机。同一实例内直接运行的客户端可使用 http://127.0.0.1:11434/v1；在 Docker 内调用时，需填写执行容器可访问的 Ollama 地址。

## 云实例怎么选

| 用途 | CPU / 内存建议 | 建议可用磁盘 | GPU |
|---|---|---|---|
| 预训练示例，两条合成输入 | 4 vCPU / 8 GB | 10 GB | 无需 |
| 完整三域 demo、重建技能库、训练和三折验证 | 8 vCPU / 16 GB | 40 GB 持久盘 | 无需 |
| 同机构建官方双容器并调用远程执行模型 | 8 vCPU / 16 GB 起 | 60 GB 起 | 无需 |

以上为容量建议。目标平台为 Linux x86_64、Python 3.11、glibc 2.28+，建议使用 Ubuntu 22.04/24.04。依赖文件直接指定 CPU 版 PyTorch。公开压缩包约 5.58 GB，解压 18.10 GB，编码器加 tokenizer 约 625 MB。Docker 缓存、系统环境和实验输出另占空间。官方本地评测默认限制为 4 CPU、8 GB；自托管执行模型需单独核算其资源。[官方说明](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/tree/main/starter-kit)

## 最快跑通（云平台终端，无需 Docker）

上传并解压仓库 ZIP 或克隆仓库，进入包含本 README 的目录。确保 `python3.11` 可用。以下命令只在首次安装依赖和下载编码器时联网。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m algorithms.skillbank.fetch_encoder
python cloud_example.py
```

预期输出两行 JSON，分别含 `"route": "composition"` 和 `"route": "fallback"`。输入来自 `examples/states.json`，来源 ID 取自已训练技能卡。这个例子无需数据集或 LLM 密钥。

## 挂载数据与运行完整实验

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

## Docker 部署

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

## 在哪里配置执行 LLM

SkillBank 本身使用本地 0.6B 编码器。运行官方 Agent 闭环评测时，在仓库根目录的 `config.yaml` 配置远端执行模型。建议复制为 `config.local.yaml`，保留其他字段。修改 `model.base_url` 和 `model.name`，保留 `provider: OpenAI`。端点须支持 Chat Completions、工具调用及非流式响应。模型 ID 以服务商实际部署为准，按服务商设置关闭 thinking 以对齐官方评测。

```yaml
model:
  provider: OpenAI
  base_url: "https://your-provider.example/v1"
  name: "your-deployed-Qwen3.5-9B-model-id"
  api_key_env: MODEL_API_KEY
```

上面是相关字段示例。先复制配置、编辑，再在同一终端输入密钥并运行官方双容器。密钥由启动器传给官方执行容器。示例域可改为 `all`。从干净克隆构建官方算法镜像前，先将编码器下载到默认的 `algorithms/skillbank/assets/encoder/`，因为官方算法镜像在构建时从该路径复制资产。

```bash
export DATASET_DIR=/mnt/persist/agentic-search
cp config.yaml config.local.yaml
# 编辑 config.local.yaml 中 model.base_url 和 model.name
read -rsp 'Model API key: ' MODEL_API_KEY; echo
export MODEL_API_KEY
python -m algorithms.skillbank.fetch_encoder  # 在已装 demo 依赖且使用默认编码器路径的环境中运行
python docker/launch.py build
python docker/launch.py check --data "$DATASET_DIR/data" --resources "$DATASET_DIR/resources"
python docker/launch.py run --dataset hotpotqa --method algorithms/methods/skillbank.py --config config.local.yaml --data "$DATASET_DIR/data" --resources "$DATASET_DIR/resources"
```

以上官方流程使用 `DATASET_DIR=/mnt/persist/agentic-search`。官方镜像默认包含仓库自带规划器。若提交自行训练的版本，请先将选定的三个领域资产放入 `algorithms/skillbank/assets/` 的对应子目录，再构建算法镜像。

## 项目入口

| 路径 | 用途 |
|---|---|
| [架构与指标解读](docs/architecture.md) | 技能粒度、多字段表示、训练、开放集推理 |
| [比赛接口](algorithms/methods/skillbank.py) | prepare、reset、get_guidance |
| [三折结果](reports/cross_validation.json) | 预测历史轨迹中下一技能和技能序列的指标 |
| [未见组合实验](reports/composition_holdout.json) | 三个领域严格留出有序技能对后的预测结果 |
| [上游运行指南](README.official.md) | 官方评测、执行限制和提交物 |
| [来源](NOTICE.md) | 引用、上游版本与第三方许可 |

已有实验中，严格留出的三个技能对两步预测命中数均为 0。普通三折数据衡量轨迹预测，官方闭环分数要用执行 LLM 另行评测。仓库内的 GitHub Actions 工作流会在推送后构建 CPU 镜像并离线运行预训练示例。


