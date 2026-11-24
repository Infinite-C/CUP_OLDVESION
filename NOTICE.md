# Sources and attribution

The competition interfaces, environment adapters, baselines, config template and official Docker launcher come from the [WSDM Cup starter kit, revision d3593f0](https://github.com/wsdm2027-cup/wsdm2027-cup.github.io/tree/d3593f0d9082cc48148a99259b73a8f8f4fc0ae6/starter-kit). The algorithm Docker requirements add CPU PyTorch. The standalone demo adds the SkillBank method, training scripts, checkpoints and cloud build files. Upstream data and project notices are in [licenses/README.md](licenses/README.md).

The included planner checkpoints and skill statistics were produced from the public [Agentic Search trajectory corpus](https://huggingface.co/datasets/agentic-search-review-team/agentic-search). Model provenance is recorded on the skill cards. Obtain the original benchmark archive from the organizers.

The encoder downloader retrieves [Qwen3-Embedding-0.6B ONNX](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/tree/c25a394dd583836952667c12f008335071b3f43d), an ONNX conversion of [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). See the linked repositories for model and conversion terms. The offline skill governance design draws on [EvoSkillBank](https://proceedings.colm.cc/paper_files/paper/2026/file/96ea61ab9092264dd2d12a41685eb051-Paper-Conference.pdf).

