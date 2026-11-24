FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-demo.txt .
RUN python -m pip install --no-cache-dir -r requirements-demo.txt
COPY algorithms/ algorithms/
RUN python -m algorithms.skillbank.fetch_encoder
COPY environments/ environments/
COPY examples/ examples/
COPY cloud_example.py skillbank_demo.py skillbank_prepare.py skillbank_train.py skillbank_holdout.py ./
ENV SKILLBANK_DATA=/dataset/data SKILLBANK_RUNS=/work/runs
CMD ["python","cloud_example.py"]

