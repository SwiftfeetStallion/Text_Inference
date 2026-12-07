FROM rayproject/ray:2.61.0-py311

USER root
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY data/ ./data/

RUN pip install -e .