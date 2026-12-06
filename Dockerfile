FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Dependencies are pinned to the tested versions (requirements.lock) for reproducible builds.
COPY pyproject.toml README.md LICENSE.md requirements.lock ./
COPY src ./src
RUN pip install -c requirements.lock .

# output/ (CSVs, Excel) and data/ (LLM cache) are bind-mounted by docker-compose.yml.
# The container runs as root so those host folders are writable on every OS; use a dedicated
# user for a production deployment.
EXPOSE 8000
CMD ["pubmed-llm-extraction", "serve", "--host", "0.0.0.0", "--port", "8000"]
