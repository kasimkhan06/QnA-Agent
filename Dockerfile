# 1. Start from Ubuntu 24.04 LTS
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# 2. Install curl & certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 3. Copy the official uv binary
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# 4. Copy dependency files
COPY pyproject.toml uv.lock ./

# Pin Python 3.12 so prebuilt wheels (e.g., zstandard) are used instead of compiling from source
RUN uv sync --frozen --no-dev --python 3.12

# 5. Copy application code
COPY app.py ./
COPY src/ ./src/

EXPOSE 8501

CMD ["uv", "run", "--no-sync", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.fileWatcherType=none"]