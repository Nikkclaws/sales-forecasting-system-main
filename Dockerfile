FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces require running as a non-root user (UID 1000)
RUN useradd -m -u 1000 user
WORKDIR /app

# System deps for prophet, statsmodels, lightgbm-style builds, matplotlib.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gfortran \
        libgomp1 \
        libopenblas-dev \
        liblapack-dev \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Set up permissions for the user
RUN chown -R user:user /app

# Switch to the user
USER user
ENV PATH="/home/user/.local/bin:${PATH}"

# Copy codebase with correct ownership
COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user src ./src
COPY --chown=user:user config.yaml ./
COPY --chown=user:user dashboard ./dashboard
COPY --chown=user:user tests ./tests
COPY --chown=user:user data ./data
RUN mkdir -p artifacts && chown user:user artifacts
COPY --chown=user:user run_hf.sh ./run_hf.sh

# Make start script executable
RUN chmod +x run_hf.sh

# Install python dependencies
RUN pip install --upgrade pip && pip install -e .

# Expose Hugging Face default port
EXPOSE 7860

CMD ["./run_hf.sh"]
