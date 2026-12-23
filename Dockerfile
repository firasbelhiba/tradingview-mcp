# ---- Stage 1: Build ----
FROM python:3.11-slim AS builder

# eMudhra/emSign CA incident (Oct 2026): python base images built before the fix ship a pip and
# certifi that still trust the compromised chain. Upgrade both before anything else touches PyPI.
RUN python -m pip install --no-cache-dir --upgrade "pip>=26.2.2" "certifi>=2026.10.19"

# Install system deps and uv
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/usr/local/bin" sh

WORKDIR /app

# Dependencies first, in a layer of their own: it is rebuilt only when
# pyproject.toml changes, so a code change does not reinstall every package
# and leave another few hundred MB of image layers on the server.
COPY pyproject.toml ./
RUN uv pip install --system -r pyproject.toml

# Then the code (needed for coinlist data files etc.), and the package itself
# without touching the dependencies installed above.
COPY . .
RUN uv pip install --system --no-deps .

# ---- Stage 2: Runtime ----
FROM python:3.11-slim

# deploy.sh finds this project's old images by this label when it cleans up,
# and never touches an image without it.
LABEL app=tradingview-mcp

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin/tradingview-mcp /usr/local/bin/tradingview-mcp

# Copy app source (needed for coinlist data files etc.)
COPY --from=builder /app /app

# eMudhra/emSign CA incident (Oct 2026): python base images built before the fix ship a pip and
# certifi that still trust the compromised chain. Upgrade both before anything else touches PyPI.
RUN python -m pip install --no-cache-dir --upgrade "pip>=26.2.2" "certifi>=2026.10.19"

# Create non-root user for security
RUN useradd -m mcpuser && chown -R mcpuser:mcpuser /app
USER mcpuser

# Expose the HTTP port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# The commit this image was built from, so the server can say which code is
# live. deploy.sh passes it; a plain "docker build" says "unknown". Last, so
# a new commit changes no layer above.
ARG GIT_SHA=unknown
ENV TRADINGVIEW_MCP_BUILD_SHA=$GIT_SHA
LABEL org.opencontainers.image.revision=$GIT_SHA

# Run the MCP server over streamable-http (ideal for Docker/remote deployments)
ENTRYPOINT ["tradingview-mcp"]
CMD ["streamable-http", "--host", "0.0.0.0", "--port", "8000"]
