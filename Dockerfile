FROM python:3.12

# uv installs from PyPI rather than being copied from ghcr.io, so the build
# still works on networks whose proxy only allows the Python package index.
RUN pip install --no-cache-dir uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies come from uv.lock, so the image gets exactly the versions that
# were resolved locally. --locked fails the build outright if uv.lock and
# pyproject.toml disagree — the drift a hand-maintained requirements.txt used
# to hide until an import blew up at runtime.
#
# This layer is cached until either file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# The evaluation corpus is deliberately not baked in — it isn't needed to serve
# the app, and it isn't in the repository. To run evaluate.py in a container,
# mount a document directory at /app/documents instead.

# Source last: it changes on every build, so keep it out of the cached layers.
COPY backend/ backend/
COPY ui/ ui/
COPY app.py evaluate.py ./

EXPOSE 8501

# streamlit resolves from /app/.venv/bin via PATH above — no `uv run` needed.
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
