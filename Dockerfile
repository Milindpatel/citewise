# syntax=docker/dockerfile:1.7
# Multi-stage build. The builder uses the full Python image (it has a compiler toolchain and
# binutils); the runtime stage starts from the slim image of the same Python and Debian release
# and receives only the finished virtualenv and the sample data. No pip, build backend, build
# cache or debug symbols end up in the final image.
ARG BUILDER_IMAGE=python:3.13-trixie
ARG RUNTIME_IMAGE=python:3.13-slim-trixie

# ---- builder -----------------------------------------------------------------------------
FROM ${BUILDER_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv --without-pip /opt/venv

# 1) Dependencies only. A stub package lets pip resolve pyproject.toml without the real source,
#    so this layer stays cached until the dependency list changes.
COPY pyproject.toml README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir -p src/citewise && touch src/citewise/__init__.py \
    && pip --python /opt/venv/bin/python install . \
    && pip --python /opt/venv/bin/python uninstall -y citewise

# 2) The application itself, without touching the dependency layer.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip --python /opt/venv/bin/python install --no-deps .

# 3) Slim the virtualenv: strip debug symbols from native extensions (about 25 MB, mostly
#    uvloop and SQLAlchemy), drop test suites, then precompile bytecode so the read-only
#    runtime never compiles at startup.
RUN find /opt/venv -name '*.so*' -type f -exec strip --strip-unneeded {} + \
    && find /opt/venv -depth -type d -name tests -path '*/site-packages/*' -exec rm -rf {} + \
    && /opt/venv/bin/python -m compileall -q -j 0 /opt/venv/lib

# ---- runtime -----------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:${PATH}"
RUN useradd --create-home --uid 10001 citewise
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY examples ./examples
USER citewise

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["citewise", "serve", "--host", "0.0.0.0", "--port", "8000"]
