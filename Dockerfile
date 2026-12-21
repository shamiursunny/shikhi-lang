# Core Shikhi interpreter only (standard library). Training needs a GPU image you build yourself.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /opt/shikhi
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --create-home --uid 10001 shikhi
USER shikhi
WORKDIR /work
ENTRYPOINT ["shikhi"]
CMD ["--help"]
