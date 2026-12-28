# The CPU client requires no training environment, private assets or GPU.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

FROM base AS build
WORKDIR /src
COPY requirements-alpha.txt .
RUN python -m pip download --dest /deps --only-binary=:all: --require-hashes -r requirements-alpha.txt \
 && python -m pip install --no-index --find-links=/deps --require-hashes -r requirements-alpha.txt
COPY pyproject.toml MANIFEST.in README.md CHANGELOG.md LICENSE NOTICE ./
COPY roboareal/ roboareal/
RUN python -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir=/dist .

FROM base
COPY --from=build /dist/ /dist/
RUN python -m pip install --no-index --no-deps /dist/*.whl && python -m pip check
USER 65532:65532
WORKDIR /tmp
ENTRYPOINT ["roboareal"]
CMD ["demo"]
