# syntax=docker/dockerfile:1
# LAFT-SM containers. Targets:
#   cpu   PyTorch 2.11.0 CPU build (requirements/research-lock-cpu.txt)
#   cuda  PyTorch 2.11.0 CUDA 12.8 build of the reported runs (requirements/research-lock-cu128.txt); needs the NVIDIA
#         Container Toolkit
# Both pin the Linux-only packages the locks leave open (requirements/linux-constraints.txt).
# The image holds the package, the scientific configuration, the reference results and the processed data files.
# Raw data, outputs (prepared data, checkpoints, predictions, tables) and the pretrained-model cache are mounted at
# run time (compose.yaml). libinjection-python (GPLv3+) is left out unless WITH_LIBINJECTION=1; it is compiled from
# source, with gcc installed for the build and removed after it.

ARG PYTHON_IMAGE=python:3.12.7-slim-bookworm@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d

FROM ${PYTHON_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LAFTSM_HOME=/opt/laftsm LAFTSM_OUTPUT_ROOT=/outputs HF_HOME=/cache/huggingface
WORKDIR /opt/laftsm
COPY requirements/ /tmp/requirements/

FROM base AS cpu-deps
ARG WITH_LIBINJECTION=0
RUN cd /tmp/requirements \
 && if [ "${WITH_LIBINJECTION}" = 1 ]; then cp research-lock-cpu.txt lock.txt \
      && apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev; \
    else grep -v '^libinjection-python==' research-lock-cpu.txt > lock.txt; fi \
 && pip install -r lock.txt -r release-additions.txt -c linux-constraints.txt \
 && if [ "${WITH_LIBINJECTION}" = 1 ]; then \
      apt-get purge -y --auto-remove gcc libc6-dev && rm -rf /var/lib/apt/lists/*; fi

FROM base AS cuda-deps
ARG WITH_LIBINJECTION=0
RUN cd /tmp/requirements \
 && if [ "${WITH_LIBINJECTION}" = 1 ]; then cp research-lock-cu128.txt lock.txt \
      && apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev; \
    else grep -v '^libinjection-python==' research-lock-cu128.txt > lock.txt; fi \
 && pip install -r lock.txt -r release-additions.txt -c linux-constraints.txt \
 && if [ "${WITH_LIBINJECTION}" = 1 ]; then \
      apt-get purge -y --auto-remove gcc libc6-dev && rm -rf /var/lib/apt/lists/*; fi

# the package (non-editable) and the files of the source tree that it reads through LAFTSM_HOME
FROM base AS app
COPY pyproject.toml README.md LICENSE /tmp/src/
COPY src/ /tmp/src/src/
COPY configs/ /opt/laftsm/configs/
COPY results/reference/ /opt/laftsm/results/reference/
COPY data/README.md /opt/laftsm/data/README.md
COPY data/processed/ /opt/laftsm/data/processed/

FROM cpu-deps AS cpu
COPY --from=app /tmp/src /tmp/src
COPY --from=app /opt/laftsm /opt/laftsm
RUN pip install --no-deps --no-build-isolation /tmp/src && rm -rf /tmp/src /tmp/requirements
# the user that owns every file written to the mounts: the host user's UID and GID (compose.yaml)
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" laftsm \
 && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /usr/sbin/nologin laftsm \
 && mkdir -p /opt/laftsm/data/raw /outputs /cache/huggingface \
 && chown laftsm:laftsm /opt/laftsm/data/raw /outputs /cache/huggingface
USER laftsm
ENTRYPOINT ["laftsm"]
CMD ["--help"]

FROM cuda-deps AS cuda
COPY --from=app /tmp/src /tmp/src
COPY --from=app /opt/laftsm /opt/laftsm
RUN pip install --no-deps --no-build-isolation /tmp/src && rm -rf /tmp/src /tmp/requirements
# the user that owns every file written to the mounts: the host user's UID and GID (compose.yaml)
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" laftsm \
 && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /usr/sbin/nologin laftsm \
 && mkdir -p /opt/laftsm/data/raw /outputs /cache/huggingface \
 && chown laftsm:laftsm /opt/laftsm/data/raw /outputs /cache/huggingface
USER laftsm
ENTRYPOINT ["laftsm"]
CMD ["--help"]
