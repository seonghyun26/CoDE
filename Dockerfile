# syntax=docker/dockerfile:1.6

ARG MICROMAMBA_VERSION=1.5.10
FROM mambaorg/micromamba:${MICROMAMBA_VERSION}

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        git ca-certificates libxrender1 libxext6 libsm6 \
 && rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER

WORKDIR /workspace/VoxBind

RUN micromamba install -y -n base -c conda-forge conda-lock \
 && micromamba clean --all --yes
ARG MAMBA_DOCKERFILE_ACTIVATE=1

COPY --chown=$MAMBA_USER:$MAMBA_USER env/voxbind.conda-lock.yml /tmp/voxbind.conda-lock.yml
RUN micromamba run -n base conda-lock install --micromamba -n voxbind /tmp/voxbind.conda-lock.yml \
 && micromamba clean --all --yes

COPY --chown=$MAMBA_USER:$MAMBA_USER env/voxeval.conda-linux-64.lock env/voxeval.pip.lock.txt /workspace/VoxBind/env/
COPY --chown=$MAMBA_USER:$MAMBA_USER script/00_setup_env.sh script/_common.sh /workspace/VoxBind/script/
RUN bash script/00_setup_env.sh voxeval \
 && micromamba clean --all --yes

COPY --chown=$MAMBA_USER:$MAMBA_USER . /workspace/VoxBind
RUN chmod -R a+rX /workspace/VoxBind
RUN micromamba run -n voxbind pip install --no-cache-dir -e . \
 && bash script/00_setup_env.sh mmseqs \
 && bash script/00_setup_env.sh --check \
 && micromamba clean --all --yes

ENV ENV_NAME=voxbind \
    USER=$MAMBA_USER \
    MAMBA_DEFAULT_ENV=voxbind \
    HOME=/home/$MAMBA_USER \
    WANDB_MODE=disabled \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

CMD ["bash"]
