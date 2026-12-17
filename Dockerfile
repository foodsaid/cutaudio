# 可选的第二种运行方式：Docker（不替换 uv / pip 安装）。用法见 docs/Docker.md
# 好处：书目录可以只读挂载（系统层面保证原始文件不会被改），解析音频的 FFmpeg 也关在容器里；不用大模型时可以 --network none 彻底断网。
# 显卡：不需要 CUDA 基础镜像——cuBLAS/cuDNN 由 pip 装的 nvidia-* 包提供，显卡驱动由 NVIDIA Container Toolkit 挂进来。
FROM python:3.14-slim-bookworm

# 没有 NVIDIA 显卡：docker build --build-arg EXTRAS= .（镜像小很多）
ARG EXTRAS=gpu
COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH \
    CUTAUDIO_DATA=/data HF_HOME=/models CUTAUDIO_NO_BROWSER=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app
# 先只装依赖（按 uv.lock 锁定的版本），代码改了不用重装依赖
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project ${EXTRAS:+--extra $EXTRAS}
COPY cutaudio ./cutaudio
RUN uv sync --locked --no-dev --no-editable ${EXTRAS:+--extra $EXTRAS} \
    && useradd --create-home --uid 1000 ca \
    && mkdir -p /data /models && chown ca:ca /data /models

# 和 WSL2 / Linux 上常见的第一个用户同一个 uid，写出来的成品归你所有
USER ca
VOLUME ["/models"]
ENTRYPOINT ["cutaudio"]
CMD ["--help"]
