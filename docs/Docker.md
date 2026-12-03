# 用 Docker 运行（可选）

平常用 `uv tool install` 装成全局命令就够了（见 README）。Docker 是**第二种**运行方式，适合想多一层保护的情况：

- **原始文件在系统层面只读**：书目录以 `:ro` 挂进容器，程序就算出错、配置写错，也改不了、删不了原书。
- **解析音频的 FFmpeg 关在容器里**：有声书多半是网上下载的，FFmpeg 的解析器历史上出过不少漏洞，放进容器多隔一层。
- **真正离线**：不用大模型时加 `--network none`，容器完全没有网络。

代价：带显卡库的镜像约 5 GB；只支持 Linux / WSL2 上的 Docker（Windows 原生、macOS 还是用 pip / uv 装）。

## 准备

- 装好 Docker；用显卡还要装 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  （WSL2 上装在 WSL 的 Linux 里）。镜像不需要 CUDA 基础镜像：cuBLAS / cuDNN 由 pip 装的 `nvidia-*` 包提供，驱动由 Toolkit 挂进来。
- 数据目录还是 `~/cutaudio-data`（`books/`、`configs/`、`work/`、`output/`），和不用 Docker 时一样。
- 镜像里的用户 uid 是 1000（WSL2 / Linux 上第一个用户通常就是 1000），写出来的成品归你所有。

## 用 docker compose（推荐，cutaudio 和 Ollama 一起管）

在代码目录里：

```bash
docker compose build
```

```bash
docker compose up -d ollama
```

```bash
docker compose exec ollama ollama pull qwen3.5:9b
```

```bash
docker compose run --rm cutaudio models
```

```bash
docker compose run --rm cutaudio auto 示例书
```

- `models` 下载语音识别模型（约 4.6 GB），存在名为 `models` 的卷里，只需一次。
- cutaudio 和 ollama 共用一个网络：配置里默认的 `http://localhost:11434` 照样是“本机”，转写文字不出这两个容器。
- 数据目录不在 `~/cutaudio-data` 时，前面加 `CUTAUDIO_DATA=/path/to/data`。

## 只用 docker run

```bash
docker build -t cutaudio .
```

没有 NVIDIA 显卡时 `docker build --build-arg EXTRAS= -t cutaudio .`（不装显卡库，镜像小很多），运行时去掉 `--gpus all`。

```bash
docker run --rm --gpus all --network none -v ~/cutaudio-data:/data -v ~/cutaudio-data/books:/data/books:ro -v cutaudio-models:/models cutaudio auto 示例书
```

`--network none` 时用不了大模型：书的配置里写 `llm: {enabled: false}`，只用规则（不改的话环境检查会停下来问）。
第一次下载模型要联网：`docker run --rm -v cutaudio-models:/models cutaudio models`。

## 核对网页（ca ui）

核对网页只监听容器里的 127.0.0.1，要让宿主机的浏览器打开，用宿主机网络（Linux / WSL2）：

```bash
docker run --rm --network host -v ~/cutaudio-data:/data -v ~/cutaudio-data/books:/data/books:ro -v cutaudio-models:/models cutaudio ui 示例书
```

打开终端里打印的网址（带 `?t=…` 令牌）。

## 注意

- 容器里数据目录的路径是 `/data`，和宿主机上不同。同一个数据目录一会儿用 Docker、一会儿不用时，程序会自动改写缓存里的路径
  （打印“数据目录从 … 搬到了 …”），不影响结果，只是第一次切换时多花几秒。
- 升级：`git pull` 后重新 `docker compose build`；依赖按 `uv.lock` 锁定的版本安装，和 CI 测过的一样。
