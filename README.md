# cutaudio：有声书片头片尾批量修剪

> **English summary.** cutaudio is an offline batch tool for Chinese serialized audiobooks (hundreds to thousands of
> episode files). It finds each book's recurring intro/outro, the "第N集" announcement and the narrator's ad-libbed
> promos, and trims every file losslessly — same file names, same codec, no re-encoding. Optionally it splices the
> trimmed episodes into chaptered m4b volumes. Speech recognition runs locally with Qwen3-ASR (one model, NVIDIA GPU)
> or faster-whisper; with Whisper, an optional local LLM (via Ollama) handles the few cases rules can't decide. Nothing is uploaded anywhere.

把一本有声书（几百上千个分集文件）每个文件开头的片头、结尾的片尾、主播的口播插话剪掉，成品和原始文件一一对应，
**文件名、格式、标签、封面都不变，不转码**。也可以选择把剪好的各集拼成几卷带章节的 m4b。

全程在本机离线运行：语音识别用本机的 Qwen3-ASR（有 NVIDIA 显卡时推荐）或 faster-whisper，用 Whisper 时可选的大模型判断用本机 Ollama，不调用任何云端服务，不上传任何音频。

## 能做什么

- **自动找出每本书固定的片头片尾**：用音频指纹找出每集重复的片头、片尾音乐，不用人工指定。
- **学这本书的“骨架”**：均匀抽 30 集，学出每集都一样的开场白、结束语（“欢迎收听……出品”“感谢收听本集……”），
  按它逐集核对剪口；结束语中间夹着每集不同的人名也认得出。
- **报幕默认保留**：每集从“第 N 集（+标题）”开口处开始，前面的片头、主播插话剪掉；也可以设置成连报幕一起剪。
- **主播的即兴插话**（求订阅、解释更新、推新书）：先按规则剪，规则定不了的才交给本机大模型，并且要两次判断一致才剪。
- **认文件名规律、排顺序**：几种读集数的方式（开头序号、“第N集”、文件内嵌标题……）按整本书打分选最好的，
  扫描时打印认出的规律，例如 `{序号}.书名-{标题}-某站；集数 1~1511，不缺不重`。
- **中途不打断**：集数不连续、原始文件缺数据、长度不对、剪口拿不准，都照常处理完，统一写进 `需要核对.txt`
  （哪个文件、什么问题、听哪里、怎么改）。程序先自己复核拿不准的剪口，只把真正要人听的列出来。
- **听到不对随手改**：`ca cut 书名 集数 时间段`，时间就是播放器里的播放时间，只重写改到的那个文件。
- **原始文件只读**，绝不改动。

## 合法使用

本工具只处理你自己有权使用的音频文件（例如自己购买、下载用于个人收听的有声书），不提供任何下载、解密或绕过版权保护的功能。
剪切后的成品请只用于个人收听，不要传播。

## 环境要求

- Python 3.10~3.14（语音识别用的 onnxruntime 还没有 3.15 的安装包；机器上默认是 3.15 时，安装命令里加 `--python 3.13`）；ffmpeg 不用另装（随依赖自带）。
- 推荐 NVIDIA 显卡（语音识别快很多）；没有显卡会自动改用 CPU，可以用但很慢。
- 磁盘：语音识别模型约 4.6 GB；每本书处理时还需要约原书 2.5 倍的临时空间。
- 推荐：显存 12 GB 以上时装 `[qwen]`，只用 Qwen3-ASR 一个模型，剪得更准，也不需要 Ollama（多装约 6 GB 的 PyTorch，模型约 6 GB）。
- 可选（用 Whisper 时）：[Ollama](https://ollama.com) 和一个本机大模型（默认 `qwen3.5:9b`），用来判断规则定不了的主播插话。
- 主要在 Linux / WSL2 上使用和测试。

## 安装

```bash
git clone https://github.com/foodsaid/cutaudio.git && cd cutaudio
uv tool install --python 3.13 ".[gpu]"      # 装成全局命令 cutaudio / ca；没有 NVIDIA 显卡就去掉 [gpu]；单模型写 ".[gpu,qwen]"
ca models                     # 联网时运行一次，下载语音识别模型，之后完全离线
```

也可以从 PyPI 装（包名是 `cutaudiobook`，装好后的命令仍是 `cutaudio` / `ca`）：

```bash
pip install "cutaudiobook[gpu]"   # 或 uv tool install --python 3.13 "cutaudiobook[gpu]"；没有 NVIDIA 显卡就去掉 [gpu]；单模型写 [gpu,qwen]
```

不用 uv 也行：`python -m venv .venv && .venv/bin/pip install -e ".[gpu]"`，之后用 `.venv/bin/ca`。

也可以用 Docker 运行（可选：原书目录只读挂载、可以完全断网），见 [docs/Docker.md](docs/Docker.md)。

## 快速开始

数据放在仓库以外的数据目录（默认 `~/cutaudio-data`，可用环境变量 `CUTAUDIO_DATA` 改）：

```
~/cutaudio-data/
  books/书的文件夹/    原始分集文件（只读）
  configs/            每本书的设置，自动生成
  work/               中间文件，做完可删
  output/书名/         成品和报告
```

```bash
ca look "books/示例书.某作者.演播某主播.2020.AAC.96kbps"   # 可选：先抽 60 集看看要不要剪、大约剪多少（一两分钟）
ca auto "books/示例书.某作者.演播某主播.2020.AAC.96kbps"   # 第一次：登记并一条命令做完
ca auto 示例书                                            # 以后写书名开头就行；中断后再运行会接着做
ca auto 示例书 --merge                                    # 另外拼成带章节的 m4b（放在 output/书名/合并/）
```

做完先看 `output/书名/需要核对.txt`，再看 `处理报告.txt`。

| 成品方式 | 命令 | 成品 |
|---|---|---|
| 逐个修剪（默认） | `ca auto 书名` | 和原始文件同名、同格式（后缀写错的改正），在 `output/书名/` |
| 合并成 m4b | `ca auto 书名 --merge [--parts N]` | 先逐个修剪，再按集数顺序拼成 1~20 卷带章节的 m4b；编码不一致时只在拼接前转成 AAC-LC |

听到哪里不对：

```bash
ca cut 示例书 190 15:08-        # 第 190 集从播放时间 15:08 剪到结尾
ca cut 示例书 5 -0:03           # 第 5 集剪掉开头 3 秒
ca cut 示例书 190 恢复结尾        # 剪多了，恢复
ca listen 示例书                # 把要核对的剪口拼成一个试听文件，滴一声就是剪口
ca ui 示例书                    # 在本机开核对网页：逐处试听成品和原文件剪口前后，听准了点一下就剪
```

全部用法见 [docs/使用手册.md](docs/使用手册.md)，`ca` 不带参数显示命令一览。

## 工作原理

`ca auto` 依次做 8 步，每一步的结果都存下来，中断后从断点接着做：

1. **登记**：从文件夹名认出书名、作者、演播、年份，生成 `configs/书名.yaml`。
2. **环境检查**：显卡、模型、Ollama、磁盘空间、原始文件是否完整。
3. **扫描、排序**：认出文件名规律和集数，解出每集首尾的分析窗口。
4. **找片头片尾**：每集首尾做音频指纹，找出全书重复出现的片段当模板。
5. **精修切点**：每集首尾做语音识别（先用快模型，拿不准的再用大模型复查），定报幕、插话、片尾的位置；
   再按全书骨架逐集核对。
6. **集数核对、复核**：把每集报的“第几集”和文件顺序对照；拿不准的剪口转写前后几句，让大模型复核剪多了还是没剪干净。
7. **导出**：按剪切点直接拷贝音频数据（不转码），合并方式再拼接成 m4b。
8. **校验**：成品时长逐个对照剪切方案；均匀抽 40 处转写开头、结尾，看还有没有固定的开场白、结束语。

## 局限

- 规则是为**中文**有声书写的（“第 N 集”报幕、中文推广用语）；语音识别固定用中文。
- 每集开头、结尾的处理主要靠语音识别，2000 集的书在 RTX 4080 上约 2 小时；之后改切点、重新导出只要几分钟。
- 合并时如果原文件是 HE-AAC，因为没有 HE-AAC 编码器，会转成 AAC-LC（默认 96k，有一次轻微的有损转码）；默认的逐个修剪不受影响。
- 显存有限：语音识别和大模型会同时占用显卡，一次只处理一本书（多本用 `ca auto 全部` 排队）。

## 代码结构

| 文件 | 做什么 |
|---|---|
| `cli.py` | 命令行入口（`ca …`） |
| `auto.py` | `ca auto` 的 8 个步骤、提问、处理报告 |
| `new.py` | 登记新书：从文件夹名认书名、作者、演播，生成配置 |
| `scan.py` | 扫描源文件、认文件名规律排顺序、解出每集首尾的分析窗口 |
| `analyze.py` | 音频指纹：找全书重复的片头片尾模板 |
| `asr.py` | 语音识别：载入模型、人声检测、转写、识别结果缓存 |
| `words.py` | 文字规则：主播用语、推广关键词、报幕“第 N 集”和集数匹配 |
| `refine.py` | 精修每集的开头、结尾，拼出全书剪切方案 |
| `skeleton.py` | 全书骨架：学每集固定的开场白、结束语，按它逐集核对剪口 |
| `look.py` | `ca look`：抽样看这本书要不要剪 |
| `integrity.py` / `advice.py` | 集数核对；复核拿不准的剪口、写核对建议 |
| `trim.py` / `export.py` | 逐个修剪导出；合并成 m4b |
| `verify.py` / `notes.py` | 校验成品；写“需要核对.txt” |
| `review.py` | `ca cut` / `listen` / `review`：人工修正和试听 |

## 开发与测试

```bash
uv sync --extra dev        # 按 uv.lock 锁定的版本装（CI 和发布也一样）；依赖只以 uv.lock 为准
uv run ruff check .        # 只查真正的错误：语法、未定义的名字、没用到的导入
uv run pytest -q           # 全部测试约 3 分钟，不需要显卡、模型和任何真实音频
```

- **规则**（`tests/test_rules.py`、`test_skeleton.py`、`test_advice.py` 等）：改判断规则时先加一条“以前判错的例子”，再改代码。
  改规则前后在几本真书上比一下剪口：`python scripts/baseline.py save` 存基准，改完 `check`（见 docs/回归样本.md）。
- **回归样本**（`tests/cases/*.yaml`）：真实遇到过的文件名样子、开头结尾难例（名字都换成占位名）。遇到新问题先在这里加一条，
  怎么加见 [docs/回归样本.md](docs/回归样本.md)。
- **全流程**（`tests/test_pipeline.py`、`test_auto.py`）：用程序生成的噪声合成一本小书，跑完扫描、找模板、定切点、导出、校验。
- **仓库卫生**（`tests/test_repo_hygiene.py`）：音频、数据目录、本机路径、邮箱、密钥不得进仓库；
  代码、测试、文档里的书名只用占位名（示例书、某作者、某主播、某平台）。

加依赖或升级：改 `pyproject.toml`（只写下限）后运行 `uv lock`，把 `uv.lock` 一起提交；Dependabot 每周会提依赖和 Actions 的升级。

安全问题请不要公开提 issue，见 [SECURITY.md](SECURITY.md)。

欢迎提 issue 和 PR。报告问题时请附上 `处理报告.txt` 和 `需要核对.txt` 里相关的几行，以及文件名的样子（可以把书名换成占位名），
不要附音频文件。

## 致谢

[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)、[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[PyAV](https://github.com/PyAV-Org/PyAV)、
[FFmpeg](https://ffmpeg.org)（经 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg)）、[Ollama](https://ollama.com)。

## 许可证

[MIT](LICENSE)
