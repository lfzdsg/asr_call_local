# 模仿 GPT Live、Gemini Live 和豆包的语音助手系统

Windows 麦克风会话默认使用 **SenseVoiceSmall INT8** 本地识别、**OpenAI 兼容 Chat Completions** 云端模型和 **faster-qwen3-tts 0.6B CustomVoice** 本地合成。ASR 在 VAD 判定一轮结束时出最终文本。TTS 使用 RTX CUDA Graph，启动时预热并捕获两张图。

屏幕显示完整正文。模型先输出简短口播，程序验证口播后按句合成。正文仍可继续流式返回，播放器按到达的 PCM 播放。开口打断时，程序取消原 HTTP 流，清空播放队列并中止已提交给 PortAudio 的缓冲，再恢复播放。正在运行的 CUDA 步骤结束后释放旧合成，过期 PCM 按回复 ID 丢弃。

## 用 Agent 帮你安装

如果你用 Codex、Claude Code 或其他能在本机运行终端的编程助手，可以把下面这段发给它。这里的 Agent 是帮你安装项目的工具，不是项目运行时可选的 OpenCode 后端。

> 请阅读 https://github.com/lfzdsg/asr_call_local 的 README，按「从零安装」在我的 Windows 电脑上配置。优先使用 **Qwen3-ASR 0.6B INT8** 做语音识别，按下方的 Qwen3-ASR 步骤下载权重；TTS 仍用 Qwen3-TTS 0.6B CustomVoice。先检查已有的工具和模型，避免重复下载安装。第一次先关闭 OpenCode，验证基础语音能启动。需要 API Key 时让我在本机输入，不要让我发到聊天里。

**模型怎么选：** 优先看识别质量就试 Qwen3-ASR 0.6B INT8；更在意回复速度就用默认的 SenseVoiceSmall INT8。两者的准确率、速度差异见 [本机对比](benchmarks/asr_benchmark.md)。

## 从零安装（Windows）

**先跑通语音，再接 Agent。** 以下以 Windows 11 x64、NVIDIA 显卡和 DeepSeek API 为例。识别和合成在本机运行，对话文字由 DeepSeek 生成。OpenCode 不属于基础语音的必装项。

### 1. 装基础软件并克隆

先安装 [Git for Windows](https://git-scm.com/download/win)、[Python 3.12 x64](https://www.python.org/downloads/release/python-3128/)（保留 Python Launcher），以及支持 CUDA 12.4 的 [NVIDIA 驱动](https://www.nvidia.com/Download/index.aspx)。这里用带 CUDA 运行时的 PyTorch，不用另装 CUDA Toolkit。准备一个 [DeepSeek API Key](https://platform.deepseek.com/api_keys)，它不是聊天网站密码。

安装后**新开一个 PowerShell**，下方命令在同一个窗口按顺序运行：

```powershell
git clone https://github.com/lfzdsg/asr_call_local.git
cd asr_call_local
py -3.12 --version
nvidia-smi
```

### 2. 创建 Python 环境并安装依赖

```powershell
py -3.12 -m venv .venv-voice
$py = '.\.venv-voice\Scripts\python.exe'
& $py -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements-voice.txt "numpy==1.26.4" "sherpa-onnx==2.0.4" "transformers==5.15.1" "huggingface-hub>=1.5,<2" "accelerate==1.12.0" "librosa==0.10.2" "soundfile==0.12.1" "sox==1.5.0" "onnxruntime==1.18.0" einops
& $py -m pip install --no-deps "qwen-tts-hf==0.1.1.post1" "git+https://github.com/andimarafioti/faster-qwen3-tts.git@b35fdc7d71eb3e4d19e63f4b4a330a1aef31d682"
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

最后一行应显示类似 `2.5.1+cu124 12.4 True`。如果不是 `True`，先检查 NVIDIA 驱动和 PyTorch 安装。这套配置在 RTX 4060 8 GB 上验证过；8 GB 是测试配置，不是最低要求。

### 3. 下载 ASR 和 TTS 模型

仓库不带权重。以下命令把 **SenseVoiceSmall INT8** 和 **Qwen3-TTS 0.6B CustomVoice** 下载到启动器默认查找的位置：

```powershell
New-Item -ItemType Directory -Force .\models | Out-Null
$asr = 'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09'
$archive = Join-Path .\models "$asr.tar.bz2"
Invoke-WebRequest -Uri "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$asr.tar.bz2" -OutFile $archive
tar.exe -xf $archive -C .\models
& .\.venv-voice\Scripts\hf.exe download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir .\models\Qwen3-TTS-12Hz-0.6B-CustomVoice

Test-Path ".\models\$asr\model.int8.onnx"
Test-Path ".\models\$asr\tokens.txt"
Test-Path .\models\Qwen3-TTS-12Hz-0.6B-CustomVoice\config.json
Test-Path .\models\Qwen3-TTS-12Hz-0.6B-CustomVoice\model.safetensors
```

四个检查都应返回 `True`。手动下载时，不要多套一层同名目录。[SenseVoice 下载说明](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) · [Qwen3-TTS 权重](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)

#### 改用 Qwen3-ASR 0.6B INT8（可选）

这一步只替换第 3 步的 SenseVoice 权重；Qwen3-TTS 仍按上面下载。只用 Qwen3-ASR 时，不需要下载 SenseVoice。

```powershell
New-Item -ItemType Directory -Force .\models | Out-Null
$qwenAsr = 'sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25'
$qwenArchive = Join-Path .\models "$qwenAsr.tar.bz2"
Invoke-WebRequest -Uri "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$qwenAsr.tar.bz2" -OutFile $qwenArchive
tar.exe -xf $qwenArchive -C .\models
```

下载后，在 Quick 菜单选 **5**，保存 **Qwen3-ASR 0.6B INT8（CPU）**，再按下一步配置和启动。只想临时试一次，可在完成 API 配置后运行 `.\start_voice_quick.cmd --start --asr qwen3`。[模型来源](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html)

### 4. 第一次开口

```powershell
.\start_voice_quick.cmd
```

选 **2** 配置：聊天模型选 **DeepSeek**，OpenCode 先选**关闭**，其他项可保留默认，按提示填 API Key。回到菜单选 **1** 启动。看到「麦克风已就绪」后戴耳机说「你好」；看到转写并听到回复，就装好了。也可以选 **4** 打开浏览器工作台。

- 找不到麦克风或没有声音：用 `& $py -m voice_core.audio_check devices` 查看设备。
- 想接入 Agent：现在才需要装 Node.js，按下方 [OpenCode 安装与启动](#opencode-agent安装与启动) 操作，不用重装 Python 环境。

## 命令行启动

双击 [start_voice.cmd](start_voice.cmd)。当前工作区的独立环境是 `.venv-voice`。第一次启动按提示输入服务商的 **API 基础地址、模型 ID、API 密钥**。密钥输入不回显，只用于当前进程。启动时会打印日志位置。看到「麦克风已就绪」后戴耳机说话，按 `Ctrl+C` 退出。

如果已经设置了 `VOICE_LLM_BASE_URL`、`VOICE_LLM_MODEL` 和 `VOICE_LLM_API_KEY`，启动器直接使用进程环境。也可用命令行传入基础地址和模型。BASE URL 可以是以 `/v1` 结尾的服务地址，也可以是完整的 `/chat/completions` 地址。

```powershell
.\start_voice.cmd --llm-url https://your-provider.example/v1 --model YOUR_MODEL_ID
```

云端请求包含 ASR 文本和最近的文字上下文。录音和合成音频在本机处理。日志保留时间点与错误，正文和口播显示在终端。

使用 DeepSeek 时，运行 `.\start_voice.cmd --deepseek`。启动器选择 `https://api.deepseek.com` 和 `deepseek-flash`，读取当前进程的 `DEEPSEEK_API_KEY` 或提示输入。请求会关闭思考模式以便尽早开始口播。[DeepSeek API 文档](https://api-docs.deepseek.com/guides/thinking_mode/)

- 选择设备时用 `--input-device`、`--output-device`。查看设备编号用 `.\.venv-voice\Scripts\python.exe -m voice_core.audio_check devices`。
- 可用 `--wav PATH` 回放单声道 PCM16 录音，进行可重复的联调。
- 既有本地文字模型可通过 `--local-llm` 或 `--gguf PATH` 启动。可通过 `--asr zipformer`、`--tts vits` 切换旧实现。
- 默认模型可用 `--asr-dir`、`--tts-dir` 覆盖。CUDA TTS 默认音色为 Vivian。

## ASR 模型测试

在同一批 20 条本机录音上，绕过 VAD，对比预热后提交整段音频到最终文本的时间：

| CPU 模型 | 字符错误率 | 终稿 P50 / P95 |
| --- | ---: | ---: |
| Zipformer 混合 INT8 | 16.6% | 225 / 315 ms |
| SenseVoiceSmall INT8（默认） | 4.0% | 264 / 394 ms |
| Qwen3-ASR 0.6B INT8 | 2.7% | 1,505 / 1,909 ms |

[详细结果与复测步骤](benchmarks/asr_benchmark.md)也记录了 Qwen3-ASR FP32、Fun-ASR-Nano CPU/GPU，以及中英术语加热词的小样。上述延迟不是从开口到助手回复的总时间。

## 时延日志

`logs/voice-*.log` 按轮次记录 VAD 尾静音 `endpoint_ms`、提交到 ASR 终稿 `asr_final_ms`、云模型请求到首个文字增量 `llm_first_delta_ms`、TTS 启动到首个 PCM `tts_first_pcm_ms`，以及语音结束到首个预计播放样本 `last_voice_to_dac_ms`。播放时间来自 PortAudio 的 DAC 时间戳估算。

## 后续接入语音 API

ASR 和 TTS 各自通过 [适配接口](voice_core/cascade.py) 注入对话链路。当前启动选项使用本地语音后端，文字模型支持 OpenAI 兼容的 Chat Completions API。接入语音 API 时，可以分别实现 ASR 或 TTS 适配器，在 [启动器](voice_core/chat.py) 注册，并独立切换。

- ASR 可以在本机 VAD 判定说完后发送一段音频。若需要边说边识别，则由流式适配器处理远端会话、临时转写与终稿。本机对话仍由终稿触发。
- TTS 可以整段返回，或边合成边交付 PCM。接入流式接口时，由适配器处理解码、重采样和请求取消，播放层按回复编号处理打断。
- 配置示例使用占位符，密钥通过进程环境或凭据管理器传入。项目日志和试听结果使用本机目录保存。

## 测试

```powershell
.\.venv-voice\Scripts\python.exe -m unittest discover -s tests -v
```

单元测试包含模拟的 ASR、SSE 文本流、流式音频和打断竞争，无需权重与云端密钥。


## OpenCode Agent：安装与启动

**推荐：由 Quick 启动器安装和管理。** 先从 [Node.js 官网](https://nodejs.org/en/download) 安装 Windows 版 Node.js（含 npm），重新打开 PowerShell，运行 `node --version`、`npm.cmd --version`。如果终端找不到 `npx.cmd`，先检查 Node.js 是否在 PATH。

在 `start_voice_quick.cmd` 的菜单 **2** 开启 OpenCode，填写 DeepSeek API Key。Quick 会用 `npx.cmd` 下载 `opencode-ai@1`（首次需访问 npm），自动在 `127.0.0.1` 启动服务并在退出时停止，无需全局安装 OpenCode。启动器会生成本次会话的端口和密码，默认走 OpenCode 直连。API Key 保存在 Windows 凭据管理器，不写入 Git。Quick 的托管 OpenCode 使用 DeepSeek，即使普通聊天配置了不同的提供商，也要为 OpenCode 配置 DeepSeek Key。

**可选：手动运行 OpenCode V1。** 如果想单独管理服务，可执行以下命令；也可以用 `npm.cmd install -g opencode-ai@1` 安装后直接运行 `opencode serve`。手动运行时，在 OpenCode 自己的配置里设置提供商和模型；Quick 保存的配置不会自动传给手动启动的服务。

```powershell
# 终端 1：设置 OPENCODE_SERVER_PASSWORD 后，启动仅本机可访问的服务
npx.cmd --yes --package=opencode-ai@1 -- opencode serve --hostname 127.0.0.1 --port 4096

# 终端 2：设置同一个 OPENCODE_SERVER_PASSWORD，再从本项目目录启动
.\start_voice.cmd --agent-adapter opencode --opencode-port 4096 --agent-workspace .
```

如果给服务设置了自定义 `OPENCODE_SERVER_USERNAME`，两个终端也要保持一致。手动启动未使用 Quick 的权限配置；请在 OpenCode 中单独限制工具和工作区权限。旧模式 `--agent opencode` 则只将后台任务交给 OpenCode，普通对话仍由原聊天模型处理。

OpenCode 服务在本机运行不等于模型在本机：如果使用云端模型，转写和用于处理任务的代码上下文可能发给服务商。请只启用允许读取的工作区。

## Windows 一键配置和启动

双击 `start_voice_quick.cmd`，选 2 配置模型、OpenCode、音色和打断档位，再按回车启动。
设置（含自定义 API 地址与模型 ID）保存在未跟踪的 .voice-quick.json。
在菜单 2 里输入的 API Key 由 Windows 凭据管理器保管，不进入 JSON、日志或启动命令；换 Key 时再选 2。
若已正确使用环境变量，也可继续用环境变量；自定义 API 的环境变量密钥只在 Base URL 匹配时使用。
选 3 临时关闭 OpenCode；`start_voice_quick.cmd --start` 按保存的配置直接启动。
选 5 切换并保存识别模型。`start_voice_quick.cmd --start --asr qwen3` 只为本次启动指定 Qwen3-ASR INT8。
原来的 `start_voice.cmd` 仍可以照常使用。

默认「平衡」只在实际播放语音时要求至少 160 ms 连续人声，且比普通门槛高 4 dB。
「稳一点」是 240 ms / +6 dB；「敏感」是 80 ms / +0 dB。普通录音门槛独立设置，默认 -40 dBFS。
这不是回声消除，用外放仍可能需要耳机。
开启 OpenCode 后，脚本用 npx 启动 OpenCode V1，无需全局安装，首次需要网络。
OpenCode 服务只绑定本机，退出语音时停止本次启动的服务。
OpenCode 使用 DeepSeek；在菜单 2 保存一次，以后每次自动读取，同一次启动内由 DeepSeek 聊天和 OpenCode 共享。

「后台任务」也可以单独说，听到提示后 20 秒内说具体任务，或说「取消」。
「系统存储空间」「C 盘还有多少空间」由程序直接查本机固定磁盘，不交给 OpenCode。

OpenCode 返回后，语音端会等双方空闲，自动读一句结果；全文仍会打印。提前问「后台结果」会消耗待播通知。

启用 OpenCode 时也可以直接问「这个项目怎么启动」或说「帮我读一下 README」。
明确的项目文件查询直接派发，部分含糊的仓库问题先由聊天模型做一次短判定。
普通聊天、查磁盘和需要写入或执行命令的请求不走自动派发；原来的口令仍可使用。

### 本机语音工作台

双击 start_voice_quick.cmd 后选 4，或运行 start_voice_quick.cmd --start --workbench。
浏览器里点「新建会话」或切换左侧会话，下一轮麦克风输入进入当前会话；
切换不会移动已发出的任务。会话与转写只保留在这一次启动的内存中。
普通聊天、路由请求、OpenCode 的用量按接口返回的数据分开显示，不是账单。
在 DeepSeek 官方端点上，明确的公开信息请求可选择联网搜索；搜索由 DeepSeek API 执行并可能按次收费。
口令仍可使用；OpenCode 仍为只读。工作台只监听回环接口，链接不应对外分享。

选择工作台后，页面先打开并显示启动阶段。可以提前打字提交，文字在当前会话排队，
语音服务就绪后按顺序处理；切到别的会话不会改变队列归属。
在输入框按 Enter 发送，Shift+Enter 换行。已有麦克风与口播操作仍可用。

在工作台文字框中单独粘贴一个盘符开头的项目目录（或 file:/// 本机链接），
会把当前会话的 OpenCode 只读工作区切到该目录，不会把裸路径提交给聊天模型。
页面显示当前目录；接着可问「看看这个目录」。不会把整个盘设成工作区。
语音快启会为 OpenCode 加载网页搜索工具。OpenCode 根据公开信息是否需要实时核实来决定搜索，例如「今天的 A 股形势怎么样」。
可以说「不要联网」来停止本轮搜索。搜索复用已保存的 DeepSeek API Key，可能按用量收费。口播会说明查到的重点，来源网址显示在正文和工作台。
语音端既有的本地磁盘查询不需要 OpenCode，也不联网。

### Agent 直连和适配器

配置里开启 OpenCode 时，默认使用「OpenCode 直连」。语音端不再先请求独立的聊天模型；
同一个工作台会话与工作区共享一条 OpenCode 会话，语音端从事件流取回答、工具状态和用量。
工具开始后约两秒仍没有结果，或者整轮等待约四秒仍未收到可播报的回复时，语音端最多说一句简短进度。结果回来后继续播报，开口可以打断。
保留「旧模式：聊天模型 + OpenCode 后台」作为回退。「仅语音启动」仍不启动 Agent。
查磁盘和切本机工作区仍由程序处理。OpenCode 仍是只读，公开搜索按本轮请求审批；
切换到另一工作区后会使用该工作区自己的 Agent 上下文。
增加其他后端时实现 voice_core/agent_adapter.py 的 AgentAdapter 接口，
在 connect_adapter 中注册连接，并在 quickstart.py 的 AGENT_RUNTIMES 中注册启动方式。

语音模式默认关闭 DeepSeek 的深度思考，仍可调用只读工具；该设置由启动器传给 OpenCode。

实时口语提示词和播放感知上下文可用 `--voice-prompt`、`--voice-context` 独立开启。试听、回退及基准运行方式见 [实时语音对话评估](benchmarks/voice_dialogue.md)。
