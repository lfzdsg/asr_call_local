# 实时语音对话评估

## 改动前的审计

- Windows 快启的保存配置为 OpenCode 直连、DeepSeek Flash，启动器向服务传递关闭思考模式的配置。直接调用 Chat Completions 时同样设置 `thinking.type=disabled` 并开启流式，当前链路没有覆盖温度和 `top_p`。
- 两条路径都有自己的 `<speech>…</speech>` 短口播提示。旧提示强调一两句摘要，缺少教学进度、用户纠正、语气和话题切换的指引。口播过长、复述用户、带标签、列表或代码时可能被过滤。先等口播块闭合，再把口播切成句子调用流式 TTS。切得过细可能影响语调，但这轮保留了合成机制以隔离 LLM 改动。
- 直接调用 Chat Completions 时，本机保留本次运行的回合记录，从最新六个回合槽位里只挑终稿，所以上下文有时不到六个有效回合。原逻辑还会把打断时已经生成的正文补进历史。OpenCode 直连沿用每个会话和工作区自己的服务端会话，普通请求原先只携带本轮文字和提示词。
- 音频停止时已有按 DAC 时钟估算的 `played_ms`，没有把播放位置关联到口播片段。屏幕正文、已排队的音频和用户可能听到的内容各有不同的进度。
- ASR 终稿才触发回复，且已有断句恢复等待。中间识别结果不会触发 LLM 请求。这轮保留 ASR、VAD、TTS 和已有打断机制。

## 开关和回退

```powershell
.\start_voice_quick.cmd --start --voice-prompt --voice-context
```

- `--voice-prompt` 使用独立的[实时语音提示词](../voice_core/voice_prompt.py)，含十组简短中文对话示例。口播按场景一到三句，复杂问题分几轮讲。口播与正文在一次流式请求里生成，口播过滤仍适用。
- `--voice-context` 选择最近六个有效回合，带上较早回合里明确表达的偏好原文。未完成的回复只作为口播历史保留已完整播放的合成段。当前话题、未解决问题和教学进度由模型结合这批上下文理解。OpenCode 继续使用自己的会话，额外收到应用的播放记录。遇到新会话时才用本机最近的对话恢复上下文。
- 播放记录基于整句合成的音频终点和设备时钟。句中打断时，记录 `played_ms` 及已完整播出的句子。句中播到的具体字没有对齐能力。OpenCode 仍持有本身的历史，接收到的播放记录用于纠正它对用户听到什么的判断。
- 两个开关可单独使用，缺省走原提示词和历史。默认格式校验失败时从现有正文择句。`--legacy-spoken-rewrite` 可以恢复直接调用 Chat Completions 时的第二次润色请求，供历史基线复查。

## 评估矩阵

| 变体 | 口播提示 | 上下文 | OpenCode 使用的模型 |
|---|---|---|---|
| A | 原提示 | 原上下文 | DeepSeek Flash |
| B | 实时语音提示 | 原上下文 | DeepSeek Flash |
| C | 实时语音提示 | 播放感知历史 | DeepSeek Flash |
| D | 实时语音提示 | 播放感知历史 | DeepSeek V4 Pro |

全部关闭思考模式。DeepSeek 的文档说明 Flash 在非思考模式忽略 `temperature` 和 `top_p`，因此 D 档只换模型。模型和兼容 API 行为以服务商文档为准。[DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)

[题库](voice_dialogue_cases.jsonl)含 50 个场景，分十类。每个场景有固定的用户发言和人工观察点，五个场景在首个完整合成段结束时注入打断。预先写好的下轮输入可能和某个模型的意外回答不完全贴合，评分时需要记录这类例子。评估逐轮保留口播、正文、中断标记、状态、错误和分阶段时间。

```powershell
# 跑通 50 场景和 A–D 的产物格式，无 API 用量
.\.venv-voice\Scripts\python.exe -m benchmarks.voice_dialogue --output benchmarks/results/dialogue-dry-run

# 在实际 OpenCode 直连上跑全部场景，使用固定的模拟音频输出
.\.venv-voice\Scripts\python.exe -m benchmarks.voice_dialogue --backend opencode --jobs 4 --output benchmarks/results/dialogue-text

# 逐个跑代表场景，实际合成 Qwen3-TTS WAV，供盲听
.\.venv-voice\Scripts\python.exe -m benchmarks.voice_dialogue --backend opencode --tts qwen --case v06 --case v16 --case v21 --output benchmarks/results/dialogue-audio
```

`blind.md` 按随机化样本号展示对话及可选 WAV。评分时只提供盲测材料和 `ratings.csv`，收齐后用 `unblind.json` 揭盲。自然度、上下文、相关性、准确性、长度、连贯性按 1–5 分记录。5 分表示在该场景下自然准确且无需补救，3 分表示能用但有可指出的问题，1 分表示明显答错、说不通或违背用户指令。另记复述和套话的出现次数，以及能定位问题的原句。

首 Token 用首个可见模型增量估算，OpenCode SSE 可能合并多个 token。口播文本就绪是解析器取得可朗读纯文本的时间。相对终稿的首块 PCM 时间由真实 TTS 小样测得，模拟 TTS 的对应列只用于验证记录格式。端到端语音用同一个 WAV 经过 VAD、ASR、LLM、TTS 和 PortAudio 回放，读取日志里的 `last_voice_to_dac_ms`，其起点是最近一次 VAD 检到的人声音频块结束，终点是首个预计送达 DAC 的音频帧。

```powershell
# 选择支持的默认扬声器，使用同一份 48 kHz PCM16 测试录音
$replay = 'benchmarks/results/voice-dialogue-opencode-pilot-20261210/device-input-48000.wav'
.\start_voice_quick.cmd --start --wav $replay
.\start_voice_quick.cmd --start --voice-prompt --voice-context --wav $replay
```

## 2026-12-10 观察结果

本地用模拟模型跑了全部 50 个场景，A–D 各 111 轮，共 444 轮。此数据用于验证用例、打断、文件输出和评分流程。

真实 OpenCode 全量对照同样完成 50 场景 × 四档。每档 111 轮，其中 5 轮为预定打断，未发生程序报错或空口播。此轮同时跑四个场景，合成环节使用模拟数据，适合看完整对话与口播准备时间。自动套话只匹配少数常见开场，不能替代人工评分。

| 变体 | 首可见模型增量 P50 / P95 | 口播文本就绪 P50 / P95 | 口播字符中位数 | 常见套话开场 |
|---|---:|---:|---:|---:|
| A | 703 / 1,203 ms | 943 / 1,851 ms | 45 | 3 |
| B | 703 / 1,094 ms | 961 / 1,638 ms | 51 | 1 |
| C | 672 / 1,469 ms | 905 / 1,671 ms | 53 | 0 |
| D | 906 / 1,516 ms | 1,916 / 5,706 ms | 35 | 1 |

[完整逐轮对话](results/voice-dialogue-opencode-50-20261210/transcripts.jsonl) · [文字盲测](results/voice-dialogue-opencode-50-20261210/blind.md) · [指标 CSV](results/voice-dialogue-opencode-50-20261210/summary.csv)

OpenCode 串行实跑小样用了三个场景，每档七轮。使用本机 Qwen3-TTS 0.6B、Serena、RTX 4060，四档均成功生成口播。如下时间从应用收到终稿开始统计。首个模型增量包含 OpenCode 启动本轮请求和首段 SSE 的开销。此处样本较小，不能据此判断 P95 的稳定性。

| 变体 | 首可见模型增量中位数 | 口播文本就绪中位数 | 首块 PCM 中位数 |
|---|---:|---:|---:|
| A | 641 ms | 880 ms | 1,371 ms |
| B | 812 ms | 920 ms | 1,436 ms |
| C | 781 ms | 1,029 ms | 1,549 ms |
| D | 938 ms | 2,213 ms | 2,892 ms |

小样使用的是合成终稿输入。它的首块 PCM 时间不含麦克风、VAD、ASR 或设备播放。实际 WAV 和课题顺序见 [试听盲测](results/voice-dialogue-opencode-pilot-20261210/blind.md)，延迟 P50/P95 见 [统计表](results/voice-dialogue-opencode-pilot-20261210/summary.csv)。

端到端回放使用一份 48 kHz 单声道合成 WAV、Qwen3-ASR INT8 和同一输出设备。四档均识别到末句「关掉以后重启一次就行」并播放回复。每档只有一次样本，前半句在切轮时丢失，因此这项实测只用来验证链路和计时口径。

| 变体 | 用户语音结束到预计 DAC 首帧 | 提交到预计 DAC 首帧 | 原始日志 |
|---|---:|---:|---|
| A | 3,666 ms | 3,519 ms | [A](../logs/voice-20261210-171739-394307.log) |
| B | 3,590 ms | 3,443 ms | [B](../logs/voice-20261210-171817-531757.log) |
| C | 3,393 ms | 3,247 ms | [C](../logs/voice-20261210-171855-529122.log) |
| D | 3,932 ms | 3,785 ms | [D](../logs/voice-20261210-171932-677985.log) |

### 失败案例与后续验证

- `v06` 的 C 回复接住了准备被忽略的细节，但随后让用户在「话题被盖过」和「别人根本没在听」之间选，仍然有引导式追问。类似场景应由人工评定是否需要留白。
- `v16` 的 B 回复误称 48 kHz 降到 16 kHz 时「四千赫兹以上产生混叠」。这里的目标奈奎斯特频率是 8 kHz，实际应先做合适的抗混叠低通。改善语气和辨别事实错误需要分别评分。
- `v21` 的 C 回复把 `SHOW FULL PROCESSLIST` 和 `pg_stat_activity` 写进了口播。未加 Markdown 的命令可能通过现有过滤。下一轮可以只对明显的命令行和代码记号补规则，并单测技术名词仍能自然朗读。
- `v33` 中，原 OpenCode 会话和新策略都能记得前八轮的称呼。改善的可观察重点是中断后知道哪一句已经播放，而不是给普通长会话增加一个未经验证的记忆能力。

上线判断优先看真实盲听和打断后的接续表现。小样中 B 对首块 PCM 的影响较小，C 在打断上下文有可验证的结构改进。D 的开口明显更慢，宜保持为实验对照。后续先修高频失败的口播规则，再用另一批没在示例中出现过的话题复测。人工量表尚未收分。
