# ASR 本机对比

## 20 条录音：相同输入的 CPU 对照

Windows 本机，sherpa-onnx 2.0.4。同一批 20 条完整录音，统一转成单声道 16 kHz PCM16，绕过应用的 VAD。延迟是预热后、整条音频已在内存中，从提交到最终文本的时间，**不含停顿判定、录音、LLM 和 TTS**。

| 模型 / 运行方式 | 字符错误率（CER，越低越好） | 关键词命中 | 最终文本 P50 / P95 | 平均 RTF | 进程峰值 RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zipformer / CPU 混合 INT8 | 16.6%（50/301） | 15/22 | 225 / 315 ms | 0.032 | 173 MiB |
| SenseVoiceSmall / CPU INT8 ONNX | 4.0%（12/301） | 19/22 | 264 / 394 ms | 0.040 | 399 MiB |
| Qwen3-ASR 0.6B / CPU INT8 ONNX | 2.7%（8/301） | 20/22 | 1,505 / 1,909 ms | 0.213 | 1,805 MiB |

RTF 是处理耗时除以音频时长。参考文字来自朗读提示，未逐字复听校对；CER 归一了大小写、标点和空格，数字写法差异可能仍被计为错误。样本以中文指令为主，不能代表通用中英混识别水平。Zipformer 另有部分转写，本批首次产出部分文本时累计读入的音频长度中位数为 1.7 秒，不是上表里的计算耗时。

**选型：** SenseVoiceSmall INT8 保留为默认。它比 Zipformer 多约 39 ms 的终稿中位数，但在这批样本上错得明显更少。Qwen3-ASR INT8 适合优先看识别效果时试用；本批少 4 个字符错误，但终稿中位数多约 1.24 秒。

## 10 秒中英混合录音：热词与精度小样

用同一段包含 `WebRTC VAD` 和 `SenseVoice` 的完整录音，直接送入识别器，不经 VAD。下表为单条录音的预热后实验，不与上面的 20 条统计合并，也不作为准确率排名。

| 模型 / 运行方式 | 本机识别耗时（约） | 观察 |
| --- | ---: | --- |
| SenseVoiceSmall CPU INT8 / FP32 | 0.34 / 0.46 秒 | 两种精度都识别错了英文术语；这条样本上，FP32 没修好问题。 |
| Qwen3-ASR 0.6B CPU INT8 / FP32 | 1.75 / 2.66 秒 | 在同一轮使用两个测试热词时，两种精度都识别正确；无热词时都没正确识别 SenseVoice。 |
| Fun-ASR-Nano-2512 GPU BF16 / CPU FP32（4 线程） | 1.0–1.2 / 3.5–3.8 秒 | GPU 测试中，无热词出现术语拼写偏差；提供两个热词后识别正确。 |

GPU 为 RTX 4060 8 GB。热词事先包含了待识别的两个术语，说明它能帮助已知词，**不能推断没提供热词的中英混说也有同样效果**。延迟不含录音和应用层断句。只收到后半句的问题需要另测实时断句，不能靠这组绕过 VAD 的结果判断。

## 复测 20 条对照

先完成 [Windows 安装](../README.md#从零安装windows)，在项目根目录使用 PowerShell。把对应权重解压到 `models/` 下，目录名与 [脚本的 MODELS](asr_compare.py) 一致：

- `sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16`
- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09`
- `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`

录音脚本会显示提示；每条按 Enter 才开始录。第一组里 `mixed` 可跳过（不纳入这 20 条），其余 5 条和第二组 15 条都需录完。

```powershell
$py = '.\.venv-voice\Scripts\python.exe'
& $py -m pip install psutil nvidia-ml-py
$base = 'benchmarks/results/asr-repro'
& $py -m benchmarks.audio_capture --set audit --output "$base/phase1"
& $py -m benchmarks.audio_capture --set asr --output "$base/phase2"
& $py -m benchmarks.asr_compare --run "$base/phase2" --prepare-from "$base/phase1"
foreach ($model in @('zipformer', 'sensevoice', 'qwen-onnx')) {
    & $py -m benchmarks.asr_compare --run "$base/phase2" --model $model
}
& $py -m benchmarks.asr_compare --run "$base/phase2" --summary --qwen-engine qwen-onnx
```

汇总写到 `benchmarks/results/asr-repro/phase2/summary.md`。原始录音和逐条结果留在本地，默认不进入 Git。
