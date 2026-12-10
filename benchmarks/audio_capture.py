"""Record guided microphone samples with the existing PCM capture path."""

import argparse
import json
import sys
import wave
from pathlib import Path

from voice_core.audio_device import capture_frames, sounddevice_module
from voice_core.protocol import AudioFormat


FORMAT = AudioFormat(48_000)
PROMPTS = (
    ("backup", "请用三步讲讲怎么备份电脑文件。", "正常音量", 6),
    ("contrast", "请把备注文件一起备份到移动硬盘。", "正常音量，清楚区分备注和备份", 6),
    ("quiet", "这个文件先别删，先留个备份。", "开头轻一点，后半句用正常音量", 7),
    ("pause", "我想备份这些照片，然后把它们复制到移动硬盘。", "在「照片」之后停约一秒再说下半句", 9),
    ("mixed", "把 Python 3.12 的配置备份到 C 盘。", "按你平时的方式读数字和英文字母", 7),
    ("ending", "迁移完成后别忘了核对最后一个文件。", "正常说完，尾字读清楚", 6),
)
ASR_PROMPTS = (
    ("asr-01", "请把电脑里的照片备份到移动硬盘。", "正常音量", 7),
    ("asr-02", "请给这个文件加一条备注，然后关闭窗口。", "正常音量", 7),
    ("asr-03", "先保存备注，再把整个文件夹备份一下。", "正常音量", 7),
    ("asr-04", "暂停同步，过十分钟再继续。", "正常音量", 6),
    ("asr-05", "不要覆盖已经存在的备份。", "正常音量", 6),
    ("asr-06", "把下载目录里的视频移到另一个磁盘。", "正常音量", 7),
    ("asr-07", "打开设置，检查麦克风的输入音量。", "正常音量", 7),
    ("asr-08", "先别删那份报告，我还要核对一下。", "用稍轻的音量", 7),
    ("asr-09", "只讲第一步，后面两步先不用讲。", "用平时说话的语速", 7),
    ("asr-10", "刚才的意思是先复制文件，再检查能不能打开。", "逗号处稍微停顿", 9),
    ("asr-11", "请把采样率设为四万八千赫兹。", "正常音量", 7),
    ("asr-12", "把文件复制到 C 盘，剩余空间是八个 GB。", "自然读出英文字母", 8),
    ("asr-13", "用 Python 3.12 打开这个脚本。", "自然读出英文和版本号", 8),
    ("asr-14", "明天下午两点半，提醒我备份工作文件。", "正常音量", 8),
    ("asr-15", "请在备份完成之后，检查最后一个文件。", "逗号处稍微停顿", 8),
)


def _write_recording(path: Path, pcm: bytes) -> None:
    with path.open("xb") as file, wave.open(file, "wb") as wav:
        wav.setnchannels(FORMAT.channels)
        wav.setsampwidth(2)
        wav.setframerate(FORMAT.sample_rate)
        wav.writeframes(pcm)


def record(output: Path, device: int | None, prompts=PROMPTS) -> None:
    raw = output / "original"
    raw.mkdir(parents=True, exist_ok=True)
    sounddevice = sounddevice_module()
    selected = sounddevice.query_devices(device, "input")
    manifest = output / "recordings.jsonl"
    setup = {"sample_rate": FORMAT.sample_rate, "device": selected["name"], "device_index": selected["index"]}
    (output / "capture_setup.json").write_text(json.dumps(setup, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"麦克风：{selected['name']}。录音保存在 {output.resolve()}。", flush=True)
    print("每条在显示「开始」后只读【请读】那一行，说完保持安静，等到「已保存」。", flush=True)
    for index, (sample, reference, instruction, seconds) in enumerate(prompts, start=1):
        path = raw / f"{sample}.wav"
        if path.exists():
            print(f"跳过已保存的录音 {path.name}", flush=True)
            continue
        while True:
            print(f"\n{index}/{len(prompts)}　读法：{instruction}", flush=True)
            print(f"【请读】{reference}", flush=True)
            if input("按 Enter 开始录音，输入 s 跳过：").strip().lower() == "s":
                break
            print(f"开始。请说话（录制 {seconds} 秒）。", flush=True)
            try:
                blocks = list(capture_frames(FORMAT, FORMAT.sample_rate * seconds, device=device))
            except BufferError as exc:
                print(f"录音出现缺口，请重试这一条。{exc}", flush=True)
                continue

            pcm = b"".join(block.pcm for block in blocks)
            frames = len(pcm) // FORMAT.bytes_per_frame
            if frames != seconds * FORMAT.sample_rate:
                print("收到的采样数不完整，请重试这一条。", flush=True)
                continue
            _write_recording(path, pcm)
            entry = {"id": sample, "file": path.relative_to(output).as_posix(), "reference": reference,
                     "instruction": instruction, "sample_rate": FORMAT.sample_rate, "channels": FORMAT.channels,
                     "frames": frames, "blocks": len(blocks), "device": selected["name"], "device_index": selected["index"]}
            with manifest.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"已保存 {path.name}。", flush=True)
            break
    print("录音采样结束。", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--set", choices=("audit", "asr"), default="audit")
    args = parser.parse_args()
    try:
        record(args.output, args.device, ASR_PROMPTS if args.set == "asr" else PROMPTS)
    except (KeyboardInterrupt, EOFError):
        print("录音结束，已完成的样本已保存。", flush=True)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"采样失败：{exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
