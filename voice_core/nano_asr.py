"""Experimental local CUDA Fun-ASR-Nano, isolated from the TTS dependencies."""
import base64
from contextlib import redirect_stdout
from functools import partial
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock, Timer
from time import perf_counter

_LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


class NanoASR:
    def __init__(self, directory: Path, input_rate: int, hotwords=()) -> None:
        deps = ROOT / ".bench-venvs" / "funasr-nano-deps"
        if not (deps / "transformers" / "models" / "fun_asr_nano").is_dir():
            raise RuntimeError("Fun-ASR-Nano test environment is missing.")
        if not (directory / "model.safetensors").is_file():
            raise RuntimeError(f"Fun-ASR-Nano checkpoint is missing: {directory}")
        self._pcm = bytearray()
        self._lock = Lock()
        env = {key: value for key, value in os.environ.items() if key.upper() in {
            "PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "TEMP", "TMP",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA", "CUDA_PATH", "CUDA_VISIBLE_DEVICES",
        }}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        self._worker = subprocess.Popen(
            [sys.executable, "-E", "-s", "-B", "-X", "utf8", "-u", "-m", "voice_core.nano_asr",
             str(deps), str(directory.resolve()), str(input_rate), json.dumps(list(hotwords))],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        timer = Timer(120, self._kill)
        timer.daemon = True
        timer.start()
        try:
            message = self._receive()
            if not message.get("ready"):
                raise RuntimeError("Fun-ASR-Nano did not start.")
        except BaseException:
            self.close()
            raise
        finally:
            timer.cancel()

    def _receive(self):
        line = self._worker.stdout.readline()
        if not line:
            raise RuntimeError("Fun-ASR-Nano worker stopped. See the voice window for details.")
        row = json.loads(line)
        if "error" in row:
            raise RuntimeError(f"Fun-ASR-Nano: {row['error']}")
        return row

    def start(self):
        self._pcm.clear()

    def accept(self, pcm: bytes):
        self._pcm.extend(pcm)
        return ""

    def finish(self):
        return self.finish_job()()

    def finish_job(self):
        pcm, self._pcm = self._pcm, bytearray()
        return partial(self._decode, pcm)

    def _decode(self, pcm):
        if not pcm:
            return ""
        with self._lock:
            timer = Timer(60, self._kill)
            timer.daemon = True
            timer.start()
            try:
                self._worker.stdin.write(base64.b64encode(pcm).decode("ascii") + "\n")
                self._worker.stdin.flush()
                result = self._receive()
            finally:
                timer.cancel()
        _LOG.info("nano_asr elapsed_ms=%d audio_ms=%d cuda_reserved_mib=%d",
                  result["ms"], result["audio_ms"], result["cuda_reserved_mib"])
        return result["text"]

    def _kill(self):
        try:
            if self._worker.poll() is None:
                self._worker.kill()
        except OSError:
            pass

    def close(self):
        self._kill()
        self._worker.wait(timeout=5)
        self._worker.stdin.close()
        self._worker.stdout.close()


def _worker(deps, directory, rate, hotwords):
    transport = sys.stdout

    def send(row):
        print(json.dumps(row, ensure_ascii=True), file=transport, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            sys.path.insert(0, deps)
            import numpy as np
            import soxr
            import torch
            import torchaudio
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("This test profile requires a BF16-capable CUDA GPU.")
            torch.set_num_threads(2)
            dtype = torch.bfloat16
            processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                directory, local_files_only=True, trust_remote_code=False, dtype=dtype,
            ).to("cuda").eval()

            def decode(samples, max_tokens):
                inputs = processor.apply_transcription_request(
                    audio=samples, keywords=hotwords, processor_kwargs={
                        "return_tensors": "pt", "audio_kwargs": {"sampling_rate": 16000},
                    },
                ).to("cuda", dtype=dtype)
                with torch.inference_mode():
                    tokens = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
                return processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()

            decode(np.zeros(16000, dtype=np.float32), 2)
            torch.cuda.synchronize()
            send({"ready": True})
        except Exception as exc:
            send({"error": str(exc)})
            return 1

        for line in sys.stdin:
            try:
                started = perf_counter()
                samples = np.frombuffer(base64.b64decode(line.strip(), validate=True), dtype="<i2").astype(np.float32) / 32768
                if rate != 16000:
                    samples = soxr.resample(samples, rate, 16000)
                result = decode(samples, 128)
                torch.cuda.synchronize()
                send({"text": result, "ms": round((perf_counter() - started) * 1000),
                      "audio_ms": round(len(samples) / 16),
                      "cuda_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576)})
            except Exception as exc:
                send({"error": str(exc)})
        return 0


if __name__ == "__main__":
    raise SystemExit(_worker(sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])))
