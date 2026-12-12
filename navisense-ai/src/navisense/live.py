"""Live hands-free webcam + microphone assistant for NaviSense AI."""

from __future__ import annotations

import argparse
import io
import queue
import threading
import time
import wave
from collections import deque
from typing import Optional

import av
import cv2
import numpy as np
import sounddevice as sd

from navisense.agent.graph import build_navisense_graph
from navisense.config import Settings, get_settings


def pcm_float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode mono float32 PCM samples [-1, 1] into in-memory 16-bit WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    int16_samples = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_samples.tobytes())
    return buf.getvalue()


def decode_mp3_to_pcm(mp3_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode MP3 bytes in memory via PyAV into float32 numpy array (frames, channels)."""
    if not mp3_bytes:
        return np.zeros((0, 1), dtype=np.float32), 24000

    container = av.open(io.BytesIO(mp3_bytes), format="mp3")
    stream = next(s for s in container.streams if s.type == "audio")
    sample_rate = int(stream.rate or 24000)
    chunks: list[np.ndarray] = []

    resampler = av.AudioResampler(format="flt", layout=stream.layout.name, rate=sample_rate)
    for packet in container.demux(stream):
        for frame in packet.decode():
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                # Planar float32 -> shape (channels, samples) -> transpose to (samples, channels)
                if arr.ndim == 2:
                    arr = arr.T
                else:
                    arr = arr.reshape(-1, 1)
                chunks.append(arr.astype(np.float32))

    if not chunks:
        return np.zeros((0, 1), dtype=np.float32), sample_rate
    return np.concatenate(chunks, axis=0), sample_rate


def play_mp3_bytes(mp3_bytes: bytes) -> None:
    """Play MP3 audio bytes directly through the system speakers."""
    samples, sample_rate = decode_mp3_to_pcm(mp3_bytes)
    if samples.size == 0:
        return
    sd.play(samples, samplerate=sample_rate, blocking=True)


def _beep(freq: int = 880, duration_ms: int = 110) -> None:
    """Optional subtle audio cue on Windows so blind users know state transitions."""
    try:
        import winsound

        winsound.Beep(freq, duration_ms)
    except Exception:
        pass


class VoiceActivityRecorder:
    """Continuously listens to the microphone and emits complete spoken utterances."""

    def __init__(
        self,
        sample_rate: int = 16000,
        block_duration_s: float = 0.08,
        silence_timeout_s: float = 1.1,
        max_utterance_s: float = 12.0,
        min_speech_s: float = 0.35,
    ):
        self.sample_rate = sample_rate
        self.block_size = int(sample_rate * block_duration_s)
        self.silence_timeout_s = silence_timeout_s
        self.max_utterance_s = max_utterance_s
        self.min_speech_s = min_speech_s

        self.utterances: queue.Queue[np.ndarray] = queue.Queue()
        self.paused = threading.Event()
        self.is_recording = threading.Event()

        self._pre_roll: deque[np.ndarray] = deque(maxlen=5)
        self._active_chunks: list[np.ndarray] = []
        self._speech_start_ts: float = 0.0
        self._last_voice_ts: float = 0.0
        self._threshold: float = 0.018
        self._calibration_rms: list[float] = []
        self._calibrated: bool = False
        self._stream: Optional[sd.InputStream] = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if self.paused.is_set():
            self._active_chunks.clear()
            self.is_recording.clear()
            return

        mono = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(mono * mono)))

        if not self._calibrated:
            self._calibration_rms.append(rms)
            if len(self._calibration_rms) >= 8:
                ambient = float(np.median(self._calibration_rms))
                self._threshold = max(0.015, min(0.08, ambient * 2.8))
                self._calibrated = True
            return

        now = time.monotonic()
        if not self.is_recording.is_set():
            self._pre_roll.append(mono)
            if rms >= self._threshold:
                self.is_recording.set()
                self._active_chunks = list(self._pre_roll)
                self._speech_start_ts = now
                self._last_voice_ts = now
        else:
            self._active_chunks.append(mono)
            if rms >= self._threshold:
                self._last_voice_ts = now

            utterance_len = now - self._speech_start_ts
            silence_len = now - self._last_voice_ts
            if silence_len >= self.silence_timeout_s or utterance_len >= self.max_utterance_s:
                full_audio = np.concatenate(self._active_chunks, axis=0)
                self._active_chunks.clear()
                self.is_recording.clear()
                if (len(full_audio) / self.sample_rate) >= self.min_speech_s:
                    self.utterances.put(full_audio)

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


def _encode_frame_jpeg(frame_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode camera frame as JPEG.")
    return buf.tobytes()


def run_live_assistant(
    camera_index: int = 0,
    language_hint: Optional[str] = None,
    use_vlm: bool = True,
    show_window: bool = True,
    settings: Optional[Settings] = None,
) -> None:
    """Run continuous live webcam + hands-free voice loop."""
    cfg = settings or get_settings()
    print("[NaviSense Live] Loading LangGraph agent, YOLO, and Whisper...")
    graph = build_navisense_graph(settings=cfg)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. Check webcam connection/permissions."
        )

    recorder = VoiceActivityRecorder()
    recorder.start()
    print("[NaviSense Live] Ready! Speak your question naturally (press 'q' in camera window to quit).")
    _beep(880, 120)

    history: list[dict[str, str]] = []
    status_lock = threading.Lock()
    status_text = "READY - Speak your question"
    last_answer = ""
    busy = threading.Event()
    latest_frame_lock = threading.Lock()
    latest_frame: Optional[np.ndarray] = None

    def _process_utterance(audio_samples: np.ndarray, frame_bgr: np.ndarray) -> None:
        nonlocal history, status_text, last_answer
        try:
            recorder.paused.set()
            with status_lock:
                status_text = "ANALYZING..."
            _beep(660, 80)

            wav_bytes = pcm_float32_to_wav_bytes(audio_samples, sample_rate=recorder.sample_rate)
            img_bytes = _encode_frame_jpeg(frame_bgr)

            result = graph.invoke(
                {
                    "image_bytes": img_bytes,
                    "audio_bytes": wav_bytes,
                    "audio_suffix": ".wav",
                    "user_text": "",
                    "language_hint": language_hint,
                    "enable_tts": True,
                    "use_vlm_when_needed": use_vlm,
                    "history": history,
                }
            )
            history = result.get("history", history)
            question = result.get("user_text", "").strip()
            answer = result.get("final_response", "").strip()
            last_answer = answer

            print(f"\n[User] {question or '(unrecognized)'}")
            print(f"[NaviSense] {answer}")
            if result.get("errors"):
                print(f"[Warnings] {result['errors']}")

            out_mp3 = result.get("output_audio_bytes")
            if out_mp3:
                with status_lock:
                    status_text = "SPEAKING..."
                play_mp3_bytes(out_mp3)
        except Exception as exc:
            print(f"[NaviSense Live Error] {exc}")
        finally:
            with status_lock:
                status_text = "READY - Speak your question"
            busy.clear()
            recorder.paused.clear()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.03)
                continue

            with latest_frame_lock:
                latest_frame = frame.copy()

            if not busy.is_set():
                try:
                    utterance = recorder.utterances.get_nowait()
                    busy.set()
                    with latest_frame_lock:
                        snapshot = latest_frame.copy()
                    threading.Thread(
                        target=_process_utterance,
                        args=(utterance, snapshot),
                        daemon=True,
                    ).start()
                except queue.Empty:
                    pass

            if show_window:
                display_frame = frame.copy()
                with status_lock:
                    banner = "LISTENING..." if recorder.is_recording.is_set() and not busy.is_set() else status_text
                color = (0, 180, 255) if "LISTENING" in banner else (0, 220, 120)
                if "ANALYZING" in banner or "SPEAKING" in banner:
                    color = (255, 165, 0)

                cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 42), (20, 20, 20), -1)
                cv2.putText(
                    display_frame,
                    f"NaviSense AI | {banner} | [Q] Quit",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("NaviSense AI - Live Camera", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
        cap.release()
        if show_window:
            cv2.destroyAllWindows()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="navisense-live",
        description="NaviSense AI Live Hands-Free Camera + Voice Assistant",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument("--lang", choices=["ar", "en"], default=None, help="Optional language hint.")
    parser.add_argument("--no-vlm", action="store_true", help="Disable Gemini VLM scene inspection.")
    parser.add_argument("--no-window", action="store_true", help="Run without OpenCV preview window.")
    args = parser.parse_args(argv)

    run_live_assistant(
        camera_index=args.camera,
        language_hint=args.lang,
        use_vlm=not args.no_vlm,
        show_window=not args.no_window,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
