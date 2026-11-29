import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
import torch
import whisper
from pydub import AudioSegment

from core.transcript import SCHEMA_VERSION, Segment, Transcript, Word
from utils.audio_processor import chunk_audio, prepare_audio


# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (with a 5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25


SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

# Transcripts are cached here as JSON so a lecture is only transcribed once.
TRANSCRIPT_CACHE_DIR = Path("transcripts")


class TranscriptionError(RuntimeError):
    """Raised when audio cannot be transcribed, with a message saying why."""


@dataclass(frozen=True)
class WhisperConfig:
    """Whisper settings. Read from the environment (.env) at call time."""

    model_name: str = "small"
    language: str | None = "en"  # None = auto-detect
    device: str = "cpu"
    fp16: bool = False
    initial_prompt: str | None = None  # domain terms to steer spelling
    condition_on_previous_text: bool = False  # False avoids repetition loops
    hallucination_silence_threshold: float | None = 2.0  # seconds

    @classmethod
    def from_env(cls) -> "WhisperConfig":
        device = os.getenv("WHISPER_DEVICE", "").strip().lower()
        if not device:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            raise TranscriptionError(
                f"WHISPER_DEVICE={device} but CUDA is not available. The installed "
                f"torch is '{torch.__version__}'; install a CUDA build of torch or "
                "set WHISPER_DEVICE=cpu."
            )

        fp16_env = os.getenv("WHISPER_FP16", "").strip().lower()
        if fp16_env:
            fp16 = fp16_env in {"1", "true", "yes"}
        else:
            # GTX 16xx cards have no tensor cores: fp16 was measured ~2x slower
            # than fp32 on a GTX 1650 (same output), so keep fp32 there.
            fp16 = device.startswith("cuda") and "GTX 16" not in torch.cuda.get_device_name()

        language = os.getenv("WHISPER_LANGUAGE", "en").strip().lower()

        return cls(
            model_name=os.getenv("WHISPER_MODEL", "").strip() or "small",
            language=None if language in {"", "auto"} else language,
            device=device,
            fp16=fp16,
            initial_prompt=os.getenv("WHISPER_INITIAL_PROMPT", "").strip() or None,
        )


_model = None
_model_key: tuple[str, str] | None = None


def load_model(config: WhisperConfig | None = None):
    """Load (once) and return the Whisper model for the configured name/device."""
    global _model, _model_key

    config = config or WhisperConfig.from_env()
    key = (config.model_name, config.device)

    if _model is None or _model_key != key:
        print(f"Loading Whisper model: {config.model_name} on {config.device} ...")
        try:
            _model = whisper.load_model(config.model_name, device=config.device)
        except torch.cuda.OutOfMemoryError as e:
            raise TranscriptionError(
                f"Not enough GPU memory for Whisper '{config.model_name}'. "
                "Use a smaller WHISPER_MODEL or set WHISPER_DEVICE=cpu."
            ) from e
        except Exception as e:
            raise TranscriptionError(
                f"Could not load Whisper model '{config.model_name}': {e}"
            ) from e
        _model_key = key
        print("Whisper model loaded.")
    return _model


def _to_segment(index: int, raw: dict) -> Segment:
    words = [
        Word(
            text=w["word"].strip(),
            start=round(float(w["start"]), 3),
            end=round(float(w["end"]), 3),
            probability=w.get("probability"),
        )
        for w in raw.get("words", [])
        if w.get("word", "").strip()
    ]
    return Segment(
        id=index,
        text=raw["text"].strip(),
        start=round(float(raw["start"]), 3),
        end=round(float(raw["end"]), 3),
        words=words,
        avg_logprob=raw.get("avg_logprob"),
        no_speech_prob=raw.get("no_speech_prob"),
    )


def transcribe_file_whisper(audio_path: str, config: WhisperConfig | None = None) -> Transcript:
    """Transcribe a whole audio file with Whisper, keeping segment and word timestamps.

    The whole file is passed in one go (Whisper windows it internally), so all
    timestamps are already absolute, measured from the start of the file.
    """
    config = config or WhisperConfig.from_env()

    if not os.path.exists(audio_path):
        raise TranscriptionError(f"Audio file not found: {audio_path}")

    model = load_model(config)

    try:
        audio = whisper.load_audio(audio_path)
    except Exception as e:
        raise TranscriptionError(f"ffmpeg could not decode '{audio_path}': {e}") from e

    duration = len(audio) / whisper.audio.SAMPLE_RATE
    print(
        f"Whisper '{config.model_name}' on {config.device} (fp16={config.fp16}), "
        f"{duration / 60:.1f} min of audio ..."
    )

    try:
        result = model.transcribe(
            audio,
            task="transcribe",
            language=config.language,
            word_timestamps=True,
            condition_on_previous_text=config.condition_on_previous_text,
            initial_prompt=config.initial_prompt,
            hallucination_silence_threshold=config.hallucination_silence_threshold,
            fp16=config.fp16,
            verbose=False,  # progress bar only
        )
    except torch.cuda.OutOfMemoryError as e:
        raise TranscriptionError(
            "GPU ran out of memory during transcription. Use a smaller "
            "WHISPER_MODEL or set WHISPER_DEVICE=cpu."
        ) from e

    raw_segments = [s for s in result.get("segments", []) if s.get("text", "").strip()]
    if not raw_segments:
        raise TranscriptionError(
            f"Whisper returned no speech for '{audio_path}'. If running on GPU "
            "with fp16, try WHISPER_FP16=false."
        )

    return Transcript(
        source=audio_path,
        engine="whisper",
        model=config.model_name,
        language=result.get("language") or config.language or "unknown",
        timing="word",
        duration=round(duration, 3),
        segments=[_to_segment(i, s) for i, s in enumerate(raw_segments)],
    )


def transcribe_chunk_whisper(chunk_path: str) -> str:
    return transcribe_file_whisper(chunk_path).text


def _send_to_sarvam(piece_path: str) -> str:
    """Send one ≤30s WAV file to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": SARVAM_API_KEY}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\n❌ Sarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def _sarvam_pieces(chunk_path: str) -> list[tuple[float, float, str]]:
    """
    Sarvam sync API only accepts ≤30s audio. Split this chunk into 25-second
    pieces, send each separately, and return (start_s, end_s, text) per piece,
    with times relative to the start of the chunk.
    """
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    pieces: list[tuple[float, float, str]] = []
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
            text = _send_to_sarvam(piece_path).strip()
            pieces.append((start / 1000, (start + len(piece)) / 1000, text))
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return pieces


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    return " ".join(text for _, _, text in _sarvam_pieces(chunk_path) if text).strip()


def transcribe_file_sarvam(wav_path: str) -> Transcript:
    """Transcribe + translate a whole WAV with Sarvam.

    Timing is coarse: one segment per 25s piece, with no word timestamps.
    """
    chunks = chunk_audio(wav_path)
    segments: list[Segment] = []
    offset = 0.0

    try:
        for i, chunk in enumerate(chunks):
            print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
            pieces = _sarvam_pieces(chunk)
            for start, end, text in pieces:
                if text:
                    segments.append(
                        Segment(id=len(segments), text=text,
                                start=round(offset + start, 3), end=round(offset + end, 3))
                    )
            if pieces:
                offset += pieces[-1][1]
    finally:
        for chunk in chunks:
            if os.path.exists(chunk):
                os.remove(chunk)

    if not segments:
        raise TranscriptionError(f"Sarvam returned no speech for '{wav_path}'.")

    return Transcript(
        source=wav_path,
        engine="sarvam",
        model=SARVAM_MODEL,
        language="en",  # speech-to-text-translate outputs English
        timing="coarse",
        duration=round(offset, 3),
        segments=segments,
    )


def _cache_path(source: str, language: str, config: WhisperConfig) -> Path:
    """Cache file for this source + the settings that affect the transcript text."""
    if source.startswith(("http://", "https://")):
        source_id = source
    else:
        path = Path(source)
        if not path.exists():
            raise TranscriptionError(f"Local file not found: {source}")
        stat = path.stat()
        source_id = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"

    if language.lower() == "hinglish":
        engine, settings = "sarvam", {"model": SARVAM_MODEL}
    else:
        engine = "whisper"
        settings = asdict(config)
        settings.pop("device")
        settings.pop("fp16")

    key_material = json.dumps(
        {"source": source_id, "engine": engine, "settings": settings, "schema": SCHEMA_VERSION},
        sort_keys=True,
    )
    key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
    return TRANSCRIPT_CACHE_DIR / f"{engine}_{key}.json"


def transcribe_source(source: str, language: str = "english", use_cache: bool = True) -> Transcript:
    """YouTube URL or local file -> timestamped Transcript (cached as JSON).

    - english  → Whisper on the whole file (word + segment timestamps)
    - hinglish → Sarvam on 25s pieces (coarse timestamps, translated to English)
    """
    config = WhisperConfig.from_env()
    cache_path = _cache_path(source, language, config)

    if use_cache and cache_path.exists():
        try:
            transcript = Transcript.load(cache_path)
            print(f"Loaded cached transcript: {cache_path}")
            return transcript
        except (ValueError, OSError) as e:
            print(f"Ignoring unreadable transcript cache {cache_path}: {e}")

    wav_path = prepare_audio(source)

    if language.lower() == "hinglish":
        print("Using Sarvam AI for transcription.")
        transcript = transcribe_file_sarvam(wav_path)
    else:
        print("Using Whisper for transcription.")
        transcript = transcribe_file_whisper(wav_path, config)

    transcript = transcript.model_copy(update={"source": source})

    try:
        transcript.save(cache_path)
        print(f"Saved transcript: {cache_path}")
    except OSError as e:
        print(f"Warning: could not save transcript cache {cache_path}: {e}")

    print("Transcription complete.")
    return transcript


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english  → Whisper (local model)
    - hinglish → Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:

    full_transcript = ""

    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language=language)

        full_transcript += text + " "

    print("Transcription complete.")

    return full_transcript.strip()
