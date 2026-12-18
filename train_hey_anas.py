#!/usr/bin/env python3
"""End-to-end training pipeline for the 'Hey Anas' openWakeWord model."""

from __future__ import annotations

import argparse
import io
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as spsignal
import yaml
from tqdm import tqdm

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("train_hey_anas")

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 2.0
OVERLAP_RATIO = 0.5
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)  # 32000 samples (2s)
STEP_SAMPLES = int(SEGMENT_SAMPLES * (1.0 - OVERLAP_RATIO))  # 16000 samples (50% overlap)
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".wma", ".webm"}
VALIDATION_FEATURES_URL = (
    "https://huggingface.co/datasets/davidscripka/openwakeword_features/"
    "resolve/main/validation_set_features.npy"
)


def find_audio_files(folder: Path) -> list[Path]:
    """Return sorted audio files under ``folder`` matching supported extensions."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def convert_to_16k_mono_wav(src_path: Path, dst_path: Path) -> bool:
    """Convert any audio file to 16 kHz, mono, 16-bit PCM WAV using ffmpeg."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-sample_fmt",
        "s16",
        "-c:a",
        "pcm_s16le",
        str(dst_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning("ffmpeg failed on %s: %s", src_path, result.stderr.strip())
        return False
    return dst_path.exists() and dst_path.stat().st_size > 44


def slice_wav_segments(
    wav_path: Path,
    output_dir: Path,
    prefix: str,
    min_non_silent_peak: int = 300,
    min_rms: float = 200.0,
) -> list[Path]:
    """Slice a 16 kHz mono WAV into 2-second segments with 50% overlap."""
    try:
        sr, audio = wavfile.read(str(wav_path))
    except Exception as exc:
        logger.warning("Failed to read WAV %s: %s", wav_path, exc)
        return []

    if sr != SAMPLE_RATE:
        logger.warning("Unexpected sample rate %d in %s; skipping", sr, wav_path)
        return []

    if audio.ndim > 1:
        audio = audio[:, 0]
    audio = np.asarray(audio, dtype=np.int16)

    if len(audio) < int(0.25 * SAMPLE_RATE):
        logger.debug("Skipping very short clip (<0.25s): %s", wav_path)
        return []

    segments: list[np.ndarray] = []
    if len(audio) < SEGMENT_SAMPLES:
        # Center-pad shorter utterances so single-word recordings are preserved.
        padded = np.zeros(SEGMENT_SAMPLES, dtype=np.int16)
        offset = (SEGMENT_SAMPLES - len(audio)) // 2
        padded[offset:offset + len(audio)] = audio
        segments.append(padded)
    else:
        last_start = 0
        for start in range(0, len(audio) - SEGMENT_SAMPLES + 1, STEP_SAMPLES):
            segments.append(audio[start:start + SEGMENT_SAMPLES])
            last_start = start

        # Keep trailing speech if at least 0.5s remains after the last full window.
        covered_end = last_start + SEGMENT_SAMPLES
        if len(audio) - covered_end >= int(0.5 * SAMPLE_RATE):
            segments.append(audio[-SEGMENT_SAMPLES:])

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, seg in enumerate(segments):
        rms = float(np.sqrt(np.mean(seg.astype(np.float32) ** 2)))
        if int(np.max(np.abs(seg))) < min_non_silent_peak or rms < min_rms:
            continue
        out_path = output_dir / f"{prefix}_seg{idx:04d}.wav"
        wavfile.write(str(out_path), SAMPLE_RATE, seg)
        saved.append(out_path)
    return saved


def split_utterances_on_silence(
    wav_path: Path,
    output_dir: Path,
    prefix: str,
    min_silence_len_ms: int = 250,
    keep_silence_ms: int = 150,
    min_clip_ms: int = 350,
    max_clip_ms: int = 2500,
) -> list[Path]:
    """Detect silence using pydub and split a long recording into clean 16 kHz mono WAV utterances."""
    from pydub import AudioSegment
    from pydub.silence import split_on_silence

    audio = AudioSegment.from_wav(str(wav_path))
    audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)

    if len(audio) < min_clip_ms:
        return []

    # Adaptive silence threshold between speech and background floor.
    thresh = min(-28.0, max(-45.0, float(audio.dBFS) - 14.0)) if audio.dBFS != float("-inf") else -40.0

    chunks = split_on_silence(
        audio,
        min_silence_len=min_silence_len_ms,
        silence_thresh=thresh,
        keep_silence=keep_silence_ms,
    )

    if not chunks:
        # Fallback to whole clip if it is a single short utterance with no silence gaps.
        chunks = [audio]

    # Re-split any overly long chunk where two utterances had a very brief pause.
    refined_chunks: list[AudioSegment] = []
    for chunk in chunks:
        if len(chunk) <= max_clip_ms:
            refined_chunks.append(chunk)
            continue
        sub_thresh = min(-24.0, max(-40.0, float(chunk.dBFS) - 10.0)) if chunk.dBFS != float("-inf") else thresh
        sub_chunks = split_on_silence(
            chunk,
            min_silence_len=140,
            silence_thresh=sub_thresh,
            keep_silence=120,
        )
        if len(sub_chunks) > 1:
            refined_chunks.extend(sub_chunks)
        else:
            # Cap oversized chunk to 2s overlapping segments so openWakeWord won't truncate mid-word.
            for start_ms in range(0, len(chunk) - 1000, 1000):
                refined_chunks.append(chunk[start_ms:start_ms + 2000])

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, chunk in enumerate(refined_chunks):
        if len(chunk) < min_clip_ms:
            continue
        if chunk.dBFS == float("-inf") or chunk.dBFS < -45.0:
            continue
        chunk = chunk.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
        out_path = output_dir / f"{prefix}_utt{idx:04d}.wav"
        chunk.export(str(out_path), format="wav", parameters=["-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le"])
        saved.append(out_path)
    return saved


def prepare_real_audio(
    raw_dir: Path,
    sliced_dir: Path,
    tmp_wav_dir: Path,
    label: str,
    use_silence_split: bool = False,
) -> list[Path]:
    """Convert raw audio files with ffmpeg and split/slice them into 16 kHz mono WAVs."""
    raw_files = find_audio_files(raw_dir)
    if sliced_dir.exists():
        shutil.rmtree(sliced_dir)
    sliced_dir.mkdir(parents=True, exist_ok=True)

    if tmp_wav_dir.exists():
        shutil.rmtree(tmp_wav_dir)
    tmp_wav_dir.mkdir(parents=True, exist_ok=True)

    if not raw_files:
        logger.warning("No audio files found in %s (%s).", raw_dir, label)
        return []

    all_segments: list[Path] = []
    for idx, src in enumerate(tqdm(raw_files, desc=f"Converting & splitting {label}")):
        converted = tmp_wav_dir / f"{idx:04d}_{src.stem}.wav"
        if not convert_to_16k_mono_wav(src, converted):
            continue
        if use_silence_split:
            segs = split_utterances_on_silence(converted, sliced_dir, prefix=f"{idx:04d}_{src.stem}")
        else:
            segs = slice_wav_segments(converted, sliced_dir, prefix=f"{idx:04d}_{src.stem}")
        all_segments.extend(segs)

    shutil.rmtree(tmp_wav_dir, ignore_errors=True)
    logger.info("Prepared %d clips in %s from %d raw files.", len(all_segments), sliced_dir, len(raw_files))
    return all_segments


def _decode_audio_to_int16(audio_entry: dict) -> tuple[np.ndarray, int]:
    """Decode an undecoded Hugging Face Audio entry to (int16_mono_array, sample_rate)."""
    import soundfile as sf

    raw_bytes = audio_entry.get("bytes")
    raw_path = audio_entry.get("path")
    if raw_bytes is not None:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    elif raw_path and str(raw_path).startswith("hf://"):
        from huggingface_hub import HfFileSystem

        with HfFileSystem().open(str(raw_path), "rb") as hf_file:
            data, sr = sf.read(io.BytesIO(hf_file.read()), dtype="float32", always_2d=False)
    elif raw_path:
        data, sr = sf.read(raw_path, dtype="float32", always_2d=False)
    else:
        raise ValueError("Audio entry contains neither bytes nor path.")

    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if sr != SAMPLE_RATE:
        gcd = np.gcd(sr, SAMPLE_RATE)
        data = spsignal.resample_poly(data, SAMPLE_RATE // gcd, sr // gcd)
        sr = SAMPLE_RATE

    data = np.clip(data, -1.0, 1.0)
    return (data * 32767.0).astype(np.int16), sr


def download_mit_rirs(rir_dir: Path, max_files: int = 271) -> list[Path]:
    """Download MIT environmental impulse responses from Hugging Face."""
    from datasets import Audio, load_dataset

    rir_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(rir_dir.glob("*.wav"))
    if len(existing) >= 50:
        logger.info("Using %d cached MIT RIR files in %s.", len(existing), rir_dir)
        return existing

    logger.info("Downloading davidscripka/MIT_environmental_impulse_responses...")
    ds = load_dataset(
        "davidscripka/MIT_environmental_impulse_responses",
        split="train",
        streaming=True,
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    saved: list[Path] = []
    for idx, row in enumerate(tqdm(ds, total=max_files, desc="Downloading MIT RIRs")):
        if idx >= max_files:
            break
        try:
            pcm, sr = _decode_audio_to_int16(row["audio"])
            out_path = rir_dir / f"rir_{idx:04d}.wav"
            wavfile.write(str(out_path), sr, pcm)
            saved.append(out_path)
        except Exception as exc:
            logger.warning("Skipping RIR sample %d: %s", idx, exc)

    if not saved:
        raise RuntimeError("Failed to download any MIT RIR files.")
    logger.info("Saved %d MIT RIR WAV files to %s.", len(saved), rir_dir)
    return saved


def download_librispeech_background(bg_dir: Path, max_clips: int = 600) -> list[Path]:
    """Download background speech from openslr/librispeech_asr (namespace/name format)."""
    from datasets import Audio, load_dataset

    bg_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(bg_dir.glob("*.wav"))
    if len(existing) >= min(max_clips, 200):
        logger.info("Using %d cached LibriSpeech clips in %s.", len(existing), bg_dir)
        return existing

    logger.info("Downloading openslr/librispeech_asr (clean/train.100, streaming)...")
    ds = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="train.100",
        streaming=True,
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    saved: list[Path] = []
    min_len = SAMPLE_RATE * 3
    max_len = SAMPLE_RATE * 10
    for idx, row in enumerate(tqdm(ds, total=max_clips, desc="Downloading LibriSpeech")):
        if len(saved) >= max_clips:
            break
        try:
            pcm, sr = _decode_audio_to_int16(row["audio"])
            if len(pcm) < min_len:
                continue
            if len(pcm) > max_len:
                pcm = pcm[:max_len]
            out_path = bg_dir / f"librispeech_{idx:05d}.wav"
            wavfile.write(str(out_path), sr, pcm)
            saved.append(out_path)
        except Exception as exc:
            logger.warning("Skipping LibriSpeech sample %d: %s", idx, exc)

    if not saved:
        raise RuntimeError("Failed to download any openslr/librispeech_asr clips.")
    logger.info("Saved %d LibriSpeech WAV files to %s.", len(saved), bg_dir)
    return saved


def ensure_openwakeword_assets(cache_dir: Path) -> Path:
    """Ensure openWakeWord feature/VAD models and validation_set_features.npy exist."""
    import openwakeword
    from openwakeword.utils import download_file

    models_dir = Path(openwakeword.__file__).resolve().parent / "resources" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for item in list(openwakeword.FEATURE_MODELS.values()) + list(openwakeword.VAD_MODELS.values()):
        url = item["download_url"]
        fname = url.split("/")[-1]
        if not (models_dir / fname).exists():
            logger.info("Downloading %s...", fname)
            download_file(url, str(models_dir))
        if fname.endswith(".tflite"):
            onnx_url = url.replace(".tflite", ".onnx")
            onnx_name = onnx_url.split("/")[-1]
            if not (models_dir / onnx_name).exists():
                logger.info("Downloading %s...", onnx_name)
                download_file(onnx_url, str(models_dir))

    cache_dir.mkdir(parents=True, exist_ok=True)
    val_fp_path = cache_dir / "validation_set_features.npy"
    if not val_fp_path.exists() or val_fp_path.stat().st_size < 1_000_000:
        logger.info("Downloading validation_set_features.npy...")
        download_file(VALIDATION_FEATURES_URL, str(cache_dir))

    return val_fp_path


def _make_colored_noise_chunk(rng: np.random.Generator, length: int = SEGMENT_SAMPLES) -> np.ndarray:
    """Generate a diverse synthetic noise or low-level ambient chunk (int16)."""
    white = rng.standard_normal(length).astype(np.float32)
    mode = rng.choice(["silence", "low_hum", "white", "pink", "brown"])
    if mode == "silence":
        return np.zeros(length, dtype=np.int16)
    if mode == "low_hum":
        amp = float(rng.uniform(20.0, 400.0))
        return np.clip(white * amp, -32767, 32767).astype(np.int16)
    if mode == "pink":
        freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
        scale = 1.0 / np.maximum(freqs, 1.0) ** 0.5
        shaped = np.fft.irfft(np.fft.rfft(white) * scale, n=length)
    elif mode == "brown":
        freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
        scale = 1.0 / np.maximum(freqs, 1.0)
        shaped = np.fft.irfft(np.fft.rfft(white) * scale, n=length)
    else:
        shaped = white
    shaped = shaped / (np.max(np.abs(shaped)) + 1e-6)
    gain = float(rng.uniform(0.02, 0.7)) * 32767.0
    return np.clip(shaped * gain, -32767, 32767).astype(np.int16)


def build_librispeech_features(
    bg_wavs: list[Path],
    out_npy: Path,
    max_chunks: int = 5000,
    noise_chunks: int = 1500,
) -> Path:
    """Compute openWakeWord embeddings from LibriSpeech speech + synthetic noise/ambient negatives."""
    if out_npy.exists() and out_npy.stat().st_size > 10_000:
        logger.info("Using cached background features at %s.", out_npy)
        return out_npy

    from openwakeword.utils import AudioFeatures

    rng = np.random.default_rng(42)
    chunks: list[np.ndarray] = []
    for wav_path in bg_wavs:
        try:
            sr, audio = wavfile.read(str(wav_path))
        except Exception:
            continue
        if sr != SAMPLE_RATE:
            continue
        if audio.ndim > 1:
            audio = audio[:, 0]
        audio = np.asarray(audio, dtype=np.int16)
        for start in range(0, len(audio) - SEGMENT_SAMPLES + 1, SEGMENT_SAMPLES):
            seg = audio[start:start + SEGMENT_SAMPLES]
            chunks.append(seg)
            # Also add a noise-mixed/scaled variant so background model sees noisy acoustic conditions.
            if len(chunks) < max_chunks and rng.random() < 0.35:
                noise = _make_colored_noise_chunk(rng)
                snr_scale = float(rng.uniform(0.15, 0.85))
                mixed = np.clip(
                    seg.astype(np.float32) * float(rng.uniform(0.3, 1.0)) + noise.astype(np.float32) * snr_scale,
                    -32767,
                    32767,
                ).astype(np.int16)
                chunks.append(mixed)
            if len(chunks) >= max_chunks:
                break
        if len(chunks) >= max_chunks:
            break

    if not chunks:
        raise RuntimeError("No 2-second chunks extracted from LibriSpeech background audio.")

    for _ in range(noise_chunks):
        chunks.append(_make_colored_noise_chunk(rng))
    rng.shuffle(chunks)

    audio_batch = np.stack(chunks, axis=0)
    ncpu = max(1, (os.cpu_count() or 2) // 2)
    extractor = AudioFeatures(inference_framework="onnx", device="cpu", ncpu=ncpu)
    logger.info("Computing embeddings for %d diverse negative 2s chunks...", len(chunks))
    features = extractor.embed_clips(audio_batch, batch_size=64, ncpu=ncpu).astype(np.float32)

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_npy), features)
    logger.info("Saved LibriSpeech + noise features %s to %s.", features.shape, out_npy)
    return out_npy


def write_hey_anas_config(
    config_path: Path,
    work_dir: Path,
    rir_dir: Path,
    bg_dir: Path,
    val_fp_path: Path,
    bg_features_path: Path,
    piper_dir: Path,
    n_samples: int,
    n_samples_val: int,
    steps: int,
) -> dict:
    """Create hey_anas_config.yaml for openWakeWord training."""
    config = {
        "model_name": "hey_anas",
        "target_phrase": ["hey anas"],
        "custom_negative_phrases": [
            "hey akash",
            "hey anus",
            "hey anna",
            "hey hannah",
            "anas",
        ],
        "n_samples": n_samples,
        "n_samples_val": n_samples_val,
        "tts_batch_size": 50,
        "augmentation_batch_size": 16,
        "piper_sample_generator_path": str(piper_dir.resolve()),
        "output_dir": str(work_dir.resolve()),
        "rir_paths": [str(rir_dir.resolve())],
        "background_paths": [str(bg_dir.resolve())],
        "background_paths_duplication_rate": [1],
        "false_positive_validation_data_path": str(val_fp_path.resolve()),
        "augmentation_rounds": 1,
        "feature_data_files": {
            "librispeech_bg": str(bg_features_path.resolve()),
        },
        "batch_n_per_class": {
            "librispeech_bg": 512,
            "adversarial_negative": 50,
            "positive": 50,
        },
        "model_type": "dnn",
        "layer_size": 32,
        "steps": steps,
        "max_negative_weight": 2000,
        "target_false_positives_per_hour": 0.2,
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    logger.info("Generated openWakeWord config: %s", config_path)
    return config


def _populate_split(
    clips: list[Path],
    dest_dir: Path,
    prefix: str,
    target_min_count: int,
) -> int:
    """Copy (and oversample if needed) WAV clips into a training/test split directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not clips:
        return len(list(dest_dir.glob("*.wav")))

    reps = 1
    if len(clips) < target_min_count:
        reps = min(30, int(np.ceil(target_min_count / len(clips))))

    copied = 0
    for r in range(reps):
        for idx, src in enumerate(clips):
            dst = dest_dir / f"{prefix}_r{r:02d}_{idx:04d}.wav"
            shutil.copy2(src, dst)
            copied += 1
    return copied


def inject_real_clips(
    real_pos: list[Path],
    real_neg: list[Path],
    bg_wavs: list[Path],
    model_work_dir: Path,
    min_batch_size: int = 16,
    seed: int = 42,
) -> None:
    """Split and inject real positive/negative segments into openWakeWord clip folders."""
    rng = random.Random(seed)

    pos_train_dir = model_work_dir / "positive_train"
    pos_test_dir = model_work_dir / "positive_test"
    neg_train_dir = model_work_dir / "negative_train"
    neg_test_dir = model_work_dir / "negative_test"

    if real_pos:
        shuffled = list(real_pos)
        rng.shuffle(shuffled)
        split_idx = max(1, int(len(shuffled) * 0.8))
        if len(shuffled) >= 2 and split_idx == len(shuffled):
            split_idx -= 1
        train_pos = shuffled[:split_idx]
        test_pos = shuffled[split_idx:] if split_idx < len(shuffled) else shuffled[:1]
        n_tr = _populate_split(train_pos, pos_train_dir, "real_pos", target_min_count=400)
        n_te = _populate_split(test_pos, pos_test_dir, "real_pos", target_min_count=100)
        logger.info("Injected real positive clips: %d train, %d test.", n_tr, n_te)

    if real_neg:
        shuffled = list(real_neg)
        rng.shuffle(shuffled)
        split_idx = max(1, int(len(shuffled) * 0.8))
        if len(shuffled) >= 2 and split_idx == len(shuffled):
            split_idx -= 1
        train_neg = shuffled[:split_idx]
        test_neg = shuffled[split_idx:] if split_idx < len(shuffled) else shuffled[:1]
        n_tr = _populate_split(train_neg, neg_train_dir, "real_neg", target_min_count=400)
        n_te = _populate_split(test_neg, neg_test_dir, "real_neg", target_min_count=100)
        logger.info("Injected real negative clips: %d train, %d test.", n_tr, n_te)

    # Guarantee every directory has at least augmentation_batch_size clips to prevent ValueError.
    for split_dir in (pos_train_dir, pos_test_dir, neg_train_dir, neg_test_dir):
        existing = sorted(split_dir.glob("*.wav"))
        if not existing and split_dir in (neg_train_dir, neg_test_dir) and bg_wavs:
            _populate_split(bg_wavs[:min_batch_size], split_dir, "bg_fallback", target_min_count=min_batch_size)
            existing = sorted(split_dir.glob("*.wav"))
        if existing and len(existing) < min_batch_size:
            _populate_split(existing, split_dir, "pad_dup", target_min_count=min_batch_size)


def run_openwakeword_pipeline(
    openwakeword_dir: Path,
    piper_dir: Path,
    config_path: Path,
    work_dir: Path,
    real_pos: list[Path],
    real_neg: list[Path],
    bg_wavs: list[Path],
) -> None:
    """Execute openWakeWord clip generation, augmentation, and model training."""
    train_script = openwakeword_dir / "openwakeword" / "train.py"
    if not train_script.exists():
        import openwakeword
        train_script = Path(openwakeword.__file__).resolve().parent / "train.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Could not find openWakeWord train.py at {train_script}")

    # Upstream openWakeWord sets default="False" (a truthy string) on store_true flags,
    # which triggers convert_onnx_to_tflite -> ModuleNotFoundError('onnx_tf') even when omitted.
    train_src = train_script.read_text(encoding="utf-8")
    if 'default="False"' in train_src:
        train_script.write_text(train_src.replace('default="False"', "default=False"), encoding="utf-8")
        logger.info("Patched boolean store_true defaults in %s", train_script)

    model_work_dir = work_dir / "hey_anas"
    model_work_dir.mkdir(parents=True, exist_ok=True)

    piper_model = piper_dir / "models" / "en_US-libritts_r-medium.pt"
    if (piper_dir / "generate_samples.py").exists() and piper_model.exists():
        logger.info("Generating synthetic positive & adversarial negative clips with Piper TTS...")
        subprocess.run(
            [sys.executable, str(train_script), "--training_config", str(config_path), "--generate_clips"],
            check=True,
        )
    else:
        logger.warning(
            "piper-sample-generator or model checkpoint missing at %s; skipping synthetic TTS generation.",
            piper_dir,
        )
        if not real_pos:
            raise RuntimeError(
                "No real positive recordings found in raw_pos/ and Piper TTS is unavailable."
            )

    inject_real_clips(real_pos, real_neg, bg_wavs, model_work_dir)

    logger.info("Augmenting clips with MIT RIRs + LibriSpeech background and extracting features...")
    subprocess.run(
        [sys.executable, str(train_script), "--training_config", str(config_path), "--augment_clips", "--overwrite"],
        check=True,
    )

    logger.info("Training openWakeWord model...")
    subprocess.run(
        [sys.executable, str(train_script), "--training_config", str(config_path), "--train_model"],
        check=True,
    )


def verify_onnx_model(onnx_path: Path, config: dict) -> None:
    """Verify exported ONNX model loads and runs inference with onnxruntime."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in input_meta.shape]
    dummy = np.zeros(shape, dtype=np.float32)
    out = session.run(None, {input_meta.name: dummy})
    logger.info(
        "Verified ONNX model %s (input=%s, output_shape=%s).",
        onnx_path.name,
        shape,
        np.asarray(out[0]).shape,
    )


def _verify_tflite_matches_onnx(onnx_path: Path, tflite_path: Path) -> None:
    """Verify TFLite model shape and numerical parity against ONNX."""
    import onnxruntime as ort

    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    except ImportError:
        from ai_edge_litert.interpreter import Interpreter

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_meta = ort_sess.get_inputs()[0]
    shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in in_meta.shape]

    rng = np.random.default_rng(0)
    sample = rng.normal(size=shape).astype(np.float32)
    onnx_out = np.asarray(ort_sess.run(None, {in_meta.name: sample})[0])

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    if list(in_det["shape"]) != shape:
        raise ValueError(f"TFLite input shape {list(in_det['shape'])} != ONNX shape {shape}")

    interp.set_tensor(in_det["index"], sample)
    interp.invoke()
    tflite_out = np.asarray(interp.get_tensor(out_det["index"]))
    max_diff = float(np.max(np.abs(onnx_out - tflite_out)))
    logger.info(
        "Verified TFLite model %s (input=%s, output=%s, max_diff=%.6f).",
        tflite_path.name,
        list(in_det["shape"]),
        list(out_det["shape"]),
        max_diff,
    )
    if max_diff > 1e-2:
        raise ValueError(f"TFLite/ONNX numerical mismatch too large: {max_diff}")


def _convert_dnn_onnx_via_tf_keras(onnx_path: Path, tflite_path: Path) -> bool:
    """Reconstruct openWakeWord DNN from ONNX weights in tf.keras and export TFLite."""
    import onnx
    from onnx import numpy_helper
    import tensorflow as tf

    model = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    in_shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim[1:]]

    gemm_layers = []
    ln_layers = []
    seen_ln_keys: set[str] = set()

    for node in model.graph.node:
        if node.op_type == "Gemm":
            w = inits[node.input[1]]
            b = inits[node.input[2]] if len(node.input) > 2 else np.zeros(w.shape[0], dtype=np.float32)
            trans_b = any(a.name == "transB" and a.i == 1 for a in node.attribute)
            if trans_b:
                w = w.T
            gemm_layers.append((w, b))
        elif node.op_type == "LayerNormalization":
            scale = inits[node.input[1]]
            bias = inits[node.input[2]]
            eps = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
            ln_layers.append((scale, bias, eps))
        elif node.op_type == "Mul" and len(node.input) >= 2:
            # PyTorch opset 13 exports nn.LayerNorm as ReduceMean/Sub/Pow/Sqrt/Div -> Mul(weight) -> Add(bias).
            w_name = next((inp for inp in node.input if inp in inits and inits[inp].ndim == 1), None)
            if w_name and w_name not in seen_ln_keys:
                b_name = w_name.replace(".weight", ".bias")
                if b_name in inits and inits[b_name].shape == inits[w_name].shape:
                    seen_ln_keys.add(w_name)
                    ln_layers.append((inits[w_name], inits[b_name], 1e-5))

    if len(gemm_layers) < 2 or len(ln_layers) != len(gemm_layers) - 1:
        logger.warning(
            "Unexpected DNN structure in %s: %d Gemm layers, %d LayerNorm layers",
            onnx_path.name,
            len(gemm_layers),
            len(ln_layers),
        )
        return False

    inp = tf.keras.Input(shape=tuple(in_shape), dtype=tf.float32)
    x = tf.keras.layers.Flatten()(inp)
    for idx, (w, b) in enumerate(gemm_layers[:-1]):
        dense = tf.keras.layers.Dense(w.shape[1], activation=None)
        x = dense(x)
        dense.set_weights([w.astype(np.float32), b.astype(np.float32)])
        scale, bias, eps = ln_layers[idx]
        ln = tf.keras.layers.LayerNormalization(epsilon=eps)
        x = ln(x)
        ln.set_weights([scale.astype(np.float32), bias.astype(np.float32)])
        x = tf.keras.layers.ReLU()(x)

    w_last, b_last = gemm_layers[-1]
    out_dense = tf.keras.layers.Dense(w_last.shape[1], activation="sigmoid")
    out = out_dense(x)
    out_dense.set_weights([w_last.astype(np.float32), b_last.astype(np.float32)])

    keras_model = tf.keras.Model(inputs=inp, outputs=out)
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_bytes = converter.convert()
    tflite_path.write_bytes(tflite_bytes)
    logger.info("Converted TFLite model via tf.keras weight transfer: %s", tflite_path)
    return True


def try_convert_tflite(onnx_path: Path, tflite_path: Path, strict: bool = False) -> bool:
    """Convert ONNX model to TFLite and verify shape & parity against ONNX."""
    import onnxruntime as ort

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = ort_sess.get_inputs()[0].name

    if shutil.which("onnx2tf"):
        for shape_flag in ("-kt", "-k", "-kat"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                res = subprocess.run(
                    ["onnx2tf", "-i", str(onnx_path), "-o", tmp_dir, shape_flag, input_name, "-osd"],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    candidates = sorted(Path(tmp_dir).glob("*float32.tflite")) or sorted(Path(tmp_dir).glob("*.tflite"))
                    if candidates:
                        shutil.copy2(candidates[0], tflite_path)
                        try:
                            _verify_tflite_matches_onnx(onnx_path, tflite_path)
                            logger.info("Converted TFLite model via onnx2tf (%s): %s", shape_flag, tflite_path)
                            return True
                        except Exception as exc:
                            logger.warning("onnx2tf (%s) verification failed: %s", shape_flag, exc)
                else:
                    logger.warning("onnx2tf (%s) failed: %s", shape_flag, res.stderr.strip())

    try:
        from openwakeword.train import convert_onnx_to_tflite
        convert_onnx_to_tflite(str(onnx_path), str(tflite_path))
        if tflite_path.exists():
            _verify_tflite_matches_onnx(onnx_path, tflite_path)
            logger.info("Converted TFLite model via onnx_tf: %s", tflite_path)
            return True
    except Exception as exc:
        logger.warning("onnx_tf conversion unavailable (%s); trying tf.keras converter...", exc)

    try:
        if _convert_dnn_onnx_via_tf_keras(onnx_path, tflite_path) and tflite_path.exists():
            _verify_tflite_matches_onnx(onnx_path, tflite_path)
            return True
    except Exception as exc:
        logger.warning("tf.keras TFLite fallback failed: %s", exc)

    if strict:
        raise RuntimeError(f"Failed to convert {onnx_path} to {tflite_path}")
    return False


def export_final_artifacts(work_dir: Path, output_dir: Path, config_path: Path, config: dict) -> None:
    """Copy final trained model(s) and config to output_model/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    src_onnx = work_dir / f"{config['model_name']}.onnx"
    if not src_onnx.exists():
        raise FileNotFoundError(f"Expected trained ONNX model at {src_onnx}")

    dst_onnx = output_dir / "hey_anas.onnx"
    shutil.copy2(src_onnx, dst_onnx)
    verify_onnx_model(dst_onnx, config)

    shutil.copy2(config_path, output_dir / "hey_anas_config.yaml")
    try_convert_tflite(dst_onnx, output_dir / "hey_anas.tflite")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom 'Hey Anas' openWakeWord model.")
    parser.add_argument("--raw-pos", type=Path, default=Path("raw_pos"))
    parser.add_argument("--raw-neg", type=Path, default=Path("raw_neg"))
    parser.add_argument("--output-dir", type=Path, default=Path("output_model"))
    parser.add_argument("--openwakeword-dir", type=Path, default=Path("openWakeWord"))
    parser.add_argument("--piper-dir", type=Path, default=Path("piper-sample-generator"))
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--n-samples-val", type=int, default=400)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--max-librispeech-clips", type=int, default=1200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    cache_dir = root / "datasets_cache"
    work_dir = root / "training_work"
    tmp_dir = root / "_tmp_wavs"
    config_path = root / "hey_anas_config.yaml"

    real_pos = prepare_real_audio(
        args.raw_pos,
        root / "real_positive_hey_anas",
        tmp_dir / "pos",
        label="positive (Hey Anas)",
        use_silence_split=True,
    )
    real_neg = prepare_real_audio(
        args.raw_neg,
        root / "real_negative_bengali",
        tmp_dir / "neg",
        label="negative (Bengali / hard negatives)",
        use_silence_split=True,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)

    rir_dir = cache_dir / "mit_rirs"
    bg_dir = cache_dir / "librispeech_bg"
    download_mit_rirs(rir_dir)
    bg_wavs = download_librispeech_background(bg_dir, max_clips=args.max_librispeech_clips)
    val_fp_path = ensure_openwakeword_assets(cache_dir)
    bg_features_path = build_librispeech_features(bg_wavs, cache_dir / "librispeech_features.npy")

    config = write_hey_anas_config(
        config_path=config_path,
        work_dir=work_dir,
        rir_dir=rir_dir,
        bg_dir=bg_dir,
        val_fp_path=val_fp_path,
        bg_features_path=bg_features_path,
        piper_dir=args.piper_dir,
        n_samples=args.n_samples,
        n_samples_val=args.n_samples_val,
        steps=args.steps,
    )

    run_openwakeword_pipeline(
        openwakeword_dir=args.openwakeword_dir,
        piper_dir=args.piper_dir,
        config_path=config_path,
        work_dir=work_dir,
        real_pos=real_pos,
        real_neg=real_neg,
        bg_wavs=bg_wavs,
    )

    export_final_artifacts(work_dir, args.output_dir, config_path, config)
    logger.info("Training finished! Output saved in %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
