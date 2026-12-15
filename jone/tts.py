"""Synthèse vocale avec Piper (EF-08) : voix fr_FR-tom pour le français,
en_US-ryan pour l'anglais. `MultiVoiceTTS` choisit la voix selon la langue
détectée chez l'interlocuteur.

Sortie toujours convertie en PCM 16 kHz mono 16 bits (EF-09) : les voix « medium »
sont en 22,05 kHz, d'où le rééchantillonnage.
Compatible avec l'API de piper-tts >= 1.3 (`synthesize` → AudioChunk) et avec
l'ancienne (`synthesize_stream_raw`).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from .audio_utils import normalize_loudness, to_pcm16k_mono

log = logging.getLogger(__name__)


def voice_options(t: dict) -> dict:
    return {"length_scale": t["length_scale"], "use_cuda": t["use_cuda"],
            "noise_scale": t.get("noise_scale"), "noise_w": t.get("noise_w"),
            "target_dbfs": t.get("target_dbfs")}


class PiperTTS:
    """`noise_scale` : variation de l'intonation ; `noise_w` : variation du rythme
    (None : valeurs de la voix). `target_dbfs` : niveau moyen de chaque phrase, pour
    que toutes les voix sonnent aussi fort (None : niveau d'origine)."""

    def __init__(self, voice_model: str | Path, length_scale: float = 1.0, use_cuda: bool = False,
                 noise_scale: float | None = None, noise_w: float | None = None,
                 target_dbfs: float | None = None):
        from piper import PiperVoice

        path = Path(voice_model)
        if not path.exists():
            raise FileNotFoundError(
                f"Voix Piper introuvable : {path}. Lancez `python tools/download_models.py`."
            )
        t0 = time.perf_counter()
        self.voice = PiperVoice.load(str(path), use_cuda=use_cuda)
        self.sample_rate = int(self.voice.config.sample_rate)
        self.length_scale = length_scale
        self.noise_scale = noise_scale
        self.noise_w = noise_w
        self.target_dbfs = target_dbfs
        log.info("Voix Piper %s chargée en %.1f s (%d Hz)", path.name,
                 time.perf_counter() - t0, self.sample_rate)

    @classmethod
    def from_config(cls, cfg: dict) -> "PiperTTS":
        from .config import resolve_path

        return cls(resolve_path(cfg["tts"]["voice_model"]), **voice_options(cfg["tts"]))

    def _raw_int16(self, text: str) -> bytes:
        extra = {k: v for k, v in (("noise_scale", self.noise_scale), ("noise_w", self.noise_w)) if v is not None}
        if hasattr(self.voice, "synthesize_stream_raw"):  # piper-tts < 1.3
            return b"".join(self.voice.synthesize_stream_raw(text, length_scale=self.length_scale, **extra))
        from piper import SynthesisConfig

        if "noise_w" in extra:
            extra["noise_w_scale"] = extra.pop("noise_w")
        syn = SynthesisConfig(length_scale=self.length_scale, **extra)
        return b"".join(chunk.audio_int16_bytes for chunk in self.voice.synthesize(text, syn_config=syn))

    def synthesize(self, text: str) -> bytes:
        """Texte → octets PCM 16 kHz mono 16 bits."""
        raw = self._raw_int16(text)
        pcm = to_pcm16k_mono(np.frombuffer(raw, dtype=np.int16), self.sample_rate)
        if self.target_dbfs is None:
            return pcm
        return normalize_loudness(np.frombuffer(pcm, dtype=np.int16), self.target_dbfs).tobytes()


class MultiVoiceTTS:
    """Une voix Piper par langue ; repli sur la voix par défaut si la langue n'a
    pas de voix installée."""

    def __init__(self, voices: dict[str, PiperTTS], default: str = "fr"):
        if default not in voices:
            raise ValueError(f"aucune voix pour la langue par défaut « {default} »")
        self.voices = voices
        self.default = default

    @classmethod
    def from_config(cls, cfg: dict) -> "MultiVoiceTTS":
        from .config import resolve_path

        t = cfg["tts"]
        default = t.get("default_language", "fr")
        voices = {default: PiperTTS(resolve_path(t["voice_model"]), **voice_options(t))}
        for language, path in (t.get("voices") or {}).items():
            if language == default:
                continue
            try:
                voices[language] = PiperTTS(resolve_path(path), **voice_options(t))
            except FileNotFoundError as exc:
                log.warning("%s Les réponses en « %s » utiliseront la voix « %s ».", exc, language, default)
        return cls(voices, default)

    def synthesize(self, text: str, language: str | None = None) -> bytes:
        return self.voices.get(language or self.default, self.voices[self.default]).synthesize(text)
