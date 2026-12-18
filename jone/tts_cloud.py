"""Synthèse vocale dans le cloud, pour une voix plus humaine que Piper (EF-08).

Deux services, au choix (`tts.backend`) :

- `azure` : Azure AI Speech, voix neuronales. Une voix « Multilingual » parle
  français et anglais avec le même timbre. Clé : variable AZURE_SPEECH_KEY.
- `elevenlabs` : ElevenLabs, modèle rapide eleven_flash_v2_5. Clé : ELEVENLABS_API_KEY,
  et des clés de réserve ELEVENLABS_API_KEY_2, _3… utilisées quand le quota de la
  précédente est épuisé (plan gratuit : 10 000 crédits par mois et par compte).

Les deux renvoient directement du PCM 16 kHz mono 16 bits. Si le service ne répond
pas (pas d'Internet, quota, clé invalide), la phrase est dite par Piper, en local,
et le cloud n'est retenté qu'après `retry_cooldown_s` : la conversation continue.
Seul le texte de la réponse est envoyé (ENF-07).
"""

from __future__ import annotations

import logging
import os
import time
from xml.sax.saxutils import escape

import numpy as np

from .audio_utils import normalize_loudness

log = logging.getLogger(__name__)

LOCALES = {"fr": "fr-FR", "en": "en-US"}


class CloudTTS:
    def __init__(self, fallback, timeout_s: float = 4.0, connect_timeout_s: float = 2.0,
                 retry_cooldown_s: float = 30.0, target_dbfs: float | None = -16.0):
        import httpx

        self.fallback = fallback  # MultiVoiceTTS (Piper)
        self.client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=connect_timeout_s))
        self.retry_cooldown_s = retry_cooldown_s
        self.target_dbfs = target_dbfs
        self._down_until = float("-inf")
        self.last_backend: str | None = None

    @property
    def voices(self):
        """Langues disponibles (pour le préchauffage du pipeline)."""
        return self.fallback.voices

    def _synthesize_cloud(self, text: str, language: str) -> bytes:
        raise NotImplementedError

    def synthesize(self, text: str, language: str | None = None) -> bytes:
        language = language or self.fallback.default
        if time.monotonic() >= self._down_until:
            try:
                pcm = self._synthesize_cloud(text, language)
                if self.target_dbfs is not None and pcm:
                    pcm = normalize_loudness(np.frombuffer(pcm, dtype=np.int16), self.target_dbfs).tobytes()
                self.last_backend = self.name
                return pcm
            except Exception as exc:
                self._down_until = time.monotonic() + self.retry_cooldown_s
                log.warning("Voix cloud (%s) indisponible, Piper prend le relais : %s", self.name, exc)
        self.last_backend = "piper"
        return self.fallback.synthesize(text, language=language)


class AzureTTS(CloudTTS):
    name = "azure"

    def __init__(self, fallback, region: str, voice: str, voices: dict | None = None,
                 rate: str = "0%", key: str | None = None, **kw):
        super().__init__(fallback, **kw)
        self.key = key or os.environ.get("AZURE_SPEECH_KEY", "")
        if not self.key:
            raise RuntimeError("AZURE_SPEECH_KEY absente (.env)")
        self.url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        self.voice = voice  # voix « Multilingual » : même timbre en français et en anglais
        self.voices_by_language = voices or {}
        self.rate = rate

    def _ssml(self, text: str, language: str) -> str:
        locale = LOCALES.get(language, "fr-FR")
        voice = self.voices_by_language.get(language, self.voice)
        return (f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='{locale}'>"
                f"<voice name='{voice}'><lang xml:lang='{locale}'><prosody rate='{self.rate}'>"
                f"{escape(text)}</prosody></lang></voice></speak>")

    def _synthesize_cloud(self, text: str, language: str) -> bytes:
        resp = self.client.post(self.url, content=self._ssml(text, language).encode("utf-8"), headers={
            "Ocp-Apim-Subscription-Key": self.key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "raw-16khz-16bit-mono-pcm",
            "User-Agent": "jone-sibo",
        })
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} : {resp.text[:150]}")
        return resp.content


class ElevenLabsTTS(CloudTTS):
    name = "elevenlabs"

    def __init__(self, fallback, voice_id: str, model_id: str = "eleven_flash_v2_5",
                 stability: float = 0.5, similarity_boost: float = 0.75, style: float = 0.0,
                 key: str | None = None, keys: list[str] | None = None, **kw):
        super().__init__(fallback, **kw)
        self.keys = [k for k in (keys or ([key] if key else env_keys())) if k]
        if not self.keys:
            raise RuntimeError("ELEVENLABS_API_KEY absente (.env)")
        self._key = 0  # clé en cours ; les précédentes ont épuisé leur quota
        if not voice_id:
            raise RuntimeError("tts.elevenlabs.voice_id non renseigné")
        self.url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        self.model_id = model_id
        self.settings = {"stability": stability, "similarity_boost": similarity_boost, "style": style}

    @property
    def key(self) -> str:
        return self.keys[self._key]

    def _synthesize_cloud(self, text: str, language: str) -> bytes:
        while True:
            resp = self.client.post(self.url, params={"output_format": "pcm_16000"},
                                    headers={"xi-api-key": self.key}, json={
                                        "text": text, "model_id": self.model_id,
                                        "language_code": language, "voice_settings": self.settings,
                                        "apply_text_normalization": "on"})
            if resp.status_code == 200:
                return resp.content
            # Quota épuisé, clé invalide ou paiement requis : clé de réserve suivante.
            if resp.status_code in (401, 402, 403) and self._key + 1 < len(self.keys):
                self._key += 1
                log.warning("Clé ElevenLabs n° %d refusée (HTTP %d) : passage à la clé n° %d",
                            self._key, resp.status_code, self._key + 1)
                continue
            raise RuntimeError(f"HTTP {resp.status_code} : {resp.text[:150]}")


def env_keys() -> list[str]:
    """ELEVENLABS_API_KEY, puis ELEVENLABS_API_KEY_2, _3… dans l'ordre."""
    keys = [os.environ.get("ELEVENLABS_API_KEY", "")]
    n = 2
    while os.environ.get(f"ELEVENLABS_API_KEY_{n}"):
        keys.append(os.environ[f"ELEVENLABS_API_KEY_{n}"])
        n += 1
    return [k for k in keys if k]


def create_tts(cfg: dict):
    """Piper seul, ou voix cloud avec Piper en secours."""
    from .tts import MultiVoiceTTS

    piper = MultiVoiceTTS.from_config(cfg)
    t = cfg["tts"]
    backend = t.get("backend", "piper")
    if backend == "piper":
        return piper
    common = dict(timeout_s=t["cloud"]["timeout_s"], connect_timeout_s=t["cloud"]["connect_timeout_s"],
                  retry_cooldown_s=t["cloud"]["retry_cooldown_s"], target_dbfs=t.get("target_dbfs"))
    try:
        if backend == "azure":
            a = t["azure"]
            return AzureTTS(piper, region=a["region"], voice=a["voice"], voices=a.get("voices"),
                            rate=a.get("rate", "0%"), **common)
        if backend == "elevenlabs":
            e = t["elevenlabs"]
            return ElevenLabsTTS(piper, voice_id=e["voice_id"], model_id=e["model_id"],
                                 stability=e["stability"], similarity_boost=e["similarity_boost"],
                                 style=e["style"], **common)
    except RuntimeError as exc:
        log.warning("Voix cloud « %s » impossible (%s) : Piper utilisé", backend, exc)
        return piper
    raise ValueError(f"tts.backend inconnu : {backend}")
