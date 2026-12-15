"""Filtrage des transcriptions vides, parasites ou douteuses (EF-03), en
français et en anglais.

Whisper « hallucine » des phrases typiques des sous-titres sur du bruit ou du
silence ; on les rejette avant tout appel au LLM, comme les transcriptions à
faible confiance ou anormalement répétitives.

Confiance : `no_speech_prob` vaut toujours 0 avec whisper-server (whisper.cpp le
calcule après le prompt complet, pas après le jeton de début : 72 énoncés sur 72 à
0 sur la Jetson). Le seul indicateur fiable dans les deux moteurs est donc
`avg_logprob` : sous `reject_avg_logprob`, l'énoncé est rejeté ; entre ce seuil et
`uncertain_avg_logprob`, il est accepté mais marqué incertain (le LLM est prévenu
et l'échange n'entre pas dans l'historique).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .stt import Transcription

# Hallucinations de Whisper en français (comparées après normalisation).
# Toujours rejetées : personne ne dit ça à un robot.
DEFAULT_BLACKLIST = [
    "sous-titres réalisés par la communauté d'amara.org",
    "sous-titres réalisés para la communauté d'amara.org",
    "sous-titrage st' 501",
    "sous-titrage société radio-canada",
    "sous-titrage fr",
    "merci d'avoir regardé cette vidéo",
    "merci d'avoir regardé",
    "abonnez-vous",
    "n'oubliez pas de vous abonner",
    "musique",
    "applaudissements",
    "rires",
    # anglais
    "thanks for watching",
    "thank you for watching",
    "thank you for watching this video",
    "please subscribe",
    "subtitles by the amara.org community",
    "you",
    "music",
    "applause",
    "laughter",
]
# Phrases plausibles chez un vrai utilisateur, mais aussi hallucinations fréquentes
# sur du bruit : rejetées seulement si la confiance est faible.
SUSPICIOUS_SHORT = [
    "merci", "merci à tous", "merci beaucoup", "au revoir", "bonne journée",
    "thank you", "thanks", "thank you very much", "bye", "goodbye",
    # le nom du robot seul : Whisper l'invente sur du bruit à cause du vocabulaire donné
    "sibo", "hey sibo", "bonjour sibo",
]
SUSPICIOUS_MAX_NO_SPEECH = 0.3
SUSPICIOUS_MIN_LOGPROB = -0.6


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().strip()
    text = text.replace("’", "'")
    text = re.sub(r"[\[\]()*♪♫]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .!?,;:-")


_SUSPICIOUS = {normalize(s) for s in SUSPICIOUS_SHORT}
# Annotations de sons non verbaux que Whisper écrit à la place de mots :
# *cris*, [Musique], (rires), ♪.
_ANNOTATION = re.compile(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)|[♪♫]+")
# Dialogue à plusieurs voix : « - Le déjeuner ? - Tout mal. »
_DIALOGUE = re.compile(r"^\s*-\s*\S.*\s-\s*\S")


@dataclass
class FilterResult:
    accepted: bool
    text: str
    reason: str = ""
    uncertain: bool = False  # accepté, mais confiance faible


class TranscriptFilter:
    def __init__(self, min_chars=2, max_no_speech_prob=0.6, min_avg_logprob=-1.0,
                 max_compression_ratio=2.4, blacklist=None, reject_avg_logprob=-1.1,
                 uncertain_avg_logprob=-0.8):
        self.min_chars = min_chars
        self.reject_avg_logprob = reject_avg_logprob
        self.uncertain_avg_logprob = uncertain_avg_logprob
        self.max_no_speech_prob = max_no_speech_prob
        self.min_avg_logprob = min_avg_logprob
        self.max_compression_ratio = max_compression_ratio
        self.blacklist = {normalize(b) for b in DEFAULT_BLACKLIST + list(blacklist or [])}

    @classmethod
    def from_config(cls, cfg: dict) -> "TranscriptFilter":
        return cls(**cfg["filter"])

    def check(self, t: Transcription) -> FilterResult:
        raw = re.sub(r"\s+", " ", t.text).strip()
        text = re.sub(r"\s+", " ", _ANNOTATION.sub(" ", raw)).strip()
        norm = normalize(text)
        letters = sum(c.isalnum() for c in norm)

        if letters < self.min_chars:
            return FilterResult(False, raw, "son non verbal" if text != raw else "vide")
        if _mostly_non_latin(text):
            # Le robot parle français et anglais : du chinois ou du cyrillique vient
            # d'un bruit que Whisper a pris pour une autre langue.
            return FilterResult(False, text, "écriture non latine")
        if norm in self.blacklist:
            return FilterResult(False, text, "hallucination connue")
        if norm in _SUSPICIOUS and (t.no_speech_prob > SUSPICIOUS_MAX_NO_SPEECH
                                    or t.avg_logprob < SUSPICIOUS_MIN_LOGPROB):
            return FilterResult(False, text, "hallucination probable")
        if t.no_speech_prob > self.max_no_speech_prob and t.avg_logprob < self.min_avg_logprob:
            return FilterResult(False, text, "probablement pas de parole")
        if t.compression_ratio > self.max_compression_ratio:
            return FilterResult(False, text, "texte répétitif")
        if _has_repeated_ngram(norm):
            return FilterResult(False, text, "boucle de répétition")
        if _DIALOGUE.search(text):
            return FilterResult(False, text, "plusieurs voix")
        if t.avg_logprob < self.reject_avg_logprob:
            return FilterResult(False, text, "confiance trop faible")
        return FilterResult(True, text, uncertain=t.avg_logprob < self.uncertain_avg_logprob)


def _mostly_non_latin(text: str) -> bool:
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return False
    latin = sum(unicodedata.name(c, "").startswith("LATIN") for c in alpha)
    return latin < len(alpha) / 2


def _has_repeated_ngram(text: str, n: int = 3, max_repeats: int = 4) -> bool:
    words = text.split()
    if len(words) < n * max_repeats:
        return False
    counts: dict[tuple, int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= max_repeats:
            return True
    return False


class WakeWordGate:
    """Mot d'éveil optionnel (question ouverte du cahier des charges).

    Désactivé : écoute continue. Activé : un énoncé n'est traité que s'il contient
    « J-ONE » (ou une variante transcrite), sauf pendant `session_timeout_s` après
    le dernier échange, pour pouvoir enchaîner sans répéter le mot.
    """

    def __init__(self, enabled=False, words=(), session_timeout_s=30.0):
        self.enabled = enabled
        self.session_timeout_s = session_timeout_s
        variants = sorted({normalize(w) for w in words}, key=len, reverse=True)
        self._pattern = (
            re.compile(r"\b(" + "|".join(re.escape(v) for v in variants) + r")\b[\s,.!?]*")
            if variants else None
        )
        self._last_exchange = float("-inf")

    @classmethod
    def from_config(cls, cfg: dict) -> "WakeWordGate":
        return cls(**cfg["wake_word"])

    def admit(self, text: str, now: float) -> str | None:
        """Renvoie le texte à envoyer au LLM, ou None si l'énoncé est ignoré."""
        if not self.enabled:
            return text
        match = self._pattern.search(normalize(text)) if self._pattern else None
        if match:
            stripped = re.sub(self._pattern.pattern, "", text, count=1, flags=re.IGNORECASE)
            return stripped.lstrip(" ,.!?").strip() or "Bonjour"
        if now - self._last_exchange <= self.session_timeout_s:
            return text
        return None

    def mark_exchange(self, now: float) -> None:
        self._last_exchange = now
