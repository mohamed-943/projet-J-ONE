"""Écoute comparée de réglages de voix, sur le haut-parleur du robot.

    python tools/ecoute_voix.py [--lang fr en] [--sortie g1|sounddevice]
    python tools/ecoute_voix.py --moteur azure      # voix cloud (clé dans .env)

Le robot annonce chaque variante (« Variante un »…) puis dit la même phrase. On
choisit à l'oreille, puis on reporte les valeurs retenues dans config.local.yaml
(tts.noise_scale, tts.noise_w, tts.length_scale, tts.target_dbfs). Le niveau moyen
de chaque variante est affiché pour vérifier l'égalisation.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import _bootstrap  # noqa: F401
from jone.audio_output import create_speaker
from jone.config import load_config, resolve_path
from jone.tts import PiperTTS
from jone.tts_cloud import create_tts

PHRASES = {
    "fr": "Ah, bonjour ! Je suis Sibo, ravi de vous rencontrer. Hmm… bonne question ! Je crois bien que la réponse est oui.",
    "en": "Oh, hello! I'm Sibo, nice to meet you. Hmm... good question! I really think the answer is yes.",
}
ANNONCES = {"fr": "Variante {}.", "en": "Variant {}."}
NOMBRES = {"fr": ["un", "deux", "trois", "quatre", "cinq"], "en": ["one", "two", "three", "four", "five"]}
# (nom, réglages) ; None = valeur de la voix
VARIANTES = [
    ("d'origine", dict(noise_scale=None, noise_w=None, length_scale=1.0, target_dbfs=None)),
    ("égalisée", dict(noise_scale=None, noise_w=None, length_scale=1.0, target_dbfs=-16.0)),
    ("égalisée, plus vivante", dict(noise_scale=0.8, noise_w=1.0, length_scale=1.0, target_dbfs=-16.0)),
    ("égalisée, très vivante, un peu plus posée", dict(noise_scale=0.95, noise_w=1.2, length_scale=1.05, target_dbfs=-16.0)),
]


def level_dbfs(pcm: bytes) -> float:
    x = np.frombuffer(pcm, dtype=np.int16).astype(float) / 32768
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", nargs="+", default=["fr", "en"], choices=["fr", "en"])
    p.add_argument("--sortie", default=None, choices=["g1", "sounddevice", "none"])
    p.add_argument("--moteur", choices=["azure", "elevenlabs"],
                   help="écouter la voix cloud au lieu des variantes de Piper")
    args = p.parse_args()

    cfg = load_config()
    if args.sortie:
        cfg["audio_output"]["backend"] = args.sortie
    if args.moteur:
        return listen_cloud(cfg, args)
    t = cfg["tts"]
    paths = {t["default_language"]: t["voice_model"], **t["voices"]}
    speaker = create_speaker(cfg)
    try:
        for lang in args.lang:
            announcer = PiperTTS(resolve_path(paths[lang]), target_dbfs=-16.0)
            print(f"\n=== {lang} : {paths[lang]} ===")
            for i, (name, opts) in enumerate(VARIANTES):
                voice = PiperTTS(resolve_path(paths[lang]), **opts)
                pcm = voice.synthesize(PHRASES[lang])
                print(f"  {i + 1}. {name:42s} niveau {level_dbfs(pcm):6.1f} dBFS  {opts}")
                speaker.begin_response()
                speaker.enqueue(announcer.synthesize(ANNONCES[lang].format(NOMBRES[lang][i])))
                speaker.enqueue(b"\x00\x00" * 8000)  # 0,5 s de silence
                speaker.enqueue(pcm)
                speaker.enqueue(b"\x00\x00" * 16000)
                speaker.wait_until_done()
    finally:
        speaker.close()
    print("\nNoter la variante préférée pour chaque langue.")


def listen_cloud(cfg: dict, args) -> None:
    cfg["tts"]["backend"] = args.moteur
    tts = create_tts(cfg)
    speaker = create_speaker(cfg)
    try:
        for lang in args.lang:
            t0 = time.perf_counter()
            pcm = tts.synthesize(PHRASES[lang], language=lang)
            ms = (time.perf_counter() - t0) * 1000
            print(f"[{lang}] voix : {getattr(tts, 'last_backend', 'piper')}, synthèse {ms:.0f} ms, "
                  f"niveau {level_dbfs(pcm):.1f} dBFS")
            speaker.begin_response()
            speaker.enqueue(pcm)
            speaker.enqueue(b"\x00\x00" * 16000)
            speaker.wait_until_done()
    finally:
        speaker.close()


if __name__ == "__main__":
    main()
