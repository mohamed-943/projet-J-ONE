"""Voix ElevenLabs disponibles sur le compte, pour choisir celle de Sibo.

    python tools/voix_elevenlabs.py                 # voix d'homme
    python tools/voix_elevenlabs.py --toutes        # toutes les voix
    python tools/voix_elevenlabs.py --essai VOICE_ID   # l'écouter sur le haut-parleur du robot

La clé est lue dans .env (ELEVENLABS_API_KEY). Une fois la voix choisie, mettre son
identifiant dans config.local.yaml :

    tts:
      backend: elevenlabs
      elevenlabs:
        voice_id: <identifiant>
"""

from __future__ import annotations

import argparse
import os

import _bootstrap  # noqa: F401
from jone.config import load_config

API = "https://api.elevenlabs.io/v2/voices"


def list_voices(key: str, male_only: bool) -> list[dict]:
    import httpx

    voices, token = [], None
    while True:
        params = {"page_size": 100}
        if token:
            params["next_page_token"] = token
        resp = httpx.get(API, headers={"xi-api-key": key}, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        voices += data.get("voices", [])
        token = data.get("next_page_token")
        if not data.get("has_more") or not token:
            break
    if male_only:
        voices = [v for v in voices if (v.get("labels") or {}).get("gender") == "male"]
    return voices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--toutes", action="store_true", help="toutes les voix, pas seulement d'homme")
    p.add_argument("--essai", metavar="VOICE_ID", help="faire dire une phrase au robot avec cette voix")
    args = p.parse_args()

    load_config()  # charge .env
    key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not key:
        raise SystemExit("ELEVENLABS_API_KEY absente de .env")

    if args.essai:
        import ecoute_voix

        cfg = load_config()
        cfg["tts"]["elevenlabs"]["voice_id"] = args.essai
        ecoute_voix.listen_cloud(cfg, argparse.Namespace(moteur="elevenlabs", lang=["fr", "en"]))
        return

    voices = list_voices(key, male_only=not args.toutes)
    print(f"{len(voices)} voix\n")
    for v in voices:
        labels = v.get("labels") or {}
        langs = sorted({l.get("language", "") for l in v.get("verified_languages") or [] if l.get("language")})
        print(f"{v['voice_id']}  {v.get('name', '')[:28]:28s} {labels.get('gender', ''):6s} "
              f"{labels.get('accent', ''):14s} {labels.get('age', ''):12s} langues : {', '.join(langs) or '?'}")
    print("\nFrançais : prendre une voix dont les langues incluent « fr », puis l'écouter avec --essai.")


if __name__ == "__main__":
    main()
