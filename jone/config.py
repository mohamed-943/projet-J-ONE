"""Chargement de la configuration (config.yaml + variables d'environnement .env).

Toutes les valeurs par défaut sont définies ici ; config.yaml ne surcharge que ce
qu'il précise, puis config.local.yaml (s'il existe, non versionné) surcharge le
tout pour la machine courante. Ainsi une clé oubliée dans le fichier ne fait jamais planter le
pipeline (ENF-08).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict[str, Any] = {
    "audio_input": {
        "backend": "sounddevice",  # sounddevice (PC de dev) | g1_multicast (robot)
        "sample_rate": 16000,
        "frame_samples": 512,  # 32 ms à 16 kHz, taille attendue par Silero VAD
        "device": None,
        "g1_multicast_group": "239.168.123.161",
        "g1_multicast_port": 5555,
        "g1_local_ip": "192.168.123.164",
        "queue_max_frames": 500,
        "udp_port": 5556,  # backend udp : micro du PC (tools/micro_pc.py)
        "alsa_device": "default",  # backend alsa : micro USB (arecord -L pour la liste)
    },
    "vad": {
        "threshold": 0.5,
        "neg_threshold": 0.35,
        "min_speech_ms": 250,
        "min_silence_ms": 600,
        "pre_roll_ms": 300,
        "post_roll_ms": 300,
        "max_utterance_s": 15.0,
    },
    "stt": {
        "model": "large-v3-turbo",
        "device": "cuda",
        "compute_type": "int8_float16",
        "beam_size": 1,
        "language": None,  # None : détection automatique parmi `languages`
        "languages": ["fr", "en"],
        "default_language": "fr",  # retenue quand la détection hésite
        "language_margin": 0.65,
        "switch_share": 0.85,  # part nécessaire pour quitter la langue de la conversation
        "min_switch_s": 1.5,  # énoncé plus court : la langue de la conversation est gardée
        # Vocabulaire donné à Whisper par langue (voir config.yaml).
        "prompt": {"fr": "Conversation avec le robot Sibo.", "en": "Conversation with the robot Sibo.",
                   "auto": "Conversation avec le robot Sibo. Conversation with the robot Sibo."},
        "detect_model": "tiny",  # modèle rapide pour la détection de langue
        "cpu_threads": 0,  # 0 : tous les cœurs
        "backend": "faster-whisper",  # faster-whisper | whisper-server (GPU de la Jetson)
        "server": {
            "url": "http://127.0.0.1:8080",
            "binary": "~/whisper.cpp/build/bin/whisper-server",
            "model": "~/whisper.cpp/models/ggml-large-v3-turbo-q5_0.bin",
            "threads": 4,
            "min_audio_ctx": 512,
            "audio_ctx_margin_s": 3.0,
            "startup_timeout_s": 60.0,
        },
    },
    "filter": {
        "min_chars": 2,
        "max_no_speech_prob": 0.6,
        "min_avg_logprob": -1.0,
        "max_compression_ratio": 2.4,
        "blacklist": [],
        "reject_avg_logprob": -1.1,
        "uncertain_avg_logprob": -0.8,
    },
    "dialogue": {
        "clarification": True,  # transcription incertaine : le robot fait répéter
        "max_clarifications": 1,  # de suite ; ensuite le LLM répond
        "language_session_s": 120.0,  # langue de la conversation oubliée après ce délai
        "greeting": "Bonjour, je suis Sibo. Je suis prêt à discuter avec vous.",  # "" : aucune annonce
    },
    "barge_in": {
        "enabled": True,  # l'utilisateur peut couper la parole au robot
        "keywords": ["sibo", "sibô", "cibo", "sybo", "sebo", "sibeau", "stop", "arrête", "arrete", "attends", "attendez",
                     "tais-toi", "silence", "excuse-moi", "excusez-moi", "pardon", "wait",
                     "hold on", "excuse me", "shut up", "enough"],
        "window_s": 1.4,  # audio transcrit à chaque vérification
        "hop_s": 0.5,  # intervalle entre deux vérifications
        "min_speech_ratio": 0.3,  # part de parole (VAD) pour lancer une vérification
        "min_new_words": 3,  # sans mot d'interruption : mots absents de la réponse
        "min_logprob": -0.8,
        "confirm_windows": 2,  # fenêtres de suite avec des mots nouveaux pour interrompre
    },
    "wake_word": {
        "enabled": False,
        "words": ["sibo", "sibô", "cibo", "sybo", "siebo", "seebo", "sebo", "sibeau", "si bo", "ultron", "j-one", "j one", "jone"],
        "session_timeout_s": 30.0,
    },
    "llm": {
        "system_prompt_file": "prompts/system_prompt_fr.txt",
        "history_max_turns": 10,
        "max_sentences": 3,
        "first_clause_chars": 30,
        "cloud": {
            "enabled": True,
            "provider": "claude",  # claude | groq (essais sans clé Anthropic)
            "model": "claude-haiku-5-5",
            "max_tokens": 300,
            "effort": "low",
            "disable_thinking": True,
            "connect_timeout_s": 2.0,
            "first_token_timeout_s": 3.0,
            "retry_cooldown_s": 30.0,
            "groq": {
                "model": "qwen/qwen3.8-27b",
                "reasoning_effort": "none",
            },
        },
        "local": {
            "enabled": True,
            "host": "http://127.0.0.1:11434",
            "model": "qwen3:4b",
            "max_tokens": 200,
            "temperature": 0.7,
            "keep_alive": "30m",
            "timeout_s": 20.0,
        },
    },
    "tts": {
        "voice_model": "voices/fr_FR-tom-medium.onnx",  # voix de la langue par défaut
        "default_language": "fr",
        "voices": {"en": "voices/en_US-ryan-medium.onnx"},
        "length_scale": 1.05,
        "noise_scale": 0.95,  # variation de l'intonation (None : valeur de la voix)
        "noise_w": 1.2,  # variation du rythme (None : valeur de la voix)
        "target_dbfs": -16.0,  # niveau moyen de chaque phrase, identique pour toutes les voix
        # piper (local) | azure | elevenlabs (voix cloud, Piper en secours sans Internet)
        "backend": "elevenlabs",
        "cloud": {"timeout_s": 4.0, "connect_timeout_s": 2.0, "retry_cooldown_s": 30.0},
        "azure": {"region": "francecentral", "voice": "fr-FR-RemyMultilingualNeural",
                  "voices": {}, "rate": "0%"},
        "elevenlabs": {"voice_id": "JBFqnCBsd6RMkjVDRZzb", "model_id": "eleven_flash_v2_5", "stability": 0.4,
                       "similarity_boost": 0.75, "style": 0.2},
        "use_cuda": False,
    },
    "audio_output": {
        "backend": "g1",  # g1 | sounddevice | none
        "volume": 100,
        "app_name": "jone",
        "chunk_seconds": 1.0,
        "lead_seconds": 0.5,
        "tail_margin_s": 0.4,
    },
    "robot": {
        "network_interface": "eth0",
        "sdk_timeout_s": 10.0,
    },
    "led": {
        "backend": "g1",  # g1 | console | none
        "colors": {
            "idle": [0, 0, 0],
            "listening": [0, 255, 0],
            "thinking": [0, 0, 255],
            "speaking": [255, 255, 255],
            "error": [255, 0, 0],
        },
        "error_hold_s": 2.0,
    },
    "logging": {
        "dir": "logs",
        "level": "INFO",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_path(path: str | os.PathLike) -> Path:
    """Chemins relatifs du fichier de config = relatifs à la racine du projet."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    cfg = DEFAULTS
    # config.local.yaml (non versionné) : réglages propres à une machine, par
    # exemple Whisper sur CPU sur la Jetson, appliqués par-dessus le fichier choisi.
    for config_path in (resolve_path(path or "config.yaml"), PROJECT_ROOT / "config.local.yaml"):
        if config_path.exists():
            import yaml

            with open(config_path, encoding="utf-8") as f:
                cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg
