import numpy as np

from jone.audio_utils import pcm_duration_s, to_pcm16k_mono
from jone.config import DEFAULTS, load_config
from jone.conversation import Conversation
from jone.metrics import corpus_wer, percentile, wer


def test_resample_piper_rate_to_16k_mono_int16():
    sr = 22050
    t = np.arange(sr) / sr
    stereo = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.5
    pcm = to_pcm16k_mono((stereo * 32767).astype(np.int16), sr)
    assert len(pcm) == 16000 * 2  # 1 s, 2 octets par échantillon
    assert abs(pcm_duration_s(pcm) - 1.0) < 1e-6
    samples = np.frombuffer(pcm, dtype="<i2")
    assert 0.4 * 32767 < np.abs(samples).max() < 0.6 * 32767


def test_already_16k_is_untouched_in_length():
    pcm = to_pcm16k_mono(np.zeros(1600, dtype=np.int16), 16000)
    assert len(pcm) == 3200


def test_conversation_keeps_last_turns_and_only_spoken_replies():
    conv = Conversation(max_turns=4)
    for i in range(4):
        conv.commit(f"q{i}", f"r{i}")
    conv.commit("q-vide", "  ")
    assert len(conv.messages) == 8
    # 5e échange : coupe par blocs, il reste les 2 plus récents
    conv.commit("q4", "r4")
    assert [m["content"] for m in conv.messages] == ["q3", "r3", "q4", "r4"]
    assert conv.with_user("q5")[-1] == {"role": "user", "content": "q5"}
    assert len(conv.messages) == 4


def test_wer():
    assert wer("Bonjour, comment ça va ?", "bonjour comment ça va") == 0
    assert wer("le chat dort", "le chien dort") == 1 / 3
    assert wer("l'école est fermée", "l école est fermé") == 1 / 4
    assert corpus_wer([("a b c d", "a b c d"), ("e f", "e")]) == 1 / 6


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([], 90) is None


def test_config_file_matches_defaults_schema():
    cfg = load_config("config.yaml")
    for section, values in DEFAULTS.items():
        assert section in cfg
        if isinstance(values, dict):
            assert set(values) <= set(cfg[section])
    assert cfg["llm"]["cloud"]["model"] == "claude-haiku-5-5"
    assert cfg["led"]["colors"]["listening"] == [0, 255, 0]


def test_pc_config_overrides_only_what_it_sets():
    cfg = load_config("config.pc.yaml")
    assert cfg["audio_output"]["backend"] == "sounddevice"
    assert cfg["llm"]["local"]["model"] == "qwen3:4b"


def test_sdk_return_codes_as_seen_on_g1():
    from jone.robot import sdk_ok

    assert sdk_ok(0) and sdk_ok(None) and sdk_ok((0, "")) and sdk_ok((0, {"volume": 100}))
    assert not sdk_ok(3104) and not sdk_ok((3104, ""))


def test_clean_for_speech_english_symbols():
    from jone.text_utils import clean_for_speech

    assert clean_for_speech("It's 20°C and 50% humid", "en") == "It's 20 degrees Celsius and 50 percent humid"


def test_splitter_keeps_english_titles():
    from jone.text_utils import SentenceSplitter

    s = SentenceSplitter()
    assert s.feed("Ask Mr. Smith now. Ok") == ["Ask Mr. Smith now."]


def test_multivoice_falls_back_to_default_voice():
    from jone.tts import MultiVoiceTTS

    class Voice:
        def __init__(self, tag):
            self.tag = tag

        def synthesize(self, text):
            return self.tag

    tts = MultiVoiceTTS({"fr": Voice(b"fr"), "en": Voice(b"en")}, default="fr")
    assert tts.synthesize("x", language="en") == b"en"
    assert tts.synthesize("x", language="es") == b"fr"
    assert tts.synthesize("x") == b"fr"


def test_whisper_language_restricted_to_allowed(monkeypatch):
    import types

    from jone.stt import WhisperSTT

    calls = []

    class FakeModel:
        def transcribe(self, samples, language=None, **kw):
            calls.append(language)
            seg = types.SimpleNamespace(text=" Hola", avg_logprob=-0.2, no_speech_prob=0.1,
                                        compression_ratio=1.0)
            info = types.SimpleNamespace(language=language or "es", language_probability=0.6,
                                         all_language_probs=[("es", 0.6), ("en", 0.3), ("fr", 0.1)])
            return iter([seg]), info

    stt = _bare_stt(FakeModel())
    tr = stt.transcribe(np.zeros(1600, dtype=np.int16))
    assert calls == [None, "en"] and tr.language == "en"


def _bare_stt(model, detector=None):
    from jone.stt import WhisperSTT

    stt = WhisperSTT.__new__(WhisperSTT)
    stt.model, stt.detector, stt.beam_size, stt.language = model, detector, 1, None
    stt.languages, stt.default_language, stt.language_margin = ["fr", "en"], "fr", 0.65
    stt.switch_share, stt.min_switch_s, stt.prompt = 0.85, 1.5, None
    return stt


class _Model:
    """Whisper factice : renvoie les probabilités de langue données."""

    def __init__(self, probs):
        self.probs, self.calls = probs, []

    def transcribe(self, samples, language=None, **kw):
        import types

        self.calls.append(language)
        seg = types.SimpleNamespace(text=" Bonjour", avg_logprob=-0.2, no_speech_prob=0.1,
                                    compression_ratio=1.0)
        best = max(self.probs, key=self.probs.get)
        info = types.SimpleNamespace(language=language or best, language_probability=self.probs[best],
                                     all_language_probs=sorted(self.probs.items(), key=lambda kv: -kv[1]))
        return iter([seg]), info


def test_whisper_detector_then_single_pass():
    big, tiny = _Model({"en": 0.9, "fr": 0.1}), _Model({"en": 0.8, "fr": 0.1, "de": 0.1})
    tr = _bare_stt(big, detector=tiny).transcribe(np.zeros(1600, dtype=np.int16))
    assert tiny.calls == [None] and big.calls == ["en"] and tr.language == "en"


def test_whisper_hesitation_defaults_to_french():
    # en 0.33 contre fr 0.25 : part de l'anglais 0.57 < 0.65 → français
    big, tiny = _Model({"fr": 0.1}), _Model({"en": 0.33, "fr": 0.25, "nn": 0.42})
    tr = _bare_stt(big, detector=tiny).transcribe(np.zeros(1600, dtype=np.int16))
    assert big.calls == ["fr"] and tr.language == "fr"


def test_local_config_overrides(tmp_path, monkeypatch):
    import jone.config as config

    (tmp_path / "config.yaml").write_text("stt:\n  model: large-v3-turbo\n", encoding="utf-8")
    (tmp_path / "config.local.yaml").write_text("stt:\n  device: cpu\n", encoding="utf-8")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    cfg = config.load_config(tmp_path / "config.yaml")
    assert cfg["stt"]["model"] == "large-v3-turbo" and cfg["stt"]["device"] == "cpu"
    assert cfg["stt"]["languages"] == ["fr", "en"]


def _server_stt(responses):
    from jone.stt_server import WhisperServerSTT

    stt = WhisperServerSTT.__new__(WhisperServerSTT)
    stt.language, stt.languages, stt.default_language, stt.language_margin = None, ["fr", "en"], "fr", 0.65
    stt.switch_share, stt.min_switch_s, stt.prompt = 0.85, 1.5, ""
    calls = []

    def fake_request(wav, language, with_probs, audio_s=30.0, prompt_language=None):
        calls.append(language)
        return responses.pop(0)

    stt._request = fake_request
    return stt, calls


def test_whisper_server_keeps_auto_transcription_when_language_allowed():
    res = {"language": "english", "language_probabilities": {"en": 0.9, "fr": 0.05},
           "segments": [{"text": " Hello there.", "avg_logprob": -0.2, "no_speech_prob": 0.05}]}
    stt, calls = _server_stt([res])
    tr = stt.transcribe(np.zeros(1600, dtype=np.int16))
    assert calls == ["auto"] and tr.language == "en" and tr.text == "Hello there."
    assert tr.avg_logprob == -0.2 and tr.compression_ratio < 2.4


def test_whisper_server_retranscribes_in_allowed_language():
    first = {"language": "norwegian nynorsk", "language_probabilities": {"nn": 0.42, "en": 0.33, "fr": 0.25},
             "segments": [{"text": " Hei.", "avg_logprob": -0.9, "no_speech_prob": 0.3}]}
    second = {"segments": [{"text": " Bonjour.", "avg_logprob": -0.3, "no_speech_prob": 0.1}]}
    stt, calls = _server_stt([first, second])
    tr = stt.transcribe(np.zeros(1600, dtype=np.int16))
    assert calls == ["auto", "fr"] and tr.text == "Bonjour." and tr.language == "fr"


def test_whisper_server_empty_result():
    stt, _ = _server_stt([{"language_probabilities": {"fr": 0.9}, "segments": []}])
    tr = stt.transcribe(np.zeros(1600, dtype=np.int16))
    assert tr.text == "" and tr.no_speech_prob == 1.0


def test_audio_ctx_has_margin_and_bounds():
    from jone.stt_server import audio_ctx_for

    assert audio_ctx_for(2.85, 3.0, 512) == 512      # court : minimum
    assert audio_ctx_for(10.0, 3.0, 512) == 704      # (10 + 3) s × 50, arrondi à 64
    assert audio_ctx_for(40.0, 3.0, 512) == 1500     # jamais plus de 30 s


def test_whisper_server_retranscribes_when_probs_disagree_with_transcription():
    # probabilités : anglais ; mais Whisper a transcrit en chinois
    first = {"language": "chinese", "language_probabilities": {"en": 0.5, "zh": 0.3, "fr": 0.1},
             "segments": [{"text": "骨頭骨", "avg_logprob": -0.9, "no_speech_prob": 0.0}]}
    second = {"segments": [{"text": " Okay.", "avg_logprob": -0.5, "no_speech_prob": 0.0}]}
    stt, calls = _server_stt([first, second])
    tr = stt.transcribe(np.zeros(1600, dtype=np.int16))
    assert calls == ["auto", "en"] and tr.text == "Okay."


def test_filter_rejects_non_latin_script():
    from jone.stt import Transcription
    from jone.text_filter import TranscriptFilter

    f = TranscriptFilter()
    assert f.check(Transcription("骨頭骨", avg_logprob=-0.5)).reason == "écriture non latine"
    assert f.check(Transcription("Ça va très bien, merci !", avg_logprob=-0.2)).accepted


def test_collapse_repeated_sentences():
    from jone.stt_server import collapse_repeats

    assert collapse_repeats("Sibo, stop talking. Sibo, stop talking. Sibo, stop talking.") == "Sibo, stop talking."
    assert collapse_repeats("Bonjour ! Ça va ? Ça va ?") == "Bonjour ! Ça va ?"
    assert collapse_repeats("Oui. Non. Oui.") == "Oui. Non. Oui."
    assert collapse_repeats("Quelle heure est-il") == "Quelle heure est-il"


def test_conversation_language_kept_unless_clear_switch():
    from jone.stt import choose_language

    probs = {"en": 0.6, "fr": 0.3}  # anglais probable mais pas net (part 0,67)
    assert choose_language(probs, ["fr", "en"], "fr", 0.65, preferred="fr")[0] == "fr"
    assert choose_language(probs, ["fr", "en"], "fr", 0.65)[0] == "en"  # sans conversation en cours
    clear = {"en": 0.95, "fr": 0.02}
    assert choose_language(clear, ["fr", "en"], "fr", 0.65, preferred="fr")[0] == "en"
    # énoncé court : pas de changement, même net
    assert choose_language(clear, ["fr", "en"], "fr", 0.65, preferred="fr", strong=False)[0] == "fr"


def test_short_utterance_uses_conversation_language_without_detection():
    first = {"segments": [{"text": " Yeah.", "avg_logprob": -0.3, "no_speech_prob": 0.0}]}
    stt, calls = _server_stt([first])
    tr = stt.transcribe(np.zeros(8000, dtype=np.int16), prefer="fr")  # 0,5 s
    assert calls == ["fr"] and tr.language == "fr"


def test_long_utterance_can_switch_language():
    res = {"language": "english", "language_probabilities": {"en": 0.97, "fr": 0.02},
           "segments": [{"text": " Can we speak English now?", "avg_logprob": -0.2, "no_speech_prob": 0.0}]}
    stt, calls = _server_stt([res])
    tr = stt.transcribe(np.zeros(48000, dtype=np.int16), prefer="fr")  # 3 s
    assert calls == ["auto"] and tr.language == "en"


def test_prompt_per_language():
    from jone.stt import prompt_for

    p = {"fr": "Conversation avec le robot Sibo.", "en": "Conversation with the robot Sibo.", "auto": "Sibo, Sibo, Sibo."}
    assert prompt_for(p, "fr").startswith("Conversation avec")
    assert prompt_for(p, "en").startswith("Conversation with")
    assert prompt_for(p, "auto") == prompt_for(p, None) == "Sibo, Sibo, Sibo."
    assert prompt_for(p, "es") == "Sibo, Sibo, Sibo."
    assert prompt_for("", "fr") is None and prompt_for("Sibo", "en") == "Sibo"


def test_normalize_loudness_raises_quiet_voice_without_clipping():
    from jone.audio_utils import normalize_loudness

    t = np.arange(16000) / 16000
    quiet = (0.05 * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)  # environ -29 dBFS
    out = normalize_loudness(quiet, -16.0).astype(float) / 32768
    rms_db = 20 * np.log10(np.sqrt(np.mean(out ** 2)))
    assert -17.5 < rms_db < -14.5 and np.abs(out).max() <= 0.96
    loud = np.full(1000, 30000, dtype=np.int16)  # déjà fort : limité, pas saturé
    assert np.abs(normalize_loudness(loud, -6.0)).max() <= 0.96 * 32768
    assert normalize_loudness(np.zeros(100, dtype=np.int16), -16.0).max() == 0


def test_collapse_word_loop_without_punctuation():
    from jone.stt_server import collapse_repeats

    assert collapse_repeats("Sibo parle plus fort Sibo parle plus fort Sibo parle plus fort Sibo pa") == "Sibo parle plus fort"
    assert collapse_repeats("je pense donc je suis") == "je pense donc je suis"
    assert collapse_repeats("oui oui") == "oui oui"  # trop court pour être une boucle
