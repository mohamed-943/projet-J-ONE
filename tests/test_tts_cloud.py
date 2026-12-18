import types

import numpy as np

from jone.tts_cloud import AzureTTS, ElevenLabsTTS


class Piper:
    default = "fr"
    voices = {"fr": None, "en": None}

    def __init__(self):
        self.calls = []

    def synthesize(self, text, language=None):
        self.calls.append((text, language))
        return b"\x01\x00" * 160


class FakeClient:
    def __init__(self, status=200, fail=False):
        self.status, self.fail, self.requests = status, fail, []

    def post(self, url, **kw):
        self.requests.append((url, kw))
        if self.fail:
            raise ConnectionError("pas d'Internet")
        tone = (3000 * np.sin(np.arange(1600) / 5)).astype(np.int16).tobytes()
        return types.SimpleNamespace(status_code=self.status, content=tone, text="erreur")


def test_azure_ssml_and_headers():
    tts = AzureTTS(Piper(), region="francecentral", voice="fr-FR-RemyMultilingualNeural", key="k")
    tts.client = FakeClient()
    pcm = tts.synthesize("Bonjour & bienvenue <Sibo>", language="en")
    url, kw = tts.client.requests[0]
    assert url == "https://francecentral.tts.speech.microsoft.com/cognitiveservices/v1"
    assert kw["headers"]["X-Microsoft-OutputFormat"] == "raw-16khz-16bit-mono-pcm"
    body = kw["content"].decode()
    assert "fr-FR-RemyMultilingualNeural" in body and "xml:lang='en-US'" in body
    assert "&amp;" in body and "&lt;Sibo&gt;" in body  # texte échappé pour le SSML
    assert len(pcm) == 3200 and tts.last_backend == "azure"


def test_elevenlabs_request():
    tts = ElevenLabsTTS(Piper(), voice_id="abc", key="k")
    tts.client = FakeClient()
    tts.synthesize("Hello", language="en")
    url, kw = tts.client.requests[0]
    assert url.endswith("/v1/text-to-speech/abc") and kw["params"]["output_format"] == "pcm_16000"
    assert kw["headers"]["xi-api-key"] == "k" and kw["json"]["language_code"] == "en"


def test_falls_back_to_piper_then_waits_before_retrying():
    piper = Piper()
    tts = AzureTTS(piper, region="westeurope", voice="v", key="k", retry_cooldown_s=30)
    tts.client = FakeClient(fail=True)
    tts.synthesize("Bonjour", language="fr")
    tts.synthesize("Encore", language="fr")
    assert piper.calls == [("Bonjour", "fr"), ("Encore", "fr")] and tts.last_backend == "piper"
    assert len(tts.client.requests) == 1  # pas de nouvel essai pendant 30 s


def test_http_error_falls_back_too():
    piper = Piper()
    tts = ElevenLabsTTS(piper, voice_id="abc", key="k")
    tts.client = FakeClient(status=401)
    tts.synthesize("Hello", language="en")
    assert piper.calls == [("Hello", "en")]


def test_switches_to_backup_key_when_quota_exhausted(monkeypatch):
    class QuotaClient(FakeClient):
        def post(self, url, **kw):
            if kw["headers"]["xi-api-key"] == "cle1":
                self.requests.append((url, kw))
                return types.SimpleNamespace(status_code=401, content=b"", text='{"code":"quota_exceeded"}')
            return super().post(url, **kw)

    monkeypatch.setenv("ELEVENLABS_API_KEY", "cle1")
    monkeypatch.setenv("ELEVENLABS_API_KEY_2", "cle2")
    piper = Piper()
    tts = ElevenLabsTTS(piper, voice_id="abc")
    tts.client = QuotaClient()
    tts.synthesize("Bonjour", language="fr")
    tts.synthesize("Encore", language="fr")
    keys = [kw["headers"]["xi-api-key"] for _, kw in tts.client.requests]
    assert keys == ["cle1", "cle2", "cle2"] and piper.calls == [] and tts.last_backend == "elevenlabs"


def test_all_keys_exhausted_falls_back_to_piper():
    piper = Piper()
    tts = ElevenLabsTTS(piper, voice_id="abc", keys=["a", "b"])
    tts.client = FakeClient(status=401)
    tts.synthesize("Bonjour", language="fr")
    assert piper.calls == [("Bonjour", "fr")] and len(tts.client.requests) == 2
