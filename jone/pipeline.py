"""Boucle principale : écoute → transcription → LLM → synthèse → lecture → réécoute.

Chaque étape est un module indépendant injecté dans `VoicePipeline` (ENF-08), ce
qui permet aussi de tester la boucle avec des doublures.
Une erreur sur un tour allume la LED en rouge, est journalisée, et la boucle
reprend l'écoute : le pipeline ne s'arrête jamais sur une exception (ENF-06).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from .conversation import Conversation, load_system_prompt
from .barge_in import echo_ratio
from .dialogue import CLARIFY_REPLIES, LANGUAGE_SWITCH_REPLIES, language_command
from .led import Led, State
from .llm.router import LLMRouter, NoBackendAvailable, RouteInfo
from .stt import Transcription
from .text_utils import SentenceSplitter, clean_for_speech, guess_language

log = logging.getLogger(__name__)

NO_LLM_REPLIES = {
    "fr": "Désolé, je n'arrive pas à réfléchir pour le moment. Réessayez dans un instant.",
    "en": "Sorry, I can't think right now. Please try again in a moment.",
}
EMPTY_REPLIES = {
    "fr": "Pardon, je n'ai pas compris. Pouvez-vous reformuler ?",
    "en": "Sorry, I didn't catch that. Could you say it again?",
}
# Rappel ajouté au message de l'interlocuteur : un petit LLM local suit mal la
# consigne générale « réponds dans la langue de l'interlocuteur ». Il n'est pas mis
# dans le prompt système, qui reste identique d'un tour à l'autre : Ollama réutilise
# alors son calcul du prompt et de l'historique au lieu de tout relire.
LANGUAGE_HINTS = {
    "fr": "\n\n(Réponds en français.)",
    "en": "\n\n(Answer in English.)",
}
# Transcription peu sûre (voir text_filter) : le LLM est prévenu, pour qu'il fasse
# répéter au lieu de répondre à une phrase mal reconnue.
UNCERTAIN_HINTS = {
    "fr": "\n\n(Transcription peu sûre. Réponds en français.)",
    "en": "\n\n(Uncertain transcription. Answer in English.)",
}
WARMUP_TEXTS = {"fr": "Bonjour.", "en": "Hello."}
NO_LLM_REPLY = NO_LLM_REPLIES["fr"]
EMPTY_REPLY = EMPTY_REPLIES["fr"]


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000, 1)


class VoicePipeline:
    def __init__(self, *, router: LLMRouter, conversation: Conversation, system_prompt: str,
                 tts, speaker, led: Led, exchange_log, max_sentences: int = 3,
                 tail_margin_s: float = 0.4, error_hold_s: float = 2.0,
                 mic=None, segmenter=None, stt=None, text_filter=None, wake=None,
                 speech_end_delay_s: float = 0.0, first_clause_chars: int = 0,
                 clarification: bool = True, max_clarifications: int = 1,
                 language_session_s: float = 120.0, barge_in=None, greeting: str = "",
                 clock: Callable[[], float] = time.perf_counter):
        self.router = router
        self.conversation = conversation
        self.system_prompt = system_prompt
        self.tts = tts
        self.speaker = speaker
        self.led = led
        self.exchange_log = exchange_log
        self.max_sentences = max_sentences
        self.tail_margin_s = tail_margin_s
        self.error_hold_s = error_hold_s
        self.mic = mic
        self.segmenter = segmenter
        self.stt = stt
        self.text_filter = text_filter
        self.wake = wake
        # Le VAD ne déclare la fin de parole qu'après `min_silence_ms` de silence :
        # on l'ajoute pour mesurer la latence depuis la vraie fin de parole (ENF-01).
        self.speech_end_delay_s = speech_end_delay_s
        self.first_clause_chars = first_clause_chars
        # Transcription incertaine : le robot fait répéter lui-même, au plus
        # `max_clarifications` fois de suite, puis laisse le LLM répondre.
        self.clarification = clarification
        self.max_clarifications = max_clarifications
        self._clarifications = 0
        # Langue de la conversation : gardée tant qu'on échange, oubliée après
        # `language_session_s` sans échange (une autre personne peut arriver).
        self.language_session_s = language_session_s
        self._language: str | None = None
        self._last_turn = float("-inf")
        # Interruption pendant que le robot parle (voir barge_in.py) ; après une
        # interruption, le début de la phrase entendue est rendu au découpage, et
        # la réponse coupée sert à écarter l'écho qui suivrait.
        self.barge_in = barge_in
        # Phrase dite au démarrage : sans écran ni SSH (service sibo), on sait que
        # Sibo est prêt à écouter.
        self.greeting = greeting
        self._pending_audio = None
        self._interrupted_reply: tuple[str, float] | None = None
        self.clock = clock
        self._stop = threading.Event()

    @property
    def conversation_language(self) -> str | None:
        if time.monotonic() - self._last_turn > self.language_session_s:
            return None
        return self._language

    def _set_language(self, language: str) -> None:
        self._language = language
        self._last_turn = time.monotonic()

    def warmup(self) -> None:
        """Premières inférences à vide de Whisper, de chaque voix et du LLM : sans
        cela, le premier échange paie plusieurs secondes d'initialisation."""
        if self.stt is not None and hasattr(self.stt, "warmup"):
            self.stt.warmup()
        t0 = time.perf_counter()
        for language in getattr(self.tts, "voices", {"fr": None}):
            self.tts.synthesize(WARMUP_TEXTS.get(language, "Ok."), language=language)
        log.info("Synthèse vocale préchauffée en %.1f s", time.perf_counter() - t0)
        # Le LLM lit une fois le prompt système (1,6 s pour le LLM local sur la
        # Jetson) ; les tours suivants réutilisent ce calcul. Un seul fragment suffit.
        t0 = time.perf_counter()
        stream = self.router.stream(self.system_prompt, [{"role": "user", "content": "Bonjour"}],
                                    RouteInfo())
        try:
            next(stream, None)
            log.info("LLM préchauffé en %.1f s", time.perf_counter() - t0)
        except NoBackendAvailable as exc:
            log.warning("Préchauffage du LLM impossible : %s", exc)
        finally:
            stream.close()

    # ------------------------------------------------------------------ boucle
    def run(self) -> None:
        self.mic.start()
        if self.greeting:
            self.mic.pause()
            self.speaker.begin_response()
            self.speaker.enqueue(self.tts.synthesize(self.greeting, language="fr"))
            self.speaker.wait_until_done()
            time.sleep(self.tail_margin_s)
        self._listen()
        log.info("J-ONE à l'écoute")
        try:
            while not self._stop.is_set():
                frame = self.mic.read(timeout=0.5)
                if frame is None:
                    continue
                utterance = self.segmenter.process(frame)
                if utterance is None:
                    continue
                detected_at = self.clock()
                try:
                    self.handle_utterance(utterance, detected_at)
                except Exception:
                    log.exception("Erreur pendant le traitement d'un énoncé")
                    self.speaker.stop()
                    self._show_error()
                finally:
                    self._listen()
        finally:
            self.mic.close()

    def stop(self) -> None:
        self._stop.set()

    def _listen(self) -> None:
        """Reprise de l'écoute (EF-10) : tampons vidés pour ne rien garder de la
        voix du robot, puis LED verte."""
        self.segmenter.reset()
        self.mic.resume()
        self.led.set_state(State.LISTENING)
        if self._pending_audio is not None:
            audio, self._pending_audio = self._pending_audio, None
            n = self.segmenter_frame
            for start in range(0, len(audio) - n + 1, n):
                self.segmenter.process(audio[start : start + n])

    @property
    def segmenter_frame(self) -> int:
        return getattr(self.barge_in, "frame_samples", 512)

    def _show_error(self) -> None:
        self.led.set_state(State.ERROR)
        time.sleep(self.error_hold_s)

    # ------------------------------------------------------------ un énoncé
    def handle_utterance(self, audio, detected_at: float) -> None:
        self.mic.pause()  # plus d'écoute jusqu'à la fin de la réponse (EF-10)
        self.led.set_state(State.THINKING)
        speech_end = detected_at - self.speech_end_delay_s

        session_language = self.conversation_language
        tr: Transcription = self.stt.transcribe(audio, prefer=session_language)
        record = {
            "transcription": tr.text,
            "audio_s": round(tr.audio_s, 2),
            "langue": tr.language,
            "langue_conversation": session_language,
            "stt": {"avg_logprob": round(tr.avg_logprob, 3),
                    "no_speech_prob": round(tr.no_speech_prob, 3),
                    "compression_ratio": round(tr.compression_ratio, 2)},
            "latences_ms": {"stt": round(tr.elapsed_ms, 1)},
        }

        verdict = self.text_filter.check(tr)
        if verdict.accepted and self._is_echo(tr.text):
            verdict = type(verdict)(False, verdict.text, "écho du robot")
        if not verdict.accepted:
            log.info("Transcription rejetée (%s) : %r", verdict.reason, tr.text)
            self.exchange_log.write({**record, "statut": "rejete", "motif": verdict.reason})
            return

        user_text = self.wake.admit(verdict.text, time.monotonic()) if self.wake else verdict.text
        if user_text is None:
            log.info("Pas de mot d'éveil, énoncé ignoré : %r", verdict.text)
            self.exchange_log.write({**record, "statut": "ignore", "motif": "pas de mot d'eveil"})
            return

        log.info("Utilisateur (%s%s) : %s", tr.language, ", incertain" if verdict.uncertain else "", user_text)
        language = tr.language
        requested = None if verdict.uncertain else language_command(user_text)
        if requested:
            # « Parle en anglais » : changement de langue sans LLM, confirmé dans la
            # nouvelle langue.
            language = requested
            self._clarifications = 0
            self.reply_fixed(LANGUAGE_SWITCH_REPLIES[requested], requested, record, speech_end,
                             kind="commande_langue", user_text=user_text)
        elif verdict.uncertain and self.clarification and self._clarifications < self.max_clarifications:
            self._clarifications += 1
            self.reply_fixed(CLARIFY_REPLIES.get(language, CLARIFY_REPLIES["fr"]), language,
                             {**record, "incertain": True}, speech_end, kind="clarification")
        else:
            self._clarifications = 0
            self.respond(user_text, record, speech_end, language=language, uncertain=verdict.uncertain)
        self._set_language(language)
        if self.wake:
            self.wake.mark_exchange(time.monotonic())

    def _is_echo(self, text: str) -> bool:
        """Juste après une interruption, la fin de la phrase coupée peut encore être
        captée : on l'écarte si elle reprend les mots de la réponse interrompue."""
        if not self._interrupted_reply:
            return False
        reply, at = self._interrupted_reply
        self._interrupted_reply = None
        return time.monotonic() - at < 3.0 and echo_ratio(text, reply) >= 0.8

    def _wait_playback(self, monitor) -> bool:
        """Attend la fin de la lecture ; True si l'utilisateur a interrompu."""
        if monitor is None:
            self.speaker.wait_until_done()
            return False
        while not self.speaker.wait_until_done(0.05):
            if monitor.triggered.is_set():
                break
        if monitor.triggered.is_set():
            self.speaker.stop()
            return True
        return False

    def reply_fixed(self, reply: str, language: str, record: dict, speech_end: float,
                    kind: str, user_text: str | None = None) -> str:
        """Réponse prédéfinie, sans LLM. Avec `user_text`, l'échange entre dans
        l'historique (le LLM saura qu'on a changé de langue)."""
        latencies = record.setdefault("latences_ms", {})
        self.speaker.begin_response()
        t0 = self.clock()
        pcm = self.tts.synthesize(reply, language=language)
        tts_s = self.clock() - t0
        self.led.set_state(State.SPEAKING)
        self.speaker.enqueue(pcm)
        self.speaker.wait_until_done()
        first_audio = self.speaker.first_audio_at
        time.sleep(self.tail_margin_s)
        if user_text is not None:
            self.conversation.commit(user_text + LANGUAGE_HINTS.get(language, ""), reply)
        log.info("J-ONE (%s) : %s", kind, reply)
        latencies.update({
            "tts_premiere_phrase": _ms(tts_s),
            "bout_en_bout": _ms(first_audio - speech_end) if first_audio else None,
            "total": _ms(self.clock() - speech_end),
        })
        self.exchange_log.write({**record, "statut": "ok", "reponse": reply, "voix": language,
                                 "llm": kind, "bascule": False, "erreurs_llm": [],
                                 "latences_ms": latencies})
        return reply

    # ----------------------------------------------------------- la réponse
    def respond(self, user_text: str, record: dict | None = None,
                speech_end: float | None = None, language: str = "fr",
                uncertain: bool = False) -> str:
        """Fait répondre le robot. `language` est la langue de l'interlocuteur : elle
        est rappelée au LLM et choisit les messages de secours. La voix, elle, suit
        la langue de la réponse, devinée sur sa première phrase."""
        record = dict(record or {})
        record.setdefault("transcription", user_text)
        record.setdefault("langue", language)
        record["incertain"] = uncertain
        latencies = record.setdefault("latences_ms", {})
        t_start = self.clock()
        speech_end = t_start if speech_end is None else speech_end

        self.led.set_state(State.THINKING)
        self.speaker.begin_response()
        info = RouteInfo()
        spoken: list[str] = []
        tts_first: float | None = None
        status = "ok"
        voice: str | None = None  # fixée sur la première phrase, pour toute la réponse

        def say(sentence: str, fallback: bool = False) -> None:
            nonlocal tts_first, voice
            if voice is None:
                voice = language if fallback else guess_language(sentence, default=language)
            text = clean_for_speech(sentence, voice)
            if not text:
                return
            t0 = self.clock()
            pcm = self.tts.synthesize(text, language=voice)
            if tts_first is None:
                tts_first = self.clock() - t0
                self.led.set_state(State.SPEAKING)
            self.speaker.enqueue(pcm)
            spoken.append(text)

        splitter = SentenceSplitter(first_clause_chars=self.first_clause_chars)
        # Le message est gardé tel qu'envoyé, rappel compris : l'historique du tour
        # suivant reste identique à ce qu'Ollama a déjà calculé.
        sent_text = user_text + (UNCERTAIN_HINTS if uncertain else LANGUAGE_HINTS).get(language, "")
        messages = self.conversation.with_user(sent_text)
        monitor = self.barge_in if self.mic is not None else None
        if monitor is not None:
            # Écoute pendant la réponse : l'utilisateur peut couper la parole au robot.
            self.mic.flush()
            self.mic.resume()
            monitor.start(lambda: " ".join(spoken), language)
        try:
            stream = self.router.stream(self.system_prompt, messages, info, language=language)
            try:
                for delta in stream:
                    if monitor is not None and monitor.triggered.is_set():
                        break
                    for sentence in splitter.feed(delta):
                        say(sentence)
                        if len(spoken) >= self.max_sentences:  # EF-06 : 3 phrases max
                            break
                    if len(spoken) >= self.max_sentences:
                        break
                else:
                    for sentence in splitter.flush():
                        if len(spoken) < self.max_sentences:
                            say(sentence)
            finally:
                stream.close()
        except NoBackendAvailable as exc:
            log.error("Aucun LLM disponible : %s", exc)
            status = "erreur_llm"
            say(NO_LLM_REPLIES.get(language, NO_LLM_REPLY), fallback=True)

        cut_early = monitor is not None and monitor.triggered.is_set()
        if not spoken and not cut_early:
            status = "reponse_vide" if status == "ok" else status
            voice = None
            say(EMPTY_REPLIES.get(language, EMPTY_REPLY), fallback=True)

        interrupted = self._wait_playback(monitor)
        first_audio = self.speaker.first_audio_at
        if monitor is not None:
            monitor.stop()
            self.mic.pause()
        if interrupted or cut_early:
            status = "interrompu"
            record["interruption"] = {"motif": monitor.reason, "entendu": monitor.heard}
            self._pending_audio = monitor.recent_audio(0.6)
            self._interrupted_reply = (" ".join(spoken), time.monotonic())
            log.info("Réponse interrompue (%s)", monitor.reason)
        else:
            time.sleep(self.tail_margin_s)  # écho résiduel de la pièce avant de réécouter

        if status == "erreur_llm":
            self._show_error()

        reply = " ".join(spoken)
        if status in ("ok", "interrompu") and not uncertain:
            # Un échange incertain n'entre pas dans l'historique : une phrase mal
            # reconnue ne doit pas fausser les réponses suivantes.
            self.conversation.commit(sent_text, reply)
        log.info("J-ONE (%s) : %s", info.backend or "-", reply)

        latencies.update({
            "llm_premier_jeton": _ms(info.first_token_s),
            "tts_premiere_phrase": _ms(tts_first),
            "bout_en_bout": _ms(first_audio - speech_end) if first_audio else None,
            "total": _ms(self.clock() - speech_end),
        })
        self.exchange_log.write({
            **record,
            "statut": status,
            "reponse": reply,
            "voix": voice,
            "llm": info.backend,
            "bascule": info.fallback,
            "erreurs_llm": info.errors,
            "latences_ms": latencies,
        })
        return reply
