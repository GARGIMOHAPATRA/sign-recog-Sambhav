"""Offline, non-blocking Text-to-Speech (TTS) engine for real-time ISL recognition.

Uses Windows built-in SAPI5 voices via pyttsx3 (100% offline, zero internet required).
Supports:
  - Immediate word speaking with consecutive-duplicate suppression
  - Sentence-level auto-speak after a signing pause (configurable idle seconds)
  - Manual Speak Sentence & instant Stop Speech controls
  - Dedicated background thread so video FPS is never blocked
"""

from __future__ import annotations

import queue
import threading
import time
from typing import List, Optional


class OfflineTTSEngine:
    """Thread-safe offline TTS queue with deduplication and phrase buffering."""

    def __init__(
        self,
        enabled: bool = True,
        sentence_mode: bool = False,
        phrase_pause_sec: float = 2.0,
        repeat_cooldown_sec: float = 2.5,
        rate: int = 142,
        volume: float = 1.0,
    ):
        self.enabled = bool(enabled)
        self.sentence_mode = bool(sentence_mode)
        self.phrase_pause_sec = float(phrase_pause_sec)
        self.repeat_cooldown_sec = float(repeat_cooldown_sec)
        self.rate = int(rate)
        self.volume = float(volume)

        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=20)
        self._stop_event = threading.Event()
        self._shutdown = False
        self._lock = threading.Lock()
        self._active_engine = None
        self._available = False
        self._last_spoken_text = ""
        self._last_spoken_time = 0.0
        self._phrase_words: List[str] = []
        self._last_word_time = 0.0
        self.spoken_history: List[str] = []

        self._backend = "none"
        self._ready = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="ISL-TTS", daemon=True)
        self._worker.start()

    @property
    def available(self) -> bool:
        return self._available

    def wait_ready(self, timeout: float = 3.0) -> bool:
        self._ready.wait(timeout=timeout)
        return self._available

    def _pick_sapi_voice(self, sapi) -> None:
        """Select the warmest female / Indian-English voice available offline."""
        try:
            voices = sapi.GetVoices()
            preferred_tokens = ("heera", "neerja", "priya", "veena", "india", "zira", "aria", "eva")
            best = None
            best_rank = 999
            for i in range(voices.Count):
                v = voices.Item(i)
                desc = str(v.GetDescription()).lower()
                gender = ""
                try:
                    gender = str(v.GetAttribute("Gender")).lower()
                except Exception:
                    pass
                rank = 999
                for idx, tok in enumerate(preferred_tokens):
                    if tok in desc:
                        rank = idx
                        break
                if rank == 999 and gender == "female":
                    rank = 50
                if rank < best_rank:
                    best_rank = rank
                    best = v
            if best is not None:
                sapi.Voice = best
                self.voice_name = str(best.GetDescription())
            else:
                self.voice_name = "default"
        except Exception:
            self.voice_name = "default"

    def _run_loop(self) -> None:
        engine = None
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
        except Exception:
            pass

        # Prefer Windows native SAPI5 for instant non-blocking Stop Speech (SVSFPurgeBeforeSpeak)
        try:
            import win32com.client  # type: ignore

            sapi = win32com.client.Dispatch("SAPI.SpVoice")
            self._pick_sapi_voice(sapi)
            sapi.Rate = max(-10, min(10, int(round((self.rate - 175) / 18))))
            sapi.Volume = 100
            self._active_engine = sapi
            self._backend = "sapi5"
            self._available = True
        except Exception:
            try:
                import pyttsx3

                engine = pyttsx3.init()
                try:
                    for v in engine.getProperty("voices"):
                        if any(k in v.name.lower() for k in ("heera", "neerja", "zira", "female")):
                            engine.setProperty("voice", v.id)
                            break
                except Exception:
                    pass
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", 1.0)
                self._active_engine = engine
                self._backend = "pyttsx3"
                self._available = True
            except Exception:
                self._available = False
                self._ready.set()
                return

        self._ready.set()

        while not self._shutdown:
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if text is None:
                break
            if self._stop_event.is_set():
                self._stop_event.clear()
                continue
            try:
                if self._backend == "sapi5":
                    # 1 = SVSFlagsAsync, 2 = SVSFPurgeBeforeSpeak
                    self._active_engine.Speak(text, 1)
                else:
                    engine.say(text)
                    engine.runAndWait()
            except Exception:
                pass

        try:
            if self._backend == "sapi5" and self._active_engine is not None:
                self._active_engine.Speak("", 2)
            elif engine is not None:
                engine.stop()
        except Exception:
            pass

    def _enqueue(self, text: str, force: bool = False) -> bool:
        clean = " ".join(text.strip().split())
        if not clean:
            return False
        now = time.time()
        with self._lock:
            if not force:
                same = clean.lower() == self._last_spoken_text.lower()
                if same and (now - self._last_spoken_time) < self.repeat_cooldown_sec:
                    return False
            self._last_spoken_text = clean
            self._last_spoken_time = now
            self.spoken_history.append(clean)
            if len(self.spoken_history) > 50:
                self.spoken_history = self.spoken_history[-50:]

        self._stop_event.clear()
        try:
            self._queue.put_nowait(clean)
        except queue.Full:
            # Drop oldest queued utterance to keep real-time speech snappy
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(clean)
            except Exception:
                return False
        return True

    def on_sign_emitted(self, label: str, timestamp: Optional[float] = None) -> Optional[str]:
        """Handle a newly emitted sign label. Returns text queued for speech, if any."""
        now = time.time() if timestamp is None else float(timestamp)
        clean = label.replace("_", " ").strip()
        if not clean:
            return None

        # Always track phrase words so manual "Speak Sentence" works anytime
        if not self._phrase_words or self._phrase_words[-1].lower() != clean.lower():
            self._phrase_words.append(clean)
        self._last_word_time = now

        if not self.enabled or self.sentence_mode:
            return None

        if self._enqueue(clean):
            return clean
        return None

    def tick(self, timestamp: Optional[float] = None) -> Optional[str]:
        """Call periodically to auto-speak buffered phrase after a signing pause."""
        if not self._phrase_words:
            return None
        now = time.time() if timestamp is None else float(timestamp)
        if (now - self._last_word_time) >= self.phrase_pause_sec:
            if self.enabled and self.sentence_mode:
                return self.speak_phrase(clear=True)
            # Clear stale phrase buffer when not in sentence mode after longer pause
            if (now - self._last_word_time) >= self.phrase_pause_sec * 2.5:
                self._phrase_words.clear()
        return None

    def speak_phrase(self, clear: bool = True, override_text: Optional[str] = None) -> Optional[str]:
        """Speak the full buffered phrase (or provided sentence text)."""
        if override_text is not None:
            phrase = override_text.replace("_", " ").strip()
        else:
            phrase = " ".join(self._phrase_words).strip()
            if clear:
                self._phrase_words.clear()
        if not phrase:
            return None
        self._enqueue(phrase, force=True)
        return phrase

    def stop_speaking(self) -> None:
        """Immediately stop current speech and flush pending utterances."""
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        eng = self._active_engine
        if eng is not None:
            try:
                if self._backend == "sapi5":
                    eng.Speak("", 2)  # SVSFPurgeBeforeSpeak stops audio instantly
                else:
                    eng.stop()
            except Exception:
                pass

    def toggle_enabled(self) -> bool:
        self.enabled = not self.enabled
        if not self.enabled:
            self.stop_speaking()
        return self.enabled

    def toggle_sentence_mode(self) -> bool:
        self.sentence_mode = not self.sentence_mode
        return self.sentence_mode

    def clear_phrase(self) -> None:
        self._phrase_words.clear()

    def close(self) -> None:
        self._shutdown = True
        self.stop_speaking()
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        self._worker.join(timeout=1.5)
