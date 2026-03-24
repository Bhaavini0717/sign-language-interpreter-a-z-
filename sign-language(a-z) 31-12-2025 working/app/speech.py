import pyttsx3
import threading

engine = pyttsx3.init()
engine.setProperty("rate", 160)   # speech speed
engine.setProperty("volume", 1.0)

_last_spoken = None

def speak_text(text):
    """
    Speaks text only when it changes
    (prevents repeating the same letter continuously)
    """
    global _last_spoken

    if text == _last_spoken:
        return

    _last_spoken = text

    def _speak():
        engine.say(text)
        engine.runAndWait()

    # Run in a separate thread so video does not freeze
    threading.Thread(target=_speak, daemon=True).start()
