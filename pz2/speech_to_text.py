import argparse

from smart_home import Home


def local_model(size):
    import soundfile as sf
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    model = WhisperModel(size, device="cpu", compute_type="int8")

    def recognize(path):
        x, rate = sf.read(str(path), dtype="float32", always_2d=True)
        x = resample_poly(x.mean(1), 16000, rate).astype("float32")
        segments, _ = model.transcribe(x, language="uk", beam_size=5)
        return " ".join(s.text.strip() for s in segments)
    return recognize


def google(path):
    import speech_recognition as sr
    r = sr.Recognizer()
    with sr.AudioFile(str(path)) as source:
        audio = r.record(source)
    try:
        return r.recognize_google(audio, language="uk-UA")
    except sr.UnknownValueError:
        return ""


def microphone(seconds, path="mic.wav", rate=16000):
    import sounddevice as sd
    import soundfile as sf
    print(f"Говоріть, запис {seconds} с…")
    x = sd.rec(int(seconds * rate), rate, channels=1, dtype="int16")
    sd.wait()
    sf.write(path, x, rate)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Перетворення мовлення на текст")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--mic", type=float, help="записати з мікрофона, секунд")
    ap.add_argument("--engine", choices=("whisper", "google"), default="whisper")
    ap.add_argument("--model", default="small")
    ap.add_argument("--home", action="store_true", help="виконати текст як команду розумного будинку")
    a = ap.parse_args()
    recognize = google if a.engine == "google" else local_model(a.model)
    home = Home()
    for f in a.files + ([microphone(a.mic)] if a.mic else []):
        text = recognize(f)
        print(f"{f}: {text}")
        if a.home:
            print("   ", home.execute(text))
