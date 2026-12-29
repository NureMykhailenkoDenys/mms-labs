import re

ROOMS = {"кухн": "кухня", "спальн": "спальня", "вітальн": "вітальня", "зал": "вітальня",
         "коридор": "коридор", "ванн": "ванна"}
DEVICES = {"світл": "світло", "ламп": "світло", "штор": "штори", "жалюз": "штори", "двер": "двері",
           "замок": "двері", "кондиціонер": "кондиціонер", "чайник": "чайник", "розетк": "розетка"}
ON = ("увімкн", "ввімкн", "включ", "запал")
OFF = ("вимкн", "виключ", "погас")
OPEN = ("відкри", "відчин", "підніми", "розблок")
CLOSE = ("закри", "зачин", "опусти", "заблок")
NUMBERS = {"п'ятнадцять": 15, "шістнадцять": 16, "сімнадцять": 17, "вісімнадцять": 18, "дев'ятнадцять": 19,
           "двадцять п'ять": 25, "двадцять чотири": 24, "двадцять три": 23, "двадцять два": 22,
           "двадцять один": 21, "двадцять": 20}


def find(text, table):
    return next((name for stem, name in table.items() if re.search(rf"\b{stem}", text)), None)


def parse(text):
    t = text.lower().replace("’", "'").replace("ʼ", "'")
    room, device = find(t, ROOMS), find(t, DEVICES)
    if re.search(r"температур|градус|тепл|холодн", t):
        number = re.search(r"\b(\d{2})\b", t)
        value = int(number.group(1)) if number else next((v for k, v in NUMBERS.items() if k in t), None)
        return {"device": "температура", "room": room, "action": "встановити" if value else "запит", "value": value}
    for words, action in ((ON, "увімкнути"), (OFF, "вимкнути"), (OPEN, "відкрити"), (CLOSE, "закрити")):
        if any(re.search(rf"\b{w}", t) for w in words) and device:
            return {"device": device, "room": room, "action": action, "value": None}
    return None


class Home:
    SAFE_RANGE = (15, 28)

    def __init__(self):
        self.state = {}
        self.temperature = 21

    def execute(self, text, confirmed=False):
        c = parse(text)
        if c is None:
            return "Команду не розпізнано. Приклад: «увімкни світло на кухні»."
        place = f" ({c['room']})" if c["room"] else ""
        if c["device"] == "температура":
            if c["value"] is None:
                return f"Зараз встановлено {self.temperature} °C."
            lo, hi = self.SAFE_RANGE
            if not lo <= c["value"] <= hi:
                return f"Допустимі значення від {lo} до {hi} °C."
            self.temperature = c["value"]
            return f"Температура{place}: {c['value']} °C."
        if c["device"] == "двері" and c["action"] == "відкрити" and not confirmed:
            return "Відкривання дверей потребує підтвердження в застосунку."
        self.state[c["device"], c["room"]] = c["action"]
        return f"Виконано: {c['device']}{place} – {c['action']}."
