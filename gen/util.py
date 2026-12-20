"""Random Indian-flavoured field values for synthetic documents."""
import random
import string
from datetime import date, timedelta

from faker import Faker

_fakers = {}


def faker(seed: int) -> Faker:
    f = Faker("en_IN")
    f.seed_instance(seed)
    return f


BANKS = [
    ("State Bank of India", "SBIN"), ("HDFC Bank", "HDFC"), ("ICICI Bank", "ICIC"),
    ("Axis Bank", "UTIB"), ("Kotak Mahindra Bank", "KKBK"), ("Punjab National Bank", "PUNB"),
    ("Bank of Baroda", "BARB"), ("Canara Bank", "CNRB"), ("Union Bank of India", "UBIN"),
    ("IndusInd Bank", "INDB"), ("Yes Bank", "YESB"), ("IDFC FIRST Bank", "IDFB"),
    ("Federal Bank", "FDRL"),
]
CARDS = ["Platinum", "Signature", "Rewards", "Millennia", "Regalia", "Coral", "SimplyCLICK",
         "Ace", "Neo", "Elite", "Titanium", "Select"]
CITIES = [("Mumbai", "Maharashtra", "MH", "27"), ("Pune", "Maharashtra", "MH", "27"),
          ("Bengaluru", "Karnataka", "KA", "29"), ("Chennai", "Tamil Nadu", "TN", "33"),
          ("Hyderabad", "Telangana", "TS", "36"), ("New Delhi", "Delhi", "DL", "07"),
          ("Kolkata", "West Bengal", "WB", "19"), ("Ahmedabad", "Gujarat", "GJ", "24"),
          ("Jaipur", "Rajasthan", "RJ", "08"), ("Lucknow", "Uttar Pradesh", "UP", "09"),
          ("Indore", "Madhya Pradesh", "MP", "23"), ("Kochi", "Kerala", "KL", "32"),
          ("Chandigarh", "Chandigarh", "CH", "04"), ("Patna", "Bihar", "BR", "10")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
MON3 = [m[:3] for m in MONTHS]


class R:
    """Seeded helper bundling random + faker."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.f = faker(seed)

    # basic
    def choice(self, xs):
        return self.r.choice(xs)

    def chance(self, p):
        return self.r.random() < p

    def randint(self, a, b):
        return self.r.randint(a, b)

    def digits(self, n):
        return "".join(self.r.choice(string.digits) for _ in range(n))

    def letters(self, n):
        return "".join(self.r.choice(string.ascii_uppercase) for _ in range(n))

    def shuffle(self, xs):
        xs = list(xs)
        self.r.shuffle(xs)
        return xs

    def sample(self, xs, k):
        return self.r.sample(list(xs), min(k, len(xs)))

    # people / places
    def name(self):
        return self.f.name().replace("Dr. ", "").replace("Mr. ", "").replace("Ms. ", "")

    def male_name(self):
        return self.f.name_male().replace("Dr. ", "").replace("Mr. ", "")

    def company(self, kind=None):
        base = self.f.last_name() + " " + self.choice(
            ["Technologies", "Infra", "Textiles", "Pharma", "Logistics", "Foods", "Engineering",
             "Solutions", "Industries", "Traders", "Agro", "Exports", "Builders", "Retail"])
        kind = kind or self.choice(["Private Limited", "Private Limited", "Limited", "Pvt. Ltd."])
        return f"{base} {kind}"

    def city(self):
        return self.choice(CITIES)

    def address(self, city=None):
        c = city or self.city()
        line = f"{self.randint(1, 999)}, {self.f.street_name()}, {self.f.street_name()} Nagar"
        return f"{line}, {c[0]}, {c[1]} - {self.randint(110001, 799999)}"

    def bank(self):
        return self.choice(BANKS)

    # dates
    def date(self, y0=2015, y1=2024):
        d0 = date(y0, 1, 1)
        return d0 + timedelta(days=self.randint(0, (date(y1, 12, 28) - d0).days))

    def dob(self):
        return self.date(1960, 2000)

    def fmt_date(self, d, style=None):
        style = style if style is not None else self.randint(0, 3)
        if style == 0:
            return d.strftime("%d/%m/%Y")
        if style == 1:
            return d.strftime("%d-%b-%Y")
        if style == 2:
            return d.strftime("%d.%m.%Y")
        return d.strftime("%d %B %Y")

    # money
    def amount(self, lo, hi, decimals=True):
        return inr(self.r.uniform(lo, hi), decimals)

    # identifiers
    def pan(self, kind="P"):
        return self.letters(3) + kind + self.letters(1) + self.digits(4) + self.letters(1)

    def aadhaar(self):
        base = str(self.randint(2, 9)) + self.digits(10)
        num = base + verhoeff_check(base)
        return f"{num[:4]} {num[4:8]} {num[8:]}"

    def ifsc(self, code):
        return f"{code}0{self.digits(6)}"

    def account(self):
        return self.digits(self.choice([11, 12, 14, 15, 16]))

    def card_masked(self):
        return f"{self.choice(['4375', '5241', '4386', '6528', '4147', '5176'])} XXXX XXXX {self.digits(4)}"

    def gstin(self, state_code="27", pan=None):
        pan = pan or self.pan("C")
        return f"{state_code}{pan}{self.randint(1, 9)}Z{self.choice(string.digits + string.ascii_uppercase)}"

    def cin(self, state="MH"):
        return (self.choice(["U", "L"]) + self.digits(5) + state + str(self.randint(1995, 2022))
                + self.choice(["PTC", "PLC"]) + self.digits(6))

    def din(self):
        return self.digits(8)

    def passport_no(self):
        return self.letters(1) + self.digits(7)

    def epic(self):
        return self.letters(3) + self.digits(7)

    def dl_no(self, st="MH"):
        return f"{st}{self.digits(2)} {self.randint(2000, 2022)}{self.digits(7)}"


def inr(x, decimals=True):
    """Indian digit grouping: 12,34,567.89"""
    neg = x < 0
    x = abs(x)
    whole = int(x)
    frac = f"{x - whole:.2f}"[1:]
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    out = s + (frac if decimals else "")
    return ("-" if neg else "") + out


# Verhoeff checksum (used by Aadhaar numbers)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_check(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0
