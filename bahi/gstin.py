"""GSTIN format, checksum and Indian GST state codes.

A GSTIN is 15 characters:  SS PPPPPPPPPP E Z C
  SS          2-digit state code (see STATES)
  PPPPPPPPPP  PAN of the business: 5 letters, 4 digits, 1 letter
  E           entity number for the same PAN in that state (1-9, then A-Z)
  Z           always 'Z' today
  C           check character: a mod-36 Luhn-style checksum over the first 14 chars
"""

from __future__ import annotations

import random
import re

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# GST state / UT codes -> name. 25 (Daman & Diu) and 28 (old Andhra Pradesh) are no longer issued.
STATES: dict[str, str] = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra", "29": "Karnataka",
    "30": "Goa", "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry",
    "35": "Andaman and Nicobar Islands", "36": "Telangana", "37": "Andhra Pradesh", "38": "Ladakh",
    "97": "Other Territory",
}

# 4th PAN character = holder type. C company, P person, F firm, H HUF, A AOP, T trust...
PAN_HOLDER_TYPES = "CPFHATBLJG"

GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def checksum_char(first14: str) -> str:
    """Check character for the first 14 characters of a GSTIN."""
    if len(first14) != 14:
        raise ValueError("need exactly 14 characters")
    total = 0
    for i, ch in enumerate(first14.upper()):
        product = CHARSET.index(ch) * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return CHARSET[(36 - total % 36) % 36]


def is_valid(gstin: str | None) -> bool:
    """Pattern + known state code + checksum."""
    if not gstin:
        return False
    g = gstin.strip().upper()
    return bool(GSTIN_RE.match(g)) and g[:2] in STATES and checksum_char(g[:14]) == g[14]


def explain(gstin: str | None) -> str | None:
    """Return a human-readable reason the GSTIN is invalid, or None if it is valid."""
    if not gstin:
        return "missing"
    g = gstin.strip().upper()
    if len(g) != 15:
        return f"length {len(g)}, expected 15"
    if not GSTIN_RE.match(g):
        return "does not match the GSTIN pattern (2 digits, PAN, entity, 'Z', check)"
    if g[:2] not in STATES:
        return f"unknown state code {g[:2]}"
    expected = checksum_char(g[:14])
    if expected != g[14]:
        # Don't say what the last character "should be": the misread is usually elsewhere (O/0, I/1, S/5), and
        # changing the last character to match would turn a caught error into a valid-looking wrong GSTIN.
        return "fails the checksum, so at least one character is misread (look for O/0, I/1, S/5, B/8)"
    return None


def random_gstin(rng: random.Random, state_code: str) -> str:
    """A syntactically valid, checksum-valid GSTIN built from a random PAN.

    The PAN is random, so it is not derived from any real business. A random collision
    with a real registration is possible in principle; the names and addresses printed
    next to it are invented, so such a collision carries no real information.
    """
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    pan = (
        "".join(rng.choice(letters) for _ in range(3))
        + rng.choice(PAN_HOLDER_TYPES)
        + rng.choice(letters)
        + f"{rng.randrange(10000):04d}"
        + rng.choice(letters)
    )
    entity = rng.choice("1111112223")  # most businesses have one registration per state
    first14 = f"{state_code}{pan}{entity}Z"
    return first14 + checksum_char(first14)
