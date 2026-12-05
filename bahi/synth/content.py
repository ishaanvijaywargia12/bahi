"""Invoice *content* generator: produces the ground-truth dict plus display-only extras.

All names, addresses and GSTINs are invented. Item HSN/SAC codes and GST rates follow the
common real-world pairing (e.g. HSN 8471 laptops at 18 %) so the model learns plausible
combinations, but nothing is copied from a real invoice.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from bahi.gstin import STATES, random_gstin

# (description variants, HSN/SAC, GST %, unit, (min rate, max rate))
CATALOG: list[tuple[list[str], str, float, str, tuple[float, float]]] = [
    (["Basmati Rice 25kg Bag", "Rice (Branded) 10 KG", "Sona Masoori Rice 26kg"], "1006", 5, "BAG", (650, 2600)),
    (["Toor Dal", "Moong Dal Yellow", "Chana Dal 1kg Pkt"], "0713", 5, "KG", (90, 180)),
    (["Refined Sunflower Oil 1L", "Mustard Oil 15 Ltr Tin", "Groundnut Oil 5L"], "1512", 5, "NOS", (140, 2400)),
    (["Sugar M-30", "Jaggery Powder 1kg"], "1701", 5, "KG", (38, 95)),
    (["Tea Dust CTC 1kg", "Instant Coffee 200g Jar"], "0902", 5, "PKT", (180, 650)),
    (["Biscuits Assorted Carton", "Namkeen Mixture 1kg", "Rusk Toast 300g"], "1905", 18, "CTN", (240, 1450)),
    (["Bathing Soap 100g x 4", "Detergent Powder 4kg", "Dishwash Bar 200g"], "3401", 18, "PCS", (35, 520)),
    (["Toothpaste 150g", "Hair Oil 300ml"], "3306", 18, "PCS", (60, 240)),
    (["Cotton Shirting Fabric", "Polyester Saree", "Cotton Kurta"], "5208", 5, "MTR", (110, 1250)),
    (["Men's Formal Shirt", "Kids T-Shirt Pack of 3", "Ladies Leggings"], "6205", 12, "PCS", (299, 1499)),
    (["Leather Shoes Pair", "Sports Shoes", "Rubber Chappal"], "6403", 18, "PAIR", (199, 2999)),
    (["PVC Pipe 1 inch 3m", "CPVC Elbow 3/4\"", "Ball Valve 1/2\""], "3917", 18, "NOS", (45, 680)),
    (["Cement OPC 53 Grade 50kg", "PPC Cement Bag"], "2523", 28, "BAG", (340, 450)),
    (["TMT Bar 12mm", "Binding Wire 18G"], "7214", 18, "KG", (58, 95)),
    (["Wall Putty 40kg", "Emulsion Paint 20L", "Primer White 4L"], "3209", 18, "NOS", (650, 6800)),
    (["LED Bulb 9W", "LED Tube Light 20W", "Ceiling Fan 1200mm"], "8539", 18, "NOS", (65, 2450)),
    (["Copper Wire 1.5 sq mm 90m", "MCB 32A Double Pole", "Modular Switch 6A"], "8544", 18, "NOS", (28, 2900)),
    (["Laptop 14\" i5 16GB", "Wireless Mouse", "USB Keyboard", "Laser Printer"], "8471", 18, "NOS", (450, 72000)),
    (["Smartphone 128GB", "Mobile Charger 20W", "Earphones Wired"], "8517", 18, "NOS", (199, 28999)),
    (["A4 Copier Paper 75 GSM Ream", "Ball Pen Box of 10", "Long Notebook 200pg"], "4802", 12, "NOS", (60, 330)),
    (["Printed Books - Textbook", "Exercise Notebook"], "4901", 0, "NOS", (90, 650)),
    (["Fresh Vegetables Assorted", "Onion", "Potato"], "0703", 0, "KG", (18, 60)),
    (["Milk Full Cream 1L"], "0401", 0, "LTR", (54, 72)),
    (["Paneer 1kg", "Butter 500g", "Ghee 1 Ltr"], "0406", 12, "NOS", (240, 650)),
    (["Ayurvedic Medicine Syrup", "Paracetamol 650 Strip", "Pain Relief Gel"], "3004", 12, "STRIP", (18, 240)),
    (["Steel Almirah 4 Door", "Office Chair Revolving", "Plastic Chair"], "9403", 18, "NOS", (450, 14500)),
    (["Pressure Cooker 5L", "Steel Utensil Set", "Non-Stick Tawa"], "7323", 12, "NOS", (380, 2400)),
    (["Two Wheeler Tyre 90/90", "Engine Oil 1L", "Brake Pad Set"], "4011", 28, "NOS", (290, 2600)),
    (["Air Conditioner 1.5 Ton", "Refrigerator 240L"], "8415", 28, "NOS", (24000, 42000)),
    (["Gold Jewellery 22K (per g)", "Silver Coin 10g"], "7113", 3, "GM", (950, 7200)),
    # services (SAC)
    (["Consultancy Charges", "Professional Fees - Audit", "Tax Filing Services"], "998222", 18, "NOS", (2500, 45000)),
    (["Transportation Charges", "Freight Charges"], "996511", 5, "TRIP", (800, 18000)),
    (["Software Development Services", "Website Maintenance (Monthly)"], "998314", 18, "HRS", (900, 3500)),
    (["Repair & Maintenance Service", "AMC Charges - AC"], "998719", 18, "NOS", (450, 9000)),
    (["Room Rent", "Banquet Hall Booking"], "996311", 12, "DAYS", (1100, 22000)),
    (["Catering Services", "Restaurant Food Bill"], "996331", 5, "PLATE", (120, 650)),
    (["Courier Charges"], "996812", 18, "NOS", (60, 950)),
    (["Advertising - Hoarding Rent", "Printing Charges"], "998361", 18, "NOS", (1500, 38000)),
]

SURNAMES = ["Sharma", "Patel", "Iyer", "Reddy", "Naidu", "Gupta", "Agarwal", "Mehta", "Shah", "Rao", "Nair",
            "Menon", "Kulkarni", "Deshpande", "Joshi", "Singh", "Chauhan", "Yadav", "Das", "Banerjee",
            "Mukherjee", "Ghosh", "Pillai", "Kumar", "Verma", "Jain", "Bansal", "Goel", "Khan", "Siddiqui",
            "Fernandes", "D'Souza", "Hegde", "Shetty", "Gowda", "Bhat", "Patil", "Pawar", "Thakur", "Saini"]
PREFIXES = ["Shree", "Sri", "Shri", "New", "Om", "Jai", "Maa", "Sai", "Balaji", "Ganesh", "Laxmi", "Annapurna",
            "Royal", "National", "Bharat", "Global", "Sunrise", "Krishna", "Vinayaka", "Ambika", "Mahalaxmi"]
TRADES = ["Traders", "Enterprises", "Stores", "Agencies", "General Stores", "Hardware", "Electricals",
          "Textiles", "Distributors", "Kirana", "Medicals", "Furnishers", "Steel Centre", "Provisions",
          "Mobiles", "Computers", "Paints", "Sales Corporation", "Infotech", "Associates", "Services",
          "Logistics", "Caterers", "Industries"]
SUFFIXES = ["", "", "", "", " Pvt Ltd", " Private Limited", " LLP", " & Co.", " & Sons", " (India) Pvt. Ltd."]

CITIES: dict[str, list[tuple[str, str]]] = {
    "29": [("Bengaluru", "560"), ("Mysuru", "570"), ("Hubballi", "580"), ("Mangaluru", "575")],
    "27": [("Mumbai", "400"), ("Pune", "411"), ("Nagpur", "440"), ("Nashik", "422")],
    "33": [("Chennai", "600"), ("Coimbatore", "641"), ("Madurai", "625")],
    "07": [("New Delhi", "110"), ("Delhi", "110")],
    "24": [("Ahmedabad", "380"), ("Surat", "395"), ("Vadodara", "390"), ("Rajkot", "360")],
    "36": [("Hyderabad", "500"), ("Warangal", "506")],
    "09": [("Lucknow", "226"), ("Kanpur", "208"), ("Noida", "201"), ("Varanasi", "221")],
    "19": [("Kolkata", "700"), ("Howrah", "711"), ("Siliguri", "734")],
    "08": [("Jaipur", "302"), ("Jodhpur", "342"), ("Udaipur", "313")],
    "32": [("Kochi", "682"), ("Thiruvananthapuram", "695"), ("Kozhikode", "673")],
    "06": [("Gurugram", "122"), ("Faridabad", "121")],
    "03": [("Ludhiana", "141"), ("Amritsar", "143")],
    "23": [("Indore", "452"), ("Bhopal", "462")],
    "37": [("Visakhapatnam", "530"), ("Vijayawada", "520")],
    "21": [("Bhubaneswar", "751"), ("Cuttack", "753")],
    "10": [("Patna", "800")],
    "30": [("Panaji", "403"), ("Margao", "403")],
    "18": [("Guwahati", "781")],
    "05": [("Dehradun", "248")],
    "02": [("Shimla", "171")],
    "04": [("Chandigarh", "160")],
    "34": [("Puducherry", "605")],
    "20": [("Ranchi", "834")],
    "22": [("Raipur", "492")],
    "01": [("Srinagar", "190"), ("Jammu", "180")],
}
# weight towards states with more registered businesses
STATE_WEIGHTS = {"27": 10, "29": 9, "33": 8, "07": 7, "24": 7, "09": 6, "36": 5, "19": 5, "08": 4, "32": 4,
                 "06": 4, "03": 3, "23": 3, "37": 3, "21": 2, "10": 2, "30": 1, "18": 1, "05": 1, "02": 1,
                 "04": 1, "34": 1, "20": 1, "22": 1, "01": 1}
STREETS = ["MG Road", "Station Road", "Main Bazaar", "Gandhi Nagar", "Industrial Area Phase II", "Market Yard",
           "Nehru Street", "1st Cross, 2nd Main", "Ring Road", "Old Market", "Sector 18", "Anna Salai",
           "Linking Road", "Park Street", "Civil Lines", "Shivaji Nagar", "Ashok Nagar", "Laxmi Road",
           "APMC Yard", "Opp. Bus Stand", "Near Railway Station", "Kamaraj Road", "SG Highway"]
BUILDINGS = ["Shop No. {n}", "#{n}", "No. {n}", "Plot {n}", "Unit {n}, {b}", "{n}/{m}", "Ground Floor, {b}"]
BUILDING_NAMES = ["Krishna Complex", "Sai Plaza", "Laxmi Towers", "Commerce House", "Trade Centre",
                  "Ganesh Arcade", "Royal Chambers"]


def company_name(rng: random.Random) -> str:
    style = rng.random()
    if style < 0.4:
        base = f"{rng.choice(PREFIXES)} {rng.choice(TRADES)}"
    elif style < 0.75:
        base = f"{rng.choice(SURNAMES)} {rng.choice(TRADES)}"
    else:
        base = f"{rng.choice(PREFIXES)} {rng.choice(SURNAMES)} {rng.choice(TRADES)}"
    return base + rng.choice(SUFFIXES)


def address(rng: random.Random, state: str) -> list[str]:
    city, pin3 = rng.choice(CITIES[state])
    bld = rng.choice(BUILDINGS).format(n=rng.randint(1, 450), m=rng.randint(1, 30), b=rng.choice(BUILDING_NAMES))
    pin = f"{pin3}{rng.randint(0, 99):03d}"
    return [f"{bld}, {rng.choice(STREETS)}", f"{city} - {pin}", f"{STATES[state]}"]


def phone(rng: random.Random) -> str:
    return f"+91 {rng.choice('6789')}{rng.randint(0, 999999999):09d}"


def invoice_number(rng: random.Random, d: date) -> str:
    fy = d.year if d.month >= 4 else d.year - 1
    fy_s = f"{fy % 100:02d}-{(fy + 1) % 100:02d}"
    fy_l = f"{fy}-{(fy + 1) % 100:02d}"
    n = rng.randint(1, 4999)
    prefix = "".join(rng.choice("ABCDEFGHJKLMNPRSTV") for _ in range(rng.randint(1, 3)))
    return rng.choice([
        f"INV/{fy_l}/{n:04d}", f"{prefix}/{fy_s}/{n}", f"GST-{n:05d}", f"{prefix}-{n:04d}", f"{n}",
        f"TI/{n:03d}/{fy_s}", f"{prefix}{fy % 100:02d}{n:04d}", f"BILL-{n}",
    ])


def r2(x: float) -> float:
    """Round half up to 2 decimals (what billing software does), avoiding float banker's rounding."""
    return float(f"{x + (1e-9 if x >= 0 else -1e-9):.2f}")


@dataclass
class InvoiceContent:
    gt: dict[str, Any]                           # ground truth in schema form
    extra: dict[str, Any] = field(default_factory=dict)   # display-only (addresses, units, phone...)


def make_invoice(rng: random.Random, *, b2c_prob: float = 0.2, inter_state_prob: float = 0.35,
                 service_only_prob: float = 0.12) -> InvoiceContent:
    states = list(STATE_WEIGHTS)
    weights = list(STATE_WEIGHTS.values())
    seller_state = rng.choices(states, weights)[0]
    inter = rng.random() < inter_state_prob
    buyer_state = rng.choices([s for s in states if s != seller_state])[0] if inter else seller_state
    b2c = rng.random() < b2c_prob

    d = date(2019, 4, 1) + timedelta(days=rng.randint(0, (date(2026, 11, 30) - date(2019, 4, 1)).days))

    services = [c for c in CATALOG if len(c[1]) == 6]
    goods = [c for c in CATALOG if len(c[1]) != 6]
    pool = services if rng.random() < service_only_prob else (goods if rng.random() < 0.75 else CATALOG)
    n_items = rng.choices([1, 2, 3, 4, 5, 6, 7, 8], [10, 16, 18, 16, 13, 10, 9, 8])[0]
    entries = rng.sample(pool, k=min(n_items, len(pool)))

    items, extra_items = [], []
    for names, hsn, gst, unit, (lo, hi) in entries:
        if rng.random() < 0.3 and len(hsn) == 4:  # some invoices print 6/8-digit HSN
            hsn = hsn + f"{rng.randint(10, 99)}" + (f"{rng.randint(10, 99)}" if rng.random() < 0.5 else "")
        rate = r2(rng.uniform(lo, hi)) if rng.random() < 0.6 else float(round(rng.uniform(lo, hi)))
        qty = (rng.choice([1, 1, 1, 2]) if rate > 5000 else rng.choice([1, 2, 3, 4, 5, 6, 10, 12, 20, 24, 25, 50]))
        if unit in ("KG", "MTR", "LTR", "GM", "HRS") and rng.random() < 0.3:
            qty = rng.choice([0.5, 1.5, 2.5, 7.5, 12.5])
        taxable = r2(qty * rate)
        items.append({"description": rng.choice(names), "hsn": hsn, "qty": qty, "rate": rate,
                      "gst_rate": float(gst), "taxable_value": taxable})
        extra_items.append({"unit": unit})

    taxable_total = r2(sum(i["taxable_value"] for i in items))
    if inter:
        igst = r2(sum(i["taxable_value"] * i["gst_rate"] / 100 for i in items))
        cgst = sgst = 0.0
    else:
        cgst = r2(sum(i["taxable_value"] * i["gst_rate"] / 200 for i in items))
        sgst = cgst
        igst = 0.0
    exact = r2(taxable_total + cgst + sgst + igst)
    if rng.random() < 0.7:  # most bills round to the rupee
        grand = float(round(exact))
        round_off = r2(grand - exact)
    else:
        grand, round_off = exact, 0.0

    seller_name = company_name(rng)
    buyer_name = (rng.choice(["Cash", None, f"{rng.choice(['Mr.', 'Ms.', ''])} {rng.choice(SURNAMES)}".strip()])
                  if b2c else company_name(rng))
    gt = {
        "seller_name": seller_name,
        "seller_gstin": random_gstin(rng, seller_state),
        "buyer_name": buyer_name,
        "buyer_gstin": None if b2c else random_gstin(rng, buyer_state),
        "invoice_number": invoice_number(rng, d),
        "invoice_date": d.isoformat(),
        "place_of_supply": buyer_state,
        "items": items,
        "taxable_total": taxable_total,
        "cgst": cgst, "sgst": sgst, "igst": igst,
        "round_off": round_off,
        "grand_total": grand,
    }
    extra = {
        "seller_address": address(rng, seller_state),
        "buyer_address": address(rng, buyer_state),
        "seller_phone": phone(rng),
        "items": extra_items,
        "inter_state": inter,
        "b2c": b2c,
        "exact_total": exact,
    }
    return InvoiceContent(gt=gt, extra=extra)


# ---------- amount in words, Indian numbering ----------

_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _two(n: int) -> str:
    return _ONES[n] if n < 20 else (_TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else ""))


def _three(n: int) -> str:
    h, rest = divmod(n, 100)
    return ((_ONES[h] + " Hundred" + (" " if rest else "")) if h else "") + (_two(rest) if rest else "")


def amount_in_words(amount: float) -> str:
    rupees = int(amount)
    paise = int(round((amount - rupees) * 100))
    parts = []
    crore, rupees = divmod(rupees, 10_000_000)
    lakh, rupees = divmod(rupees, 100_000)
    thousand, rupees = divmod(rupees, 1000)
    if crore:
        parts.append(_three(crore) + " Crore")
    if lakh:
        parts.append(_two(lakh) + " Lakh")
    if thousand:
        parts.append(_two(thousand) + " Thousand")
    if rupees:
        parts.append(_three(rupees))
    words = "Rupees " + (" ".join(parts) if parts else "Zero")
    if paise:
        words += " and " + _two(paise) + " Paise"
    return words + " Only"


def inr(x: float, decimals: int = 2) -> str:
    """Indian digit grouping: 12,34,567.89"""
    neg = x < 0
    s = f"{abs(x):.{decimals}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + (("." + frac) if frac else "")
