"""Synthetic, Nepal-context teaching datasets.

IMPORTANT: every number here comes from a random generator. The column names and
rough scales are chosen to feel familiar to students in Nepal, but nothing in
these tables is a real statistic, a real person or a real business. Never quote
results from them as facts about Nepal.

Each function takes a row count and a seed, so the same call always gives the
same table. Because we wrote the rules, we also know the "right answer", which
real data never tells us. The notebooks use this to check what a model learned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import SEED


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _punch_holes(df: pd.DataFrame, columns: dict[str, float], rng) -> pd.DataFrame:
    """Blank out a share of values in some columns to imitate missing data."""
    for col, share in columns.items():
        df.loc[rng.random(len(df)) < share, col] = np.nan
    return df


def kathmandu_property(n: int = 1500, seed: int = SEED) -> pd.DataFrame:
    """House sales in the Kathmandu Valley. Target: ``price_lakh``."""
    rng = np.random.default_rng(seed)
    district = rng.choice(["Kathmandu", "Lalitpur", "Bhaktapur"], n, p=[0.5, 0.3, 0.2])
    land = np.clip(rng.lognormal(1.4, 0.4, n), 1.5, 16)
    storeys = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5], n, p=[0.08, 0.1, 0.27, 0.3, 0.17, 0.08])
    built = land * 342 * rng.uniform(0.5, 0.75, n) * storeys
    bedrooms = np.clip(np.round(built / 550 + rng.normal(0, 0.8, n)), 1, 12)
    road = rng.choice([8, 10, 13, 16, 20, 26, 33], n, p=[0.1, 0.2, 0.27, 0.18, 0.15, 0.06, 0.04])
    distance = np.clip(rng.gamma(2.0, 1.6, n), 0.1, 14)
    age = np.clip(rng.exponential(9, n), 0, 45).round()
    base = pd.Series(district).map({"Kathmandu": 48, "Lalitpur": 44, "Bhaktapur": 30}).to_numpy()
    price = land * (base + 0.9 * (road - 13)) * np.exp(-0.09 * distance) + built * 0.030 * np.exp(-0.018 * age) + 12
    price *= rng.lognormal(0, 0.12, n)
    return pd.DataFrame(
        {
            "district": district,
            "land_aana": land.round(2),
            "built_sqft": built.round(),
            "bedrooms": bedrooms.astype(int),
            "road_width_ft": road,
            "distance_ringroad_km": distance.round(2),
            "house_age_years": age.astype(int),
            "price_lakh": price.round(1),
        }
    )


def nepal_loans(n: int = 4000, seed: int = SEED) -> pd.DataFrame:
    """Retail loan applications. Target: ``default`` (1 = did not repay)."""
    rng = np.random.default_rng(seed + 1)
    employment = rng.choice(["Salaried", "Business", "Agriculture", "Foreign employment"], n, p=[0.38, 0.27, 0.2, 0.15])
    income_mu = pd.Series(employment).map({"Salaried": 10.8, "Business": 11.1, "Agriculture": 10.3, "Foreign employment": 11.2})
    income = rng.lognormal(income_mu, 0.45)
    age = np.clip(rng.normal(37, 10, n), 20, 68).round()
    amount = income * rng.uniform(3, 30, n)
    tenure = rng.choice([12, 24, 36, 48, 60], n, p=[0.2, 0.25, 0.25, 0.15, 0.15])
    rate = np.clip(rng.normal(13, 1.8, n), 8, 19)
    monthly = rate / 1200
    emi = amount * monthly / (1 - (1 + monthly) ** (-tenure))
    ratio = emi / income
    collateral = rng.choice(["Land or house", "Gold", "None"], n, p=[0.45, 0.2, 0.35])
    late = rng.poisson(0.6, n)
    years = np.clip(rng.exponential(5, n), 0, 30)
    purpose = rng.choice(["Home", "Business", "Education", "Vehicle", "Personal"], n)
    z = (
        -3.0
        + 2.1 * np.clip(ratio, 0, 2)
        + 0.75 * late
        + pd.Series(collateral).map({"Land or house": -0.7, "Gold": -0.4, "None": 0.5}).to_numpy()
        - 0.05 * years
        + 0.25 * (purpose == "Personal")
        + 0.3 * (employment == "Agriculture")
    )
    df = pd.DataFrame(
        {
            "age": age,
            "employment": employment,
            "years_in_work": years.round(1),
            "monthly_income_npr": income.round(-2),
            "loan_amount_npr": amount.round(-3),
            "tenure_months": tenure,
            "interest_rate": rate.round(2),
            "emi_to_income": ratio.round(3),
            "purpose": purpose,
            "collateral": collateral,
            "late_payments_2y": late,
            "province": rng.choice(
                ["Koshi", "Madhesh", "Bagmati", "Gandaki", "Lumbini", "Karnali", "Sudurpashchim"],
                n,
                p=[0.17, 0.18, 0.28, 0.1, 0.16, 0.04, 0.07],
            ),
            "default": (rng.random(n) < _sigmoid(z)).astype(int),
        }
    )
    return _punch_holes(df, {"monthly_income_npr": 0.06, "years_in_work": 0.04, "collateral": 0.02}, rng)


def nepal_students(n: int = 1200, seed: int = SEED) -> pd.DataFrame:
    """College students. Targets: ``final_score`` (0-100) and ``dropped_out``."""
    rng = np.random.default_rng(seed + 2)
    motivation = rng.normal(0, 1, n)
    see_gpa = np.clip(2.9 + 0.35 * motivation + rng.normal(0, 0.35, n), 1.6, 4.0)
    attendance = np.clip(76 + 9 * motivation + rng.normal(0, 9, n), 20, 100)
    study = np.clip(9 + 3 * motivation + rng.normal(0, 3, n), 0, 30)
    commute = np.clip(rng.gamma(2, 22, n), 5, 180)
    job = rng.random(n) < 0.35
    internet = rng.random(n) < 0.78
    internal = np.clip(34 + 5 * see_gpa + 0.18 * attendance + 0.5 * study - 3 * job + rng.normal(0, 6, n), 0, 100)
    final = np.clip(
        0.55 * internal + 0.2 * attendance + 0.45 * study + 2 * internet - 0.02 * commute + rng.normal(0, 6, n),
        0,
        100,
    )
    z = -1.2 - 0.06 * (attendance - 70) - 0.05 * (internal - 60) + 0.7 * job + 0.008 * commute
    df = pd.DataFrame(
        {
            "see_gpa": see_gpa.round(2),
            "attendance_pct": attendance.round(1),
            "study_hours_week": study.round(1),
            "commute_minutes": commute.round(),
            "part_time_job": np.where(job, "Yes", "No"),
            "home_internet": np.where(internet, "Yes", "No"),
            "faculty": rng.choice(["Computing", "Business", "Networking"], n, p=[0.5, 0.35, 0.15]),
            "internal_marks": internal.round(1),
            "final_score": final.round(1),
            "dropped_out": (rng.random(n) < _sigmoid(z)).astype(int),
        }
    )
    return _punch_holes(df, {"study_hours_week": 0.08, "commute_minutes": 0.05}, rng)


RETAIL_SEGMENTS = {
    # name: (share, recency days, visits a year, basket NPR, online share, age)
    "Daily neighbourhood shopper": (0.32, 5, 95, 650, 0.05, 48),
    "Monthly bulk buyer": (0.26, 18, 16, 6800, 0.10, 42),
    "Young online shopper": (0.24, 12, 34, 2300, 0.80, 26),
    "Festival-only visitor": (0.18, 120, 4, 4200, 0.25, 37),
}


def nepal_retail_customers(n: int = 900, seed: int = SEED) -> pd.DataFrame:
    """Shoppers at a retail chain. ``true_segment`` is the hidden answer."""
    rng = np.random.default_rng(seed + 3)
    names = list(RETAIL_SEGMENTS)
    shares = [v[0] for v in RETAIL_SEGMENTS.values()]
    seg = rng.choice(names, n, p=shares)
    p = np.array([RETAIL_SEGMENTS[s][1:] for s in seg])
    visits = np.maximum(1, rng.poisson(p[:, 1] * rng.lognormal(0, 0.2, n)))
    basket = p[:, 2] * rng.lognormal(0, 0.25, n)
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(1, n + 1)],
            "recency_days": np.clip(p[:, 0] * rng.lognormal(0, 0.4, n), 1, 365).round().astype(int),
            "visits_per_year": visits,
            "avg_basket_npr": basket.round(),
            "annual_spend_npr": (visits * basket).round(),
            "online_share": np.clip(p[:, 3] + rng.normal(0, 0.08, n), 0, 1).round(2),
            "age": np.clip(p[:, 4] + rng.normal(0, 6, n), 16, 80).round().astype(int),
            "true_segment": seg,
        }
    )


def nepal_baskets(n: int = 3000, seed: int = SEED) -> pd.DataFrame:
    """Supermarket receipts, one row per item sold: ``receipt_id``, ``item``.

    Some product groups are planted on purpose (for example rice, lentils and
    mustard oil), so students can check that a miner finds them.
    """
    rng = np.random.default_rng(seed + 4)
    base = {
        "Rice": 0.10, "Lentils": 0.08, "Mustard oil": 0.08, "Salt": 0.06, "Turmeric": 0.04,
        "Tea": 0.08, "Sugar": 0.09, "Milk": 0.16, "Biscuits": 0.12, "Instant noodles": 0.15,
        "Eggs": 0.12, "Potatoes": 0.12, "Onions": 0.11, "Tomatoes": 0.10, "Beaten rice": 0.05,
        "Yoghurt": 0.07, "Bread": 0.09, "Butter": 0.04, "Soap": 0.07, "Shampoo": 0.04,
        "Detergent": 0.05, "Soft drink": 0.09, "Crisps": 0.07, "Ghee": 0.03,
    }  # fmt: skip
    missions = [
        # (probability, {item: chance of being bought on this trip})
        (0.22, {"Rice": 0.85, "Lentils": 0.8, "Mustard oil": 0.7, "Salt": 0.4, "Turmeric": 0.35}),
        (0.20, {"Tea": 0.75, "Sugar": 0.8, "Milk": 0.7, "Biscuits": 0.5}),
        (0.18, {"Potatoes": 0.8, "Onions": 0.8, "Tomatoes": 0.7}),
        (0.14, {"Bread": 0.85, "Butter": 0.5, "Eggs": 0.65, "Milk": 0.5}),
        (0.12, {"Instant noodles": 0.8, "Soft drink": 0.6, "Crisps": 0.55, "Eggs": 0.35}),
        (0.08, {"Soap": 0.7, "Shampoo": 0.55, "Detergent": 0.6}),
        (0.06, {"Beaten rice": 0.85, "Yoghurt": 0.8, "Sugar": 0.4}),
    ]
    probs = np.array([m[0] for m in missions])
    rows = []
    for receipt in range(1, n + 1):
        bought = {i for i, p in base.items() if rng.random() < p * 0.55}
        if rng.random() < 0.85:
            mission = missions[rng.choice(len(missions), p=probs / probs.sum())][1]
            bought |= {i for i, p in mission.items() if rng.random() < p}
        if not bought:
            bought = {"Milk"}
        rows += [(receipt, item) for item in sorted(bought)]
    return pd.DataFrame(rows, columns=["receipt_id", "item"])


def wallet_transactions(n: int = 20000, seed: int = SEED) -> pd.DataFrame:
    """Mobile-wallet payments. Target: ``is_fraud`` (roughly 1 in 100)."""
    rng = np.random.default_rng(seed + 5)
    fraud = rng.random(n) < 0.012
    subtle = fraud & (rng.random(n) < 0.35)  # some fraud looks almost normal
    loud = fraud & ~subtle
    amount = rng.lognormal(6.6, 1.0, n) * np.where(loud, 4.5, np.where(subtle, 1.5, 1))
    hour = np.where(loud & (rng.random(n) < 0.6), rng.integers(0, 5, n), np.clip(rng.normal(14, 4.5, n), 0, 23))
    tx24 = rng.poisson(np.where(loud, 6, np.where(subtle, 3, 1.8)))
    return pd.DataFrame(
        {
            "amount_npr": amount.round(),
            "hour": hour.astype(int),
            "tx_last_24h": tx24,
            "account_age_days": np.clip(rng.exponential(np.where(loud, 120, 500)), 1, 3000).round().astype(int),
            "new_device": (rng.random(n) < np.where(loud, 0.7, np.where(subtle, 0.25, 0.05))).astype(int),
            "new_recipient": (rng.random(n) < np.where(fraud, 0.8, 0.25)).astype(int),
            "distance_from_usual_km": np.clip(rng.exponential(np.where(loud, 60, 6)), 0, 700).round(1),
            "failed_logins_24h": rng.poisson(np.where(loud, 1.5, 0.12)),
            "channel": rng.choice(["QR payment", "Bank transfer", "Top-up", "Bill payment"], n, p=[0.45, 0.25, 0.2, 0.1]),
            "is_fraud": fraud.astype(int),
        }
    )


def hotel_bookings(n: int = 3000, seed: int = SEED) -> pd.DataFrame:
    """Hotel bookings in tourist towns. Target: ``cancelled``."""
    rng = np.random.default_rng(seed + 6)
    month = rng.choice(np.arange(1, 13), n, p=np.array([5, 6, 11, 12, 8, 4, 3, 4, 8, 16, 14, 9]) / 100)
    lead = np.clip(rng.exponential(45, n), 0, 330).round()
    deposit = rng.choice(["None", "Partial", "Full"], n, p=[0.55, 0.3, 0.15])
    channel = rng.choice(["Online agency", "Trekking agency", "Direct", "Walk-in"], n, p=[0.45, 0.25, 0.22, 0.08])
    lead = np.where(channel == "Walk-in", 0, lead)
    repeat = rng.random(n) < 0.12
    previous = rng.poisson(0.15, n)
    price = np.clip(rng.lognormal(8.4, 0.5, n), 1200, 40000)
    monsoon = np.isin(month, [6, 7, 8])
    z = (
        -1.5
        + 0.012 * lead
        + 0.8 * monsoon
        + 0.9 * previous
        - 1.0 * repeat
        + pd.Series(deposit).map({"None": 0.5, "Partial": -0.6, "Full": -1.8}).to_numpy()
        + 0.4 * (channel == "Online agency")
        - 2.5 * (channel == "Walk-in")
    )
    return pd.DataFrame(
        {
            "town": rng.choice(["Kathmandu", "Pokhara", "Chitwan", "Namche", "Lumbini"], n, p=[0.36, 0.3, 0.16, 0.08, 0.1]),
            "month": month,
            "lead_time_days": lead.astype(int),
            "nights": np.clip(rng.poisson(2.2, n), 1, 14),
            "guests": np.clip(rng.poisson(1.9, n), 1, 8),
            "guest_type": rng.choice(["Domestic", "SAARC", "International"], n, p=[0.42, 0.26, 0.32]),
            "channel": channel,
            "deposit": deposit,
            "price_per_night_npr": price.round(-1),
            "repeat_guest": repeat.astype(int),
            "previous_cancellations": previous,
            "cancelled": (rng.random(n) < _sigmoid(z)).astype(int),
        }
    )


def hydropower_sensors(n: int = 6000, seed: int = SEED) -> pd.DataFrame:
    """Turbine sensor readings. Target: ``failure_within_7d`` (about 3 in 100)."""
    rng = np.random.default_rng(seed + 7)
    hours = rng.uniform(0, 4000, n)
    silt = np.clip(rng.gamma(2, 350, n), 10, 6000)
    load = np.clip(rng.normal(72, 14, n), 20, 105)
    wear = hours / 4000 + silt / 3000
    bearing = 46 + 0.16 * load + 7 * wear + rng.normal(0, 3, n)
    vibration = np.clip(1.4 + 1.1 * wear + 0.008 * load + rng.normal(0, 0.35, n), 0.3, None)
    oil = np.clip(3.4 - 0.45 * wear + rng.normal(0, 0.2, n), 0.8, None)
    z = -10.2 + 1.5 * vibration + 0.05 * (bearing - 50) + 0.9 * wear + 2.2 * ((vibration > 3.4) & (oil < 2.8))
    return pd.DataFrame(
        {
            "hours_since_service": hours.round(),
            "silt_ppm": silt.round(),
            "load_pct": load.round(1),
            "bearing_temp_c": bearing.round(1),
            "vibration_mm_s": vibration.round(2),
            "oil_pressure_bar": oil.round(2),
            "failure_within_7d": (rng.random(n) < _sigmoid(z)).astype(int),
        }
    )


def maize_yield(n: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Farm plots. Target: ``yield_t_ha`` (tonnes per hectare)."""
    rng = np.random.default_rng(seed + 8)
    belt = rng.choice(["Terai", "Hill", "Mountain"], n, p=[0.42, 0.43, 0.15])
    altitude = np.select(
        [belt == "Terai", belt == "Hill"], [rng.uniform(70, 300, n), rng.uniform(500, 1900, n)], rng.uniform(1900, 2800, n)
    )
    temp = 30.5 - 0.0058 * altitude + rng.normal(0, 1.1, n)
    rain = np.clip(rng.normal(1250, 330, n), 400, 2600)
    nitrogen = np.clip(rng.gamma(3, 22, n), 0, 220)
    irrigated = rng.random(n) < np.where(belt == "Terai", 0.55, 0.22)
    improved = rng.random(n) < 0.5
    y = (
        1.1
        + 0.018 * nitrogen
        - 0.00006 * nitrogen**2
        - 0.018 * (temp - 24) ** 2
        - 0.9 * ((rain - 1300) / 900) ** 2 * np.where(irrigated, 0.4, 1)
        + 0.4 * irrigated
        + 0.7 * improved
        + rng.normal(0, 0.35, n)
        + 0.6
    )
    return pd.DataFrame(
        {
            "belt": belt, "altitude_m": altitude.round(), "season_temp_c": temp.round(1),
            "season_rain_mm": rain.round(), "nitrogen_kg_ha": nitrogen.round(1),
            "irrigated": irrigated.astype(int), "improved_seed": improved.astype(int),
            "yield_t_ha": np.clip(y, 0.3, None).round(2),
        }
    )  # fmt: skip


def product_ratings(users: int = 300, items: int = 60, seed: int = SEED) -> pd.DataFrame:
    """Online-shop ratings from 1 to 5: ``user_id``, ``product``, ``category``, ``rating``."""
    rng = np.random.default_rng(seed + 9)
    cats = np.array(["Handicrafts", "Trekking gear", "Tea and spices", "Electronics", "Clothing"])
    item_cat = np.arange(items) % len(cats)
    taste = rng.dirichlet(np.full(len(cats), 0.6), users) * 3.2
    quality = rng.normal(0, 0.45, items)
    rows = []
    for u in range(users):
        weight = 0.3 + taste[u, item_cat]
        chosen = rng.choice(items, rng.integers(8, 22), replace=False, p=weight / weight.sum())
        score = 2.6 + taste[u, item_cat[chosen]] + quality[chosen] + rng.normal(0, 0.55, len(chosen))
        rows += [
            (f"U{u + 1:03d}", f"{cats[item_cat[i]]} {i // len(cats) + 1:02d}", cats[item_cat[i]], int(np.clip(round(s), 1, 5)))
            for i, s in zip(chosen, score)
        ]
    return pd.DataFrame(rows, columns=["user_id", "product", "category", "rating"])


def gene_expression(n: int = 180, genes: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """Many more columns than rows: 3 tissue types, only 60 informative genes."""
    rng = np.random.default_rng(seed + 10)
    label = rng.integers(0, 3, n)
    x = rng.normal(0, 1, (n, genes)) + rng.normal(0, 0.7, (n, 1))  # shared batch effect
    for k in range(3):
        x[np.ix_(label == k, np.arange(k * 20, (k + 1) * 20))] += 1.3
    df = pd.DataFrame(x.round(3), columns=[f"gene_{i:04d}" for i in range(genes)])
    df["tissue"] = np.array(["Type A", "Type B", "Type C"])[label]
    return df


GENERATORS = {
    "kathmandu_property": kathmandu_property,
    "nepal_loans": nepal_loans,
    "nepal_students": nepal_students,
    "nepal_retail_customers": nepal_retail_customers,
    "nepal_baskets": nepal_baskets,
    "wallet_transactions": wallet_transactions,
    "hotel_bookings": hotel_bookings,
    "hydropower_sensors": hydropower_sensors,
    "maize_yield": maize_yield,
    "product_ratings": product_ratings,
}
