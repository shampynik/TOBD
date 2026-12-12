# -*- coding: utf-8 -*-
"""kp_core.py — ядро расчётов курсового проекта (аналог раздела A ноутбука).

Загрузка чанками, аудит качества, очистка, статистические функции по
формулам (1)-(20) текста Главы 1. Используется и для прогона анализа,
и для сборки исполненного ноутбука (код функций вставляется в раздел A).
"""
import os, re, time, math
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
INTERIM = os.path.join(BASE, "data", "interim")
TABLES = os.path.join(BASE, "outputs", "tables")
FIGURES = os.path.join(BASE, "outputs", "figures")
for d in (INTERIM, TABLES, FIGURES):
    os.makedirs(d, exist_ok=True)

CSV_MAIN = os.path.join(DATA_DIR, "Production_Crops_Livestock_E_All_Data_Normalized.csv")
SRC_CSV = CSV_MAIN  # исходный CSV не меняется

CFG = {
    "elements": {5412: "yield_kg_ha", 5312: "area_ha", 5510: "production_t"},
    "item_codes_prelim": {15: "Wheat", 44: "Barley", 56: "Maize", 27: "Rice (Paddy)"},
    "window_full": (1961, 2024),
    "window_recent": (1992, 2024),
    "window_final": (1992, 2024),          # итоговое окно (n = 33), согласуется с гл. 1
    "split_halves_rule": "первые 16 лет против последних 17 (при n=33)",
    "train": (1992, 2019),
    "holdout": (2020, 2024),
    "forecast": (2025, 2026),
    "z_threshold": 3.0,                    # модифицированная Z (17)
    "iqr_k_inner": 1.5, "iqr_k_outer": 3.0,
    "flag_A_share_min": 0.90,
    "agg_area_code_min": 5000,
    "consistency_tol": 0.01,               # 1 % по формулам (1)-(2)
    "dpi": 220,
}

USECOLS = ["Area Code", "Area", "Item Code", "Item", "Element Code",
           "Year Code", "Unit", "Value", "Flag"]
DTYPES = {"Area": "category", "Item": "category", "Unit": "category",
          "Flag": "category", "Element Code": "int16", "Item Code": "int16",
          "Year Code": "int16", "Value": "float32"}


def load_cereals(csv_path=SRC_CSV, chunksize=500_000, verbose=False):
    """Этап B: чтение чанками с фильтрацией по КОДАМ элементов и культур.

    Возвращает (df, meta) — df со столбцами area/item/element/year/value/flag.
    """
    t0 = time.time()
    peak_rows = 0
    chunks = []
    for ch in pd.read_csv(csv_path, usecols=USECOLS, dtype=DTYPES,
                          chunksize=chunksize):
        peak_rows += len(ch)
        sel = ch[ch["Element Code"].isin(CFG["elements"].keys())]
        if len(sel):
            chunks.append(sel)
    raw = pd.concat(chunks, ignore_index=True)
    # зерновые: коды подтверждаются по справочнику ItemCodes.csv (см. verify_item_codes)
    cereal_codes = set(verify_item_codes()["code"])
    cereals = raw[raw["Item Code"].isin(cereal_codes)].copy()
    cereals["element"] = cereals["Element Code"].map(CFG["elements"])
    cereals = cereals.rename(columns={"Area": "area", "Item": "item",
                                      "Year Code": "year", "Value": "value",
                                      "Flag": "flag"})
    cereals = cereals[["area", "item", "element", "year", "value", "flag"]]
    for c in ("area", "item", "element", "flag"):
        cereals[c] = cereals[c].astype("category")
    cereals["year"] = cereals["year"].astype("int16")
    cereals["value"] = cereals["value"].astype("float32")
    meta = {"rows_total_scanned": peak_rows, "rows_elements": len(raw),
            "rows_cereals": len(cereals), "seconds": round(time.time() - t0, 1)}
    if verbose:
        print(meta)
    return cereals.reset_index(drop=True), meta


def verify_item_codes(path=os.path.join(DATA_DIR, "Production_Crops_Livestock_E_ItemCodes.csv")):
    """Подтверждение кодов зерновых по справочнику (без внешних зависимостей от csv-модуля)."""
    keywords = [r"^Wheat\b", r"^Barley\b", r"^Maize\b", r"^Rice \(Paddy\)",
                r"^Rye\b", r"^Oats\b", r"^Sorghum\b", r"^Millet\b",
                r"^Cereals\b", r"^Triticale\b", r"^Buckwheat\b"]
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 3:
                continue
            try:
                code = int(parts[0])
            except ValueError:
                continue
            name = ",".join(parts[2:]).strip('"')
            if any(re.match(k, name) for k in keywords):
                rows.append({"code": code, "name": name})
    return pd.DataFrame(rows)


def is_aggregate(df, min_code=CFG["agg_area_code_min"]):
    """Агрегаты (World, Asia, EU...): Area Code >= 5000."""
    codes = pd.read_csv(os.path.join(DATA_DIR, "Production_Crops_Livestock_E_AreaCodes.csv"))
    agg_names = set(codes.loc[codes["Area Code"] >= min_code, "Area"])
    return df["area"].isin(agg_names)


def pivot_series(df, area, item):
    """Широкий ряд: год -> yield/area/production + флаг года урожайности (т/га по (2))."""
    g = df[(df["area"] == area) & (df["item"] == item)]
    wide = g.pivot_table(index="year", columns="element", values="value", aggfunc="first")
    fl = (g[g["element"] == "yield_kg_ha"]
          .groupby("year")["flag"].agg(lambda s: str(s.iloc[0]) if len(s) else None))
    wide["flag"] = fl
    for c in ("yield_kg_ha", "area_ha", "production_t"):
        if c not in wide.columns:
            wide[c] = np.nan
    wide["yield_t_ha"] = wide["yield_kg_ha"] / 1000.0    # формула (2), Unit = kg/ha
    return wide.sort_index()


# ---------- Формулы (4)-(7): динамика ----------
def dynamics(y):
    y = np.asarray(y, dtype=float)
    dy_chain = np.diff(y)
    dy_base = y[1:] - y[0]
    tr_chain = y[1:] / y[:-1] * 100.0
    tr_base = y[1:] / y[0] * 100.0
    n = len(y)
    res = dict(n=n, mean=y.mean(), d_chain_mean=dy_chain.mean(),
               d_base_last=y[-1] - y[0],
               delta_avg=(y[-1] - y[0]) / (n - 1),
               T_avg=(y[-1] / y[0]) ** (1.0 / (n - 1)) * 100.0)
    return res, dict(dy_chain=dy_chain, dy_base=dy_base,
                     tr_chain=tr_chain, tr_base=tr_base)


# ---------- Формулы (8)-(10): вариация ----------
def variation(y):
    y = np.asarray(y, dtype=float)
    s = y.std(ddof=1)
    med = np.median(y)
    mad = np.median(np.abs(y - med))
    q1, q3 = np.percentile(y, [25, 75])
    return dict(mean=y.mean(), s=s, V=s / y.mean() * 100.0, R=y.max() - y.min(),
                MAD=mad, IQR=q3 - q1, median=med)


# ---------- Формулы (11)-(15): тренд, отклонения, F ----------
def trend_fit(years, y):
    x = np.asarray(years, dtype=float)
    yy = np.asarray(y, dtype=float)
    lr = stats.linregress(x, yy)
    yhat = lr.intercept + lr.slope * x
    R2 = lr.rvalue ** 2
    return dict(a0=lr.intercept, a1=lr.slope, R2=R2, p=lr.pvalue,
                se=lr.stderr, yhat=yhat)


def detrended_pct(years, y):
    fit = trend_fit(years, y)
    d = (y - fit["yhat"]) / fit["yhat"] * 100.0   # (14)
    return fit, d


def f_test_halves(d, split_idx=None):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if split_idx is None:
        split_idx = n // 2                      # правило фиксируется в конфиге
    s1 = d[:split_idx].std(ddof=1)
    s2 = d[split_idx:].std(ddof=1)
    F = max(s1, s2) ** 2 / min(s1, s2) ** 2     # (15), большая дисперсия в числителе
    df1, df2 = (split_idx - 1, n - split_idx - 1) if s1 >= s2 else (n - split_idx - 1, split_idx - 1)
    p = 2 * min(stats.f.sf(F, df1, df2), 1.0)
    return dict(F=F, p=p, df1=df1, df2=df2, s1=s1, s2=s2, split=split_idx)


# ---------- Формулы (16)-(18): признаки аномалий ----------
def anomaly_flags(d):
    d = np.asarray(d, dtype=float)
    md, sd = d.mean(), d.std(ddof=1)
    Z = (d - md) / sd                                        # (16)
    med = np.median(d)
    mad = np.median(np.abs(d - med))
    M = 0.6745 * (d - med) / (mad if mad > 0 else np.nan)   # (17)
    q1, q3 = np.percentile(d, [25, 75])
    iqr = q3 - q1
    lo_in, hi_in = q1 - CFG["iqr_k_inner"] * iqr, q3 + CFG["iqr_k_inner"] * iqr
    lo_out, hi_out = q1 - CFG["iqr_k_outer"] * iqr, q3 + CFG["iqr_k_outer"] * iqr  # (18)
    hit_z = np.abs(Z) > CFG["z_threshold"]
    hit_m = np.abs(M) > CFG["z_threshold"]
    hit_i = (d < lo_in) | (d > hi_in)
    hits = hit_z.astype(int) + hit_m.astype(int) + hit_i.astype(int)
    return dict(Z=Z, M=M, in_iqr_inner=(d >= lo_in) & (d <= hi_in),
                bounds=(lo_in, hi_in, lo_out, hi_out),
                hit_z=hit_z, hit_m=hit_m, hit_iqr=hit_i, n_hits=hits,
                consistent=hits >= 2, single=hits == 1)


# ---------- Формулы (19)-(20): экстраполяция тренда и точность ----------
def extrapolate(train_years, train_y, pred_years):
    fit = trend_fit(train_years, train_y)                       # (19)
    yhat = fit["a0"] + fit["a1"] * np.asarray(pred_years, float)
    return fit, yhat


def accuracy_metrics(y_true, y_pred):                            # (20)
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    e = y_true - y_pred
    mae = np.abs(e).mean()
    rmse = math.sqrt((e ** 2).mean())
    mape = np.abs(e / y_true).mean() * 100.0
    return dict(MAE=mae, RMSE=rmse, MAPE=mape)


def baseline_last3(train_y, horizon):
    """Ориентир 'среднее последних трёх лет'."""
    return np.repeat(np.asarray(train_y, float)[-3:].mean(), horizon)


def full_row_metrics(wide, w0, w1):
    """Все метрики этапа E для одного ряда (страна × культура) в окне [w0, w1]."""
    g = wide[(wide["year"] >= w0) & (wide["year"] <= w1)]
    g = g.dropna(subset=["yield_t_ha"])
    yrs = g["year"].values.astype(float)
    y = g["yield_t_ha"].values.astype(float)
    n = len(y)
    if n < 10:
        return None
    var0 = variation(y)                                          # V по исходному ряду
    fit, d = detrended_pct(yrs, y)
    vard = variation(d)
    an = anomaly_flags(d)
    f = f_test_halves(d)
    flagA = (g["flag"] == "A").mean() if "flag" in g else np.nan
    return dict(n=n, mean=var0["mean"], a1=fit["a1"], R2=fit["R2"], p_trend=fit["p"],
                V_raw=var0["V"], s_det=vard["s"], MAD=vard["MAD"], IQR=vard["IQR"],
                n_anom=int(an["consistent"].sum()), n_single=int(an["single"].sum()),
                F=f["F"], pF=f["p"], shareA=flagA, years=g["year"].tolist())
