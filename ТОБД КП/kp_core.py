# -*- coding: utf-8 -*-
"""kp_core.py — ядро расчётов курсового проекта (формулы (1)–(20) текста Главы 1).

ФАЙЛ СГЕНЕРИРОВАН build_notebook.py из ячеек раздела A ноутбука (тег `core`); вручную не редактировать.
Загрузка данных, аудит, статистические функции — те же, что выполняются в kp_yield_analysis.ipynb.
"""
import os, re, time, math, json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

# --- Пути, конфигурация, справочные словари ---
BASE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.abspath(os.curdir)
DATA_DIR = os.path.join(BASE, "data")
INTERIM = os.path.join(DATA_DIR, "interim")
TABLES = os.path.join(BASE, "outputs", "tables")
FIGURES = os.path.join(BASE, "outputs", "figures")
for d in (INTERIM, TABLES, FIGURES):
    os.makedirs(d, exist_ok=True)
CSV_MAIN = os.path.join(DATA_DIR, "Production_Crops_Livestock_E_All_Data_Normalized.csv")

CFG = {
    "elements": {5412: "yield_raw", 5312: "area_ha", 5510: "production_t"},
    "yield_divisor": None,                    # переход к т/га: определяется в разделе B (1000 для кг/га, 10 000 для гг/га)
    "window_full": (1961, 2024), "window_recent": (1992, 2024),
    "window_final": (1992, 2024),             # n = 33, согласовано с гл. 1
    "window_probe": (2000, 2024),             # проверка чувствительности к началу окна
    "split_halves_rule": "первые 16 лет против последних 17 (при n = 33)",
    "z_classic": 3.0, "z_threshold": 3.5, "iqr_k_inner": 1.5, "iqr_k_outer": 3.0,
    "flag_A_share_min": 0.90, "agg_area_code_min": 5000,
    # пороги критериев покрытия теории (раздел F)
    "R2_strong": 0.8, "p_notrend": 0.05, "tail_ratio": 2.0,
    "min_countries": 2, "max_countries": 3, "min_crops": 2, "max_crops": 3,
    "consistency_tol": 0.01, "min_years": 10, "alpha": 0.05, "dpi": 220,
}
MAIN_ROW = ("Russian Federation", "Wheat")     # главный ряд, обязательно входит в итоговый набор
POOL_AREAS = ["Russian Federation", "Kazakhstan", "Ukraine", "Belarus", "Poland", "Germany",
              "France", "United States of America", "Canada", "India", "China", "Argentina",
              "Australia", "Türkiye"]
POOL_ITEMS = ["Wheat", "Barley", "Maize (corn)"]

CROP_RU = {"Wheat": "пшеница", "Barley": "ячмень", "Maize (corn)": "кукуруза"}
CROP_GEN = {"Wheat": "пшеницы", "Barley": "ячменя", "Maize (corn)": "кукурузы"}   # родительный падеж для подписей
AREA_RU = {"Russian Federation": "Россия", "Kazakhstan": "Казахстан", "Ukraine": "Украина",
           "Belarus": "Беларусь", "Poland": "Польша", "Germany": "Германия", "France": "Франция",
           "United States of America": "США", "Canada": "Канада", "India": "Индия", "China": "Китай",
           "Argentina": "Аргентина", "Australia": "Австралия", "Türkiye": "Турция"}
AREA_CODE2 = {"Russian Federation": "RU", "Kazakhstan": "KZ", "Ukraine": "UA", "Belarus": "BY",
              "Poland": "PL", "Germany": "DE", "France": "FR", "United States of America": "US",
              "Canada": "CA", "India": "IN", "China": "CN", "Argentina": "AR", "Australia": "AU",
              "Türkiye": "TR"}
def ru(area): return AREA_RU.get(area, area)
def ru_crop(item): return CROP_RU.get(item, item)
def fm(x, nd=1):
    """Число с десятичной запятой (для текста на русском)."""
    return f"{x:.{nd}f}".replace(".", ",")
def fk(x):
    """Целое число с пробелом в качестве разделителя разрядов."""
    return format(x, ",.0f").replace(",", " ")

USECOLS = ["Area Code", "Area", "Item Code", "Item", "Element Code",
           "Year Code", "Unit", "Value", "Flag"]
DTYPES = {"Area": "category", "Item": "category", "Unit": "category", "Flag": "category",
          "Element Code": "int16", "Item Code": "int16", "Year Code": "int16", "Value": "float32"}

# --- Функции этапов B–D: загрузка, справочники, перевод единиц ---
def verify_item_codes(path=os.path.join(DATA_DIR, "Production_Crops_Livestock_E_ItemCodes.csv")):
    """Подтверждение кодов зерновых культур по справочнику ItemCodes.csv."""
    keywords = [r"^Wheat\b", r"^Barley\b", r"^Maize\b", r"^Rice\b", r"^Rye\b", r"^Oats\b",
                r"^Sorghum\b", r"^Millet\b", r"^Cereals\b", r"^Triticale\b", r"^Buckwheat\b"]
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 3:
                continue
            try:
                c = int(parts[0])
            except ValueError:
                continue
            name = ",".join(parts[2:]).strip('"')
            if any(re.match(k, name) for k in keywords):
                rows.append({"code": c, "name": name})
    return pd.DataFrame(rows)

def csv_is_real(path):
    """True, если по пути лежит настоящий CSV, а не Git LFS-указатель (~130 байт)."""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        head = f.read(64)
    return (not head.startswith(b"version https://git-lfs")) and os.path.getsize(path) > 10_000_000

def load_cereals(csv_path=CSV_MAIN, chunksize=500_000):
    """Этап B: чтение чанками, usecols+dtype, фильтрация по КОДАМ элементов и культур."""
    t0 = time.time(); scanned = 0; chunks = []; units = {}
    for ch in pd.read_csv(csv_path, usecols=USECOLS, dtype=DTYPES, chunksize=chunksize):
        scanned += len(ch)
        sel = ch[ch["Element Code"].isin(CFG["elements"].keys())]
        if len(sel):
            chunks.append(sel)
            for ec, un in sel[["Element Code", "Unit"]].drop_duplicates().itertuples(index=False):
                units.setdefault(int(ec), set()).add(str(un))
    raw = pd.concat(chunks, ignore_index=True)
    cereal_codes = set(verify_item_codes()["code"])
    cereals = raw[raw["Item Code"].isin(cereal_codes)].copy()
    cereals["element"] = cereals["Element Code"].map(CFG["elements"])
    cereals = cereals.rename(columns={"Area": "area", "Item": "item", "Year Code": "year",
                                      "Value": "value", "Flag": "flag"})
    cereals = cereals[["area", "item", "element", "year", "value", "flag"]]
    for c in ("area", "item", "element", "flag"):
        cereals[c] = cereals[c].astype("category")
    cereals["year"] = cereals["year"].astype("int16")
    cereals["value"] = cereals["value"].astype("float32")
    meta = {"mode": "csv", "rows_total_scanned": scanned, "rows_elements": len(raw),
            "rows_cereals": len(cereals), "seconds": round(time.time() - t0, 1),
            "units": {str(k): sorted(v) for k, v in units.items()}}
    return cereals.reset_index(drop=True), meta

def load_cached():
    """Запасной путь, если CSV недоступен (например, не скачан объект Git LFS): кэш предыдущего прогона."""
    p = os.path.join(INTERIM, "cereals.parquet"); m = os.path.join(INTERIM, "load_meta.json")
    if not (os.path.exists(p) and os.path.exists(m)):
        raise FileNotFoundError("Нет ни исходного CSV, ни кэша data/interim (cereals.parquet, load_meta.json)")
    with open(m, encoding="utf-8") as f:
        meta = json.load(f)
    meta["mode"] = "cache"
    cached = pd.read_parquet(p)
    if "yield_kg_ha" in set(cached["element"].astype(str)):      # имя элемента в кэше прежней версии ноутбука
        cached["element"] = cached["element"].astype(str).replace({"yield_kg_ha": "yield_raw"}).astype("category")
    return cached, meta

def units_divisor(unit_str):
    """Делитель для перевода урожайности в т/га по названию единицы: кг/га -> 1000, гг/га -> 10 000."""
    u = str(unit_str).lower()
    if "kg" in u:
        return 1000
    if "hg" in u:
        return 10000
    raise ValueError(f"Неизвестная единица урожайности: {unit_str!r}")

def infer_yield_divisor(df):
    """Делитель по данным: медиана отношения урожайности (исх. ед.) к производству/площади (т/га) по (1)."""
    w = df.assign(element=df["element"].astype(str)).pivot_table(
        index=["area", "item", "year"], columns="element", values="value", aggfunc="first", observed=True)
    w = w.dropna(subset=["yield_raw", "area_ha", "production_t"])
    w = w[(w["area_ha"] > 0) & (w["production_t"] > 0) & (w["yield_raw"] > 0)]
    ratio = float((w["yield_raw"] / (w["production_t"] / w["area_ha"])).median())
    div = 10 ** int(round(math.log10(ratio)))
    if abs(ratio / div - 1) > 0.05:
        raise ValueError(f"Не удалось определить единицу урожайности: медиана отношения = {fm(ratio, 1)}")
    return div

def aggregate_mask(names, min_code=None):
    """Агрегаты (World, Asia, EU...): Area Code >= 5000 по справочнику AreaCodes.csv."""
    min_code = CFG["agg_area_code_min"] if min_code is None else min_code
    codes = pd.read_csv(os.path.join(DATA_DIR, "Production_Crops_Livestock_E_AreaCodes.csv"))
    agg_names = set(codes.loc[codes["Area Code"] >= min_code, "Area"])
    return set(n for n in set(names) if n in agg_names), agg_names

def pivot_series(df, area, item):
    """Широкий ряд год -> yield/area/production + флаг; т/га по формуле (2)."""
    g = df[(df["area"] == area) & (df["item"] == item)].copy()
    g["element"] = g["element"].astype(str)
    wide = g.pivot_table(index="year", columns="element", values="value", aggfunc="first")
    wide.columns.name = None
    gy = g[g["element"] == "yield_raw"]
    wide["flag"] = gy.groupby("year")["flag"].first().astype(object)
    for c in CFG["elements"].values():
        if c not in wide.columns:
            wide[c] = np.nan
    wide["yield_t_ha"] = wide["yield_raw"] / CFG["yield_divisor"]   # (2)
    return wide.sort_index()

# --- Статистические функции: формулы (4)–(18) ---
def dynamics(y):
    """Формулы (4)–(7): приросты, темпы роста и прироста, средние показатели."""
    y = np.asarray(y, float); n = len(y)
    res = dict(n=n, mean=y.mean(), d_chain_mean=np.diff(y).mean(),
               d_base_last=y[-1]-y[0], delta_avg=(y[-1]-y[0])/(n-1),
               T_avg=(y[-1]/y[0])**(1.0/(n-1))*100.0)                 # (7)
    det = dict(dy_chain=np.diff(y), dy_base=y[1:]-y[0],                # (4)
               tr_chain=y[1:]/y[:-1]*100.0, tr_base=y[1:]/y[0]*100.0)  # (5)
    det["tp_chain"] = det["tr_chain"] - 100.0                          # (6)
    det["tp_base"] = det["tr_base"] - 100.0
    return res, det

def variation(y):
    """Формулы (8)–(10): s, V (%), R, MAD (scipy.stats.median_abs_deviation), IQR."""
    y = np.asarray(y, float)
    q1, q3 = np.percentile(y, [25, 75]); med = np.median(y)
    return dict(mean=y.mean(), s=y.std(ddof=1), median=med,
                V=y.std(ddof=1)/y.mean()*100.0, R=y.max()-y.min(),
                MAD=float(stats.median_abs_deviation(y)), IQR=q3-q1)

def trend_fit(years, y):
    """Формулы (11)–(13): линейный тренд a0 + a1*t по МНК (statsmodels.OLS), R^2."""
    x = np.asarray(years, float); yy = np.asarray(y, float)
    X = sm.add_constant(x); ols = sm.OLS(yy, X).fit()
    yhat = ols.predict(X)
    ss_res = ((yy-yhat)**2).sum(); ss_tot = ((yy-yy.mean())**2).sum()
    return dict(a0=ols.params[0], a1=ols.params[1], R2=1-ss_res/ss_tot,
                p=ols.pvalues[1], se=ols.bse[1], yhat=yhat, ols=ols, X=X)

def trend_forms(years, y):
    """Сравнение форм тренда из п. 1.2: прямая (11), парабола 2-й степени, показательная кривая
    (МНК по ln y); R² для всех форм на исходной шкале уровней."""
    t = np.asarray(years, float) - float(np.min(years)); yy = np.asarray(y, float)
    def r2(yhat):
        return 1-((yy-yhat)**2).sum()/((yy-yy.mean())**2).sum()
    lin = sm.OLS(yy, sm.add_constant(t)).fit()
    par = sm.OLS(yy, sm.add_constant(np.column_stack([t, t**2]))).fit()
    exp_ = sm.OLS(np.log(yy), sm.add_constant(t)).fit()
    return dict(R2_lin=r2(lin.fittedvalues), R2_par=r2(par.fittedvalues),
                R2_exp=r2(np.exp(exp_.fittedvalues)), p_quad=par.pvalues[2])

def detrended_pct(years, y):
    """Формула (14): относительные отклонения от тренда, %."""
    fit = trend_fit(years, y)
    d = (np.asarray(y, float)-fit["yhat"])/fit["yhat"]*100.0
    return fit, d

def f_test_halves(d, split_idx=None):
    """Формула (15): F = s1^2 / s2^2 (первая половина периода к второй), двусторонний p-value.

    Критерий предполагает нормальность отклонений (оговорка авторов [5]); результат — ориентир.
    """
    d = np.asarray(d, float); n = len(d)
    if split_idx is None:
        split_idx = n // 2                       # правило из CFG["split_halves_rule"]
    a, b = d[:split_idx], d[split_idx:]
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    F = s1**2 / s2**2
    df1, df2 = len(a)-1, len(b)-1
    p = min(1.0, 2*min(stats.f.cdf(F, df1, df2), stats.f.sf(F, df1, df2)))
    return dict(F=F, p=p, df1=df1, df2=df2, s1=s1, s2=s2, split=split_idx,
                direction="слабее" if s2 < s1 else "сильнее")   # колебания во 2-й половине относительно 1-й

def anomaly_flags(d):
    """Формулы (16)–(18): Z (|Z| > z_classic), модифицированная Z (|M| > z_threshold), границы IQR."""
    d = np.asarray(d, float)
    Z = (d-d.mean())/d.std(ddof=1)                                           # (16)
    med = np.median(d); mad = float(stats.median_abs_deviation(d))           # MAD без масштабирования (10)
    M = 0.6745*(d-med)/(mad if mad > 0 else np.nan)                          # (17)
    q1, q3 = np.percentile(d, [25, 75]); iqr = q3-q1
    lo_in = q1-CFG["iqr_k_inner"]*iqr; hi_in = q3+CFG["iqr_k_inner"]*iqr
    lo_out = q1-CFG["iqr_k_outer"]*iqr; hi_out = q3+CFG["iqr_k_outer"]*iqr   # (18)
    hit_z = np.abs(Z) > CFG["z_classic"]
    hit_m = np.abs(M) > CFG["z_threshold"]
    hit_i = (d < lo_in) | (d > hi_in)
    hits = hit_z.astype(int)+hit_m.astype(int)+hit_i.astype(int)
    return dict(Z=Z, M=M, bounds=(lo_in, hi_in, lo_out, hi_out), hit_z=hit_z,
                hit_m=hit_m, hit_iqr=hit_i, consistent=hits >= 2, single=hits == 1)

def full_row_metrics(wide, w0, w1):
    """Все метрики этапа E для ряда (страна x культура) в окне [w0, w1]; wide содержит столбец year."""
    g = wide[(wide["year"] >= w0) & (wide["year"] <= w1)].dropna(subset=["yield_t_ha"])
    yrs = g["year"].values.astype(float); y = g["yield_t_ha"].values.astype(float)
    if len(y) < CFG["min_years"]:
        return None
    var0 = variation(y); fit, d = detrended_pct(yrs, y)
    vard = variation(d); an = anomaly_flags(d); f = f_test_halves(d); cons = an["consistent"]
    mad = vard["MAD"]
    return dict(n=len(y), mean=var0["mean"], a1=fit["a1"], R2=fit["R2"], p_trend=fit["p"],
                V_raw=var0["V"], s_det=vard["s"], MAD=mad, IQR=vard["IQR"],
                n_anom=int(cons.sum()), n_single=int(an["single"].sum()),
                n_z_cons=int((cons & an["hit_z"]).sum()),            # согласованные аномалии с |Z| > 3
                n_m_not_z=int((an["hit_m"] & ~an["hit_z"]).sum()),   # отмечены M, но не отмечены Z
                n_extreme=int(((d < an["bounds"][2]) | (d > an["bounds"][3])).sum()),   # вне границ k = 3
                tail_ratio=float(vard["s"]/(1.4826*mad)) if mad > 0 else np.nan,       # σ / (1,4826·MAD)
                F=f["F"], pF=f["p"], s1=f["s1"], s2=f["s2"],
                shareA=float((g["flag"] == "A").mean()), years=g["year"].tolist())
