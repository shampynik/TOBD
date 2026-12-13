# -*- coding: utf-8 -*-
"""Сборка kp_yield_analysis.ipynb (разделы A-K практической части) и kp_core.py.

Единственный источник текста и кода ноутбука — строка SRC ниже (формат ячеек «# %%»,
как в jupytext): `# %% [markdown]` — текстовая ячейка (строки с префиксом «# »),
`# %%` — ячейка кода, `# %% core` — ячейка кода, которая дополнительно попадает в kp_core.py.

    python build_notebook.py              # собрать ноутбук (без выводов) и kp_core.py
    python build_notebook.py --execute    # собрать и выполнить («Restart & Run All»)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(HERE, "kp_yield_analysis.ipynb")
CORE_PATH = os.path.join(HERE, "kp_core.py")

SRC = r'''
# %% [markdown]
# # Практическая часть курсового проекта (Главы 2–3). Анализ урожайности зерновых по данным FAOSTAT
#
# Тема: «Визуализация и анализ больших данных мониторинга урожайности в АПК на Python». Разделы A–K соответствуют этапам работы и главам 2–3 проекта. Применяется только описательная статистика (pandas, numpy, scipy.stats, matplotlib, seaborn; `statsmodels.OLS` — лишь как инструмент подгонки линейного тренда по формулам (11)–(13)); модели машинного обучения не используются. Исходный CSV не изменяется. Итоговый набор рядов определяется в разделе F как минимальный набор «страны × культуры», на котором работают все методы Главы 1; главный ряд — Россия, пшеница; итоговое окно 1992–2024 гг. (n = 33). Прогнозирование в работу не входит.
#
# Порядок работы: «Restart & Run All». Все параметры собраны в конфигурации раздела A, функции расчётов определены там же.

# %% [markdown]
# ## Раздел A. Настройка: пути, версии, конфигурация, функции

# %%
import os, sys, re, time, math, platform, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import scipy, pyarrow
from IPython.display import display, Markdown

print("python", sys.version.split()[0], "|", platform.platform())
for m in (np, pd, scipy, matplotlib, sns, sm, pyarrow):
    print(f"{m.__name__:12s} {m.__version__}")

# %% core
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

# %% core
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

# %% core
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

# %%
# --- Оформление результатов: рисунки, таблицы, текст из расчётов ---
import base64, io as _io
ARTIFACTS = {"tables": [], "figures": []}

def fig_save(fig, name):
    """Сохраняет рисунок в outputs/figures и показывает его в ноутбуке."""
    path = os.path.join(FIGURES, name + ".png")
    fig.savefig(path, dpi=CFG["dpi"], bbox_inches="tight")
    buf = _io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    ARTIFACTS["figures"].append(name + ".png")
    display({"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": f"<{name}.png>"}, raw=True)

def save_tab(df, name, index=False):
    """Сохраняет таблицу в outputs/tables и возвращает её (для вывода в ячейке)."""
    df.to_csv(os.path.join(TABLES, name + ".csv"), index=index)
    ARTIFACTS["tables"].append(name + ".csv")
    return df

def say(text):
    """Выводит абзац текста, сформированный по результатам расчёта."""
    display(Markdown(text))

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10, "axes.unicode_minus": False})
PALETTE = ["black", "0.35", "0.55", "0.15", "0.7"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1))]
MARKERS = ["o", "s", "^", "D", "v"]

# %% [markdown]
# ## Раздел B. Загрузка и структурирование данных (Глава 2.1)
#
# Цель — экономный срез набора FAOSTAT [13] без чтения всех 545 МБ в память (в первичном осмотре `faostat_first_look.ipynb` полный импорт требовал ~2,3 ГБ ОЗУ). Применены приёмы п. 1.3 [18; 19]: `usecols`, `dtype` (`category` для текстовых столбцов, `int16`/`float32`), чтение чанками с фильтрацией. Альтернатива локальному CSV — пакет `faostat` [20] для обращения к базе FAO напрямую; здесь он не используется, поскольку данные уже выгружены. Фильтрация выполняется по кодам элементов: 5412 — урожайность, 5312 — убранная площадь, 5510 — производство; по названию фильтровать нельзя, так как названия в `Elements.csv` повторяются. Коды зерновых подтверждаются по `ItemCodes.csv`.
#
# Единица урожайности не принимается на веру: делитель в формуле (2) определяется по данным (столбец `Unit` и сверка с отношением производства к площади по формуле (1)). Если исходный CSV недоступен (например, не скачан объект Git LFS), используется кэш предыдущего прогона — `data/interim/cereals.parquet` и `load_meta.json`; режим загрузки указан в таблице 2.1. На выходе: срез данных, таблицы 2.1–2.2.

# %%
codes = verify_item_codes()
codes

# %%
expected = {15: "Wheat", 44: "Barley", 56: "Maize (corn)", 27: "Rice"}
found = {int(r.code): r["name"] for _, r in codes.iterrows() if int(r.code) in expected}
for c, n in expected.items():
    print(f"код {c:>3}: ожидается «{n}» ->", found.get(c, "НЕ НАЙДЕН в справочнике"))
print("Всего кодов зерновых в справочнике:", len(codes))

# %%
CSV_OK = csv_is_real(CSV_MAIN)
if CSV_OK:
    df, meta = load_cereals()
    df.to_parquet(os.path.join(INTERIM, "cereals.parquet"))
    with open(os.path.join(INTERIM, "load_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
else:
    df, meta = load_cached()
    print("ВНИМАНИЕ: исходный CSV недоступен (Git LFS-указатель или файл отсутствует). "
          "Использован кэш предыдущего полного прогона: data/interim/cereals.parquet.")

CFG["yield_divisor"] = infer_yield_divisor(df)
unit_txt = (meta.get("units") or {}).get("5412")
if unit_txt:
    assert units_divisor(unit_txt[0]) == CFG["yield_divisor"], \
        f"Unit={unit_txt} не согласуется с отношением урожайности к производству/площади"
mem_cut_mb = df.memory_usage(deep=False).sum()/1e6
print("Режим загрузки:", meta["mode"], "| Unit урожайности:", unit_txt or "не читался (кэш)",
      "| делитель в (2):", CFG["yield_divisor"])
print({k: v for k, v in meta.items() if k not in ("units", "note", "source")})
print(f"Память среза: {fm(mem_cut_mb, 1)} МБ")

# %% [markdown]
# Таблица 2.1 – Эффективность загрузки данных

# %%
tab21 = pd.DataFrame({
    "Показатель": ["Режим загрузки", "Всего строк исходного файла", "Строк после фильтра по элементам",
                   "Строк после фильтра по зерновым", "Столбцов сохранено",
                   "Оценка памяти полного импорта, ГБ", "Память итогового среза, МБ",
                   "Время чтения, с", "Делитель для перехода к т/га (2)"],
    "Значение": ["исходный CSV, чтение чанками" if meta["mode"] == "csv"
                 else "кэш предыдущего полного прогона (CSV недоступен)",
                 f"{fk(meta['rows_total_scanned'])}", f"{fk(meta['rows_elements'])}",
                 f"{fk(meta['rows_cereals'])}", len(USECOLS), "~2,3 (оценка первичного осмотра)",
                 f"{fm(mem_cut_mb, 1)}",
                 f"{meta['seconds']}" + ("" if meta["mode"] == "csv" else " (измерено в предыдущем прогоне)"),
                 f"{fk(CFG['yield_divisor'])}"]})
save_tab(tab21, "tab21_load_effect")

# %% [markdown]
# Объём данных после структурирования сократился более чем на порядок (таблица 2.1). Структура набора и справочников приведена в таблице 2.2. Значения флагов качества по `Flags.csv` [13]: A — официальные данные; E — оценка; I — значение, импутированное принимающей организацией; M — пропуск (данные не могут существовать); X — данные внешней организации. Единица урожайности определена автоматически (см. выше), формула (2) использует соответствующий делитель.
#
# Таблица 2.2 – Структура набора данных FAOSTAT

# %%
flags_ref = pd.read_csv(os.path.join(DATA_DIR, "Production_Crops_Livestock_E_Flags.csv"))
print(flags_ref.to_string(index=False))
unit_ru = {1000: "кг/га", 10000: "гг/га"}[CFG["yield_divisor"]]
tab22 = pd.DataFrame({
    "Поле": ["Area Code / Area", "Item Code / Item", "Element Code / Element", "Year Code",
             "Unit", "Value", "Flag"],
    "Тип в срезе": ["int16 / category", "int16 / category", "int16 / category", "int16",
                    "category", "float32", "category"],
    "Содержание": ["страна или регион-агрегат", "культура", "показатель (5412 / 5312 / 5510)",
                   "год", f"единица измерения (урожайность — {unit_ru})", "значение", "флаг качества"],
    "Справочник": ["AreaCodes.csv", "ItemCodes.csv", "Elements.csv", "–", "–", "–", "Flags.csv"]})
save_tab(tab22, "tab22_structure")

# %% [markdown]
# ## Раздел C. Аудит качества данных (Глава 2.2, задача 3)
#
# Оцениваются: пропуски и нули `Value`; флаги по годам (отдельно 2024 г. — часто E); агрегаты (`Area Code` ≥ 5000) как проблема структуры набора; исторические сущности без непрерывного ряда (USSR, Czechoslovakia, Yugoslavia, Sudan (former), Ethiopia PDR; ряды стран-преемников начинаются с 1992 г.); согласованность показателей по формулам (1)–(2), которая заодно подтверждает единицу измерения. По методологии FAO урожайность в одних странах вычисляется из производства и площади, а в других публикуется отдельным показателем [6], поэтому согласованность проверяется, а не предполагается. Нули урожайности при нулевой площади трактуются как «культура не выращивалась». Итог: таблица 2.3, рисунок 2.1.

# %%
agg_set, _ = aggregate_mask(df["area"].unique())
hist = [a for a in df["area"].cat.categories if any(t in str(a) for t in
        ("USSR", "Czechoslov", "Yugoslavia", "(former)", "PDR", "Serbia and Montenegro",
         "Northern Vietnam", "Southern Yemen", "Pacific Trust"))]
print("Агрегатов среди единиц Area в срезе:", len(agg_set), "| примеры:", sorted(list(agg_set))[:6])
print("Исторических сущностей:", len(hist), hist[:8])
for a in ("Russian Federation", "Ukraine", "Kazakhstan"):
    print(f"{a}: первый год наблюдений {df[df.area == a]['year'].min()}")

# %%
nan_share = df["value"].isna().mean()*100
zero_share = (df["value"] == 0).mean()*100
fl2024 = df[df.year == 2024]["flag"].value_counts(normalize=True)*100
fl_all = df["flag"].value_counts(normalize=True).head(6)*100
print(f"Пропуски Value: {fm(nan_share, 2)}% | нули: {fm(zero_share, 2)}%")
print("Флаги 2024 г., %:\n", fl2024.round(1).to_string())
print("Флаги всего периода, %:\n", fl_all.round(2).to_string())

# %%
# Согласованность (1)–(2): урожайность (т/га) против производства / площади, ряды пула 1992–2024
cons_rows = []
for a in POOL_AREAS:
    for it in POOL_ITEMS:
        w = pivot_series(df, a, it)
        g = w[(w.index >= 1992) & (w.index <= 2024)].dropna(subset=["yield_t_ha", "area_ha", "production_t"])
        ratio = g["production_t"]/g["area_ha"]                     # т/га по (1)
        rel = (ratio-g["yield_t_ha"]).abs()/g["yield_t_ha"]        # сравнение с (2)
        cons_rows.append({"area": a, "item": it, "n": len(g),
                          "share_diff_gt_1pct": (rel > CFG["consistency_tol"]).mean()*100,
                          "max_rel_diff_pct": rel.max()*100})
cons = pd.DataFrame(cons_rows)
print("Наибольшие расхождения (5 рядов пула из %d):" % len(cons))
print(cons.assign(area=cons["area"].map(ru), item=cons["item"].map(ru_crop)).sort_values("max_rel_diff_pct", ascending=False).head(5).round(2).to_string(index=False))
share_diff = cons.share_diff_gt_1pct.mean(); max_diff = cons.max_rel_diff_pct.max()
print(f"Средняя доля наблюдений с расхождением > 1%: {fm(share_diff, 1)}%")
if share_diff == 0:
    say(f"**Итог проверки.** Расхождений более 1 % не обнаружено ни в одном из {len(cons)} рядов "
        f"(максимальное относительное расхождение {fm(max_diff, 2)} %). Для этих рядов урожайность FAOSTAT "
        f"согласуется с отношением производства к убранной площади по формулам (1)–(2); проверка "
        f"одновременно подтверждает выбранный делитель единицы измерения. Расхождения, о возможности "
        f"которых говорит методология FAO [6], в выбранных рядах не проявились.")
else:
    say(f"**Итог проверки.** В среднем {fm(share_diff, 1)} % наблюдений расходятся с отношением производства к "
        f"площади более чем на 1 % (максимум {fm(max_diff, 1)} %); при межстрановых сравнениях это необходимо "
        f"учитывать [6].")

# %% [markdown]
# Таблица 2.3 – Показатели качества данных

# %%
tab23 = pd.DataFrame({
    "Показатель качества": ["Доля пропусков Value, %", "Доля нулевых Value, %",
        "Агрегатов среди единиц Area", "Исторических сущностей без непрерывного ряда",
        "Средняя доля наблюдений рядов пула с расхождением (1)–(2) > 1 %, %",
        "Доля флага E в 2024 г. (весь срез), %", "Нули урожайности при нулевой площади"],
    "Значение": [f"{fm(nan_share, 2)}", f"{fm(zero_share, 2)}", len(agg_set), len(hist),
        f"{fm(share_diff, 1)}", f"{fm(fl2024.get('E', 0), 1)}",
        "считаются пропуском (таблица 2.4)"]})
save_tab(tab23, "tab23_quality_audit")

# %%
sub = df[(df.element == "yield_raw") & (df.area.isin(POOL_AREAS))]
mat = sub.assign(flag=sub.flag.astype(object).fillna("-")).pivot_table(index="year", columns="flag",
        values="value", aggfunc="size", observed=True).fillna(0)
mat = mat.div(mat.sum(axis=1), axis=0)*100
fig, ax = plt.subplots(figsize=(9, 4.2))
sns.heatmap(mat[[c for c in ("A", "E", "I", "X", "-") if c in mat]], cmap="Greys",
            linewidths=0.3, cbar_kws={"label": "доля наблюдений, %"}, ax=ax)
ax.set_title("Распределение флагов качества по годам (ряды пула)")
ax.set_xlabel("Флаг качества"); ax.set_ylabel("Год"); ax.tick_params(axis="y", labelrotation=0, labelsize=7)
fig_save(fig, "fig21_flag_heatmap")

# %% [markdown]
# Рисунок 2.1 – Доля флагов качества наблюдений по годам для рядов пула (по столбцам: A, E, I, X)

# %%
if "E" in mat.columns and 2024 in mat.index:
    e_prev = mat.loc[1992:2019, "E"].mean()
    say(f"Доля оценочных значений (E) для рядов-кандидатов: в среднем {fm(e_prev, 1)} % за 1992–2019 гг. и "
        f"{fm(mat.loc[2024, 'E'], 1)} % в 2024 г. Влияние оценочного 2024 г. проверяется в разделе I.")

# %% [markdown]
# ## Раздел D. Очистка и подготовка (Глава 2.3, задача 4)
#
# Правила очистки приведены в таблице 2.4, применение каждого правила логируется. Выбросы на этом этапе не удаляются (рекомендация NIST [15]): они только помечаются в разделе H. Ряды с пропусками внутри окна не интерполируются, а отбрасываются (в `full_row_metrics` — через `dropna`, в разделе F — критерием «без пропусков»). Нулевая урожайность считается недостоверной записью и трактуется как пропуск: либо культура не выращивалась (площадь нулевая или отсутствует), либо при положительной площади указано нулевое производство. Строки с нулевой урожайностью удаляются, две причины подсчитываются отдельно; страны с такими записями выводятся ниже.
#
# Таблица 2.4 – Журнал применения правил очистки

# %%
key = ["area", "item", "year"]
log = []; work = df.copy()
before = len(work); work = work[~work["area"].isin(agg_set)]
log.append(("Удаление агрегатов (Area Code ≥ 5000)", before-len(work), ""))
before = len(work); work = work[work["flag"].astype(object).fillna("") != "M"]
log.append(("Удаление строк с флагом M (пропуск)", before-len(work), ""))
before = len(work); work = work[work["value"].notna()]
log.append(("Удаление строк с Value = NaN", before-len(work), "остаток после правила M"))

w_obj = work.assign(area=work["area"].astype(object), item=work["item"].astype(object))
ar = w_obj[w_obj["element"] == "area_ha"][key+["value"]].rename(columns={"value": "area_val"})
yz = w_obj[(w_obj["element"] == "yield_raw") & (w_obj["value"] == 0)][key].merge(ar, on=key, how="left")
zero_area = yz["area_val"].fillna(0) == 0
n_zero_area = int(zero_area.sum()); n_zero_pos = int((~zero_area).sum())
areas_pos = sorted(set(yz.loc[~zero_area, "area"]))
before = len(work); work = work[~((work["element"] == "yield_raw") & (work["value"] == 0)).values]
assert before-len(work) == len(yz)
log.append(("Урожайность = 0 при нулевой или пропущенной площади (культура не выращивалась)", n_zero_area, ""))
log.append(("Урожайность = 0 при положительной площади (недостоверная запись, считается пропуском)", n_zero_pos,
            "страны: " + (", ".join(areas_pos) or "нет") + "; в пуле: " + (", ".join(a for a in areas_pos if a in POOL_AREAS) or "нет")))
log.append((f"Перевод урожайности в т/га по формуле (2), делитель {fk(CFG['yield_divisor'])}", 0, "выполняется в pivot_series"))
journal = pd.DataFrame(log, columns=["Правило", "Снято строк", "Примечание"])
save_tab(journal, "tab24_cleaning_log")

# %%
df = work.reset_index(drop=True)
print(f"Строк после очистки: {fk(len(df))}")
df.to_parquet(os.path.join(INTERIM, "cereals_clean.parquet"))

# %% [markdown]
# ## Раздел E. Разведочные тесты (Глава 2.4; полная таблица — в приложении Б)
#
# Цель — недорого сравнить много вариантов и выбрать показатели для основного анализа. Порядок: (1) пилот на одном ряду — проверка кода; (2) масштабирование на пул из 14 стран × 3 культур функцией `full_row_metrics` (`n`, среднее, `a1`, `R²`, `V` по исходному ряду, `σ(d_t)` и MAD отклонений, число аномалий по (16)–(18), F-критерий (15)); (3) расчёт в двух окнах. Корректно сопоставить окна 1961–2024 и 1992–2024 можно лишь на рядах с полной историей: ряды России, Казахстана, Украины и Беларуси начинаются в 1992 г., и для них оба окна совпадают. Поэтому сравнение окон (таблица 2.5) выполняется только на рядах с полной историей.

# %%
sub_pool = df[df["area"].isin(POOL_AREAS) & df["item"].isin(POOL_ITEMS)]
pool_series = {}; res_w, res_r = [], []
for a in POOL_AREAS:
    for it in POOL_ITEMS:
        if not ((sub_pool["area"] == a) & (sub_pool["item"] == it)).any():
            continue
        w = pivot_series(sub_pool, a, it).reset_index()
        pool_series[(a, it)] = w
        for lst, win in ((res_w, CFG["window_full"]), (res_r, CFG["window_recent"])):
            m = full_row_metrics(w, *win)
            if m:
                lst.append({"area": a, "item": it, **m})
scout_w = pd.DataFrame(res_w); scout_r = pd.DataFrame(res_r)
assert CFG["window_recent"] == CFG["window_final"]
scout_full = pd.concat([scout_w.assign(window="1961–2024"), scout_r.assign(window="1992–2024")],
                       ignore_index=True).drop(columns="years")
scout_full.insert(0, "страна", scout_full["area"].map(ru))
scout_full.insert(1, "культура", scout_full["item"].map(ru_crop))
save_tab(scout_full, "appB_scouting_pool")
print(f"Пул: {len(POOL_AREAS)} стран × {len(POOL_ITEMS)} культуры; рядов с метриками: "
      f"{len(scout_w)} (1961–2024) и {len(scout_r)} (1992–2024)")

# %%
# Пилот: полный цикл на главном ряду
pilot = full_row_metrics(pool_series[MAIN_ROW], *CFG["window_final"])
print(ru(MAIN_ROW[0]), "/", ru_crop(MAIN_ROW[1]))
print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in pilot.items() if k != "years"})

# %% [markdown]
# Таблица 2.5 – Влияние окна на показатели рядов с полной историей 1961–2024 гг.

# %%
n_full = CFG["window_full"][1]-CFG["window_full"][0]+1
mrg = scout_w.merge(scout_r, on=["area", "item"], suffixes=("_full", "_rec"))
hist_rows = mrg[mrg["n_full"] == n_full]
tab25 = pd.DataFrame({
    "Показатель": ["Число рядов", "Средний R²", "Средний V по исходному ряду, %",
                   "Среднее число согласованных аномалий на ряд", "Средний годовой прирост a1, кг/га"],
    "Окно 1961–2024": [len(hist_rows), hist_rows["R2_full"].mean(), hist_rows["V_raw_full"].mean(),
                       hist_rows["n_anom_full"].mean(), hist_rows["a1_full"].mean()*1000],
    "Окно 1992–2024": [len(hist_rows), hist_rows["R2_rec"].mean(), hist_rows["V_raw_rec"].mean(),
                       hist_rows["n_anom_rec"].mean(), hist_rows["a1_rec"].mean()*1000]}).round(3).astype(object)
tab25.iloc[0, 1] = int(len(hist_rows)); tab25.iloc[0, 2] = int(len(hist_rows))
save_tab(tab25, "tab25_window_compare")

# %%
if len(hist_rows):
    say(f"Сравнение выполнено на {len(hist_rows)} рядах с полной историей; остальные {len(mrg)-len(hist_rows)} "
        f"рядов пула начинаются позже 1961 г., и для них окна совпадают. На рядах с полной историей средний R² "
        f"линейного тренда равен {fm(hist_rows['R2_full'].mean(), 2)} в окне 1961–2024 и "
        f"{fm(hist_rows['R2_rec'].mean(), 2)} в окне 1992–2024, средний V по исходному ряду — "
        f"{fm(hist_rows['V_raw_full'].mean(), 1)} % и {fm(hist_rows['V_raw_rec'].mean(), 1)} % соответственно. "
        f"В качестве итогового выбрано окно 1992–2024 гг. (n = 33): оно общее для всех стран пула, что "
        f"позволяет сравнивать страны на одном периоде; чувствительность к началу окна проверяется в "
        f"разделах H и I.")
else:
    say("В пуле нет рядов с полной историей 1961–2024 гг., сравнение окон невозможно.")

# %%
fig, ax = plt.subplots(figsize=(8.6, 5.4))
for k, it in enumerate(POOL_ITEMS):
    s_ = scout_r[scout_r["item"] == it]
    ax.scatter(s_["R2"], s_["V_raw"], s=55, marker=MARKERS[k],
               facecolors="none" if k < 2 else "0.7", edgecolors="black" if k < 2 else "0.3",
               label=ru_crop(it))
    for _, r in s_.iterrows():
        ax.annotate(AREA_CODE2.get(r["area"], r["area"][:2]), (r["R2"], r["V_raw"]),
                    textcoords="offset points", xytext=(4, 3), fontsize=6.5)
ax.axvline(0.5, color="0.5", ls="--", lw=0.8)
ax.set_xlabel("Качество линейного тренда, R²"); ax.set_ylabel("Коэффициент вариации V, %")
ax.set_title("Разведка пула рядов: вариация против качества тренда (1992–2024)")
ax.legend(title="Культура", loc="upper left", bbox_to_anchor=(1.01, 1))
fig_save(fig, "fig22_scout_scatter")

# %% [markdown]
# Рисунок 2.2 – Вариация и качество тренда рядов пула (точки подписаны кодами стран: RU – Россия, KZ – Казахстан, UA – Украина, BY – Беларусь, PL – Польша, DE – Германия, FR – Франция, US – США, CA – Канада, IN – Индия, CN – Китай, AR – Аргентина, AU – Австралия, TR – Турция)

# %%
hi = scout_r.sort_values("V_raw", ascending=False).head(3)
lo_r2 = scout_r.sort_values("R2").head(3)
say("По рисунку 2.2 наибольшая вариация исходного ряда наблюдается у рядов: "
    + "; ".join(f"{ru(r['area'])} ({ru_crop(r['item'])}, V = {fm(r['V_raw'], 1)} %)" for _, r in hi.iterrows())
    + ". Наименее выраженный линейный тренд — у рядов: "
    + "; ".join(f"{ru(r['area'])} ({ru_crop(r['item'])}, R² = {fm(r['R2'], 3)})" for _, r in lo_r2.iterrows()) + ".")

# %% [markdown]
# ## Раздел F. Выбор итогового набора (Глава 2.4)
#
# Практическая часть сокращается до минимального набора рядов, на котором все методы Главы 1 дают содержательный результат. Правила применяются к рядам пула в итоговом окне 1992–2024 гг.
#
# 1. **Жёсткие фильтры:** ряд без пропусков (n = 33) и доля официальных значений (флаг A) не ниже 90 %.
# 2. **Критерии покрытия теории** (пороги — в `CFG`):
#    T1 — выраженный линейный тренд (R² ≥ 0,8), формулы (11)–(13);
#    T2 — незначимый тренд (p ≥ 0,05): граница применимости линейной формы (11);
#    T3 — классическая Z-оценка отмечает согласованную аномалию, формула (16);
#    T4 — модифицированная Z-оценка отмечает год, не отмеченный Z-оценкой, формула (17) и ограничение Z-оценки на коротких рядах [15];
#    T5 — значения за внешними границами IQR (k = 3), формула (18);
#    T6 — F-критерий (15) значим у одного ряда набора (T6+) и незначим у другого (T6–);
#    T7 — робастная мера заметно отличается от классической: σ(d_t) / (1,4826·MAD) ≥ 2, формула (10) [14].
#    Критерий T8 — формула (3) — выполняется конструкцией набора: каждая культура представлена не менее чем в двух странах. Формулы (1)–(2), (4)–(9) и (14) применяются к каждому ряду.
# 3. **Минимальность:** из наборов вида «k стран × m культур» (2 ≤ k ≤ 3, 2 ≤ m ≤ 3), содержащих главный ряд и покрывающих T1–T7, перебором выбирается набор с наименьшим числом рядов; при равенстве — с наибольшим числом согласованных аномалий (больше материала для раздела H).
#
# Итог фиксируется в списке `SELECTED`, от которого зависят все дальнейшие разделы.

# %%
from itertools import combinations
crit = scout_r.copy()
crit["pass_no_gaps"] = crit["n"] == (CFG["window_final"][1]-CFG["window_final"][0]+1)
crit["pass_flagA"] = crit["shareA"] >= CFG["flag_A_share_min"]
crit["pass_12"] = crit["pass_no_gaps"] & crit["pass_flagA"]
ok = crit[crit["pass_12"]].copy()

THEORY = {"T1": "R² ≥ 0,8 (11)–(13)", "T2": "p тренда ≥ 0,05 (11)", "T3": "согл. аномалия по Z (16)",
          "T4": "M отмечает год, не отмеченный Z (17)", "T5": "вне границ IQR, k = 3 (18)",
          "T6+": "F значим (15)", "T6–": "F незначим (15)", "T7": "σ/(1,4826·MAD) ≥ 2 (10)"}
cov = pd.DataFrame({
    "T1": ok["R2"] >= CFG["R2_strong"], "T2": ok["p_trend"] >= CFG["p_notrend"],
    "T3": ok["n_z_cons"] >= 1, "T4": ok["n_m_not_z"] >= 1, "T5": ok["n_extreme"] >= 1,
    "T6+": ok["pF"] < CFG["alpha"], "T6–": ok["pF"] >= CFG["alpha"], "T7": ok["tail_ratio"] >= CFG["tail_ratio"]})
cov.index = pd.MultiIndex.from_frame(ok[["area", "item"]]); cov["n_anom"] = ok["n_anom"].values
crit_cols = list(THEORY)

sol_rows = []
for nc in range(CFG["min_countries"], CFG["max_countries"]+1):
    for C in combinations(POOL_AREAS, nc):
        if MAIN_ROW[0] not in C:
            continue
        for nk in range(CFG["min_crops"], CFG["max_crops"]+1):
            for Kc in combinations(POOL_ITEMS, nk):
                if MAIN_ROW[1] not in Kc:
                    continue
                S = [(a, i) for a in C for i in Kc]
                if not all(s in cov.index for s in S):
                    continue
                if all(cov.loc[S, t].any() for t in crit_cols):
                    sol_rows.append({"countries": C, "crops": Kc, "n_series": len(S),
                                     "n_anom": int(cov.loc[S, "n_anom"].sum())})
sol = pd.DataFrame(sol_rows).sort_values(["n_series", "n_anom"], ascending=[True, False], kind="stable").reset_index(drop=True)
assert len(sol), "не найдено ни одного набора, покрывающего критерии T1–T7"
best = sol.iloc[0]
SELECTED = [(a, i) for a in best["countries"] for i in best["crops"]]
SELECTED_AREAS = list(best["countries"]); SELECTED_ITEMS = list(best["crops"])
assert MAIN_ROW in SELECTED
print("Рядов в пуле, прошедших жёсткие фильтры:", len(ok), "из", len(crit))
print("Наборов, покрывающих T1–T7:", len(sol), "| выбран:", [ru(a) for a in SELECTED_AREAS], [ru_crop(i) for i in SELECTED_ITEMS])

# %% [markdown]
# Таблица 2.6 – Покрытие критериев теории рядами итогового набора («+» – критерий выполнен)

# %%
rows26 = []
for k in SELECTED:
    r = crit[(crit["area"] == k[0]) & (crit["item"] == k[1])].iloc[0]
    row = {"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "Доля A": round(r["shareA"], 3), "R²": round(r["R2"], 3),
           "V, %": round(r["V_raw"], 1), "Согл. аномалий": int(r["n_anom"])}
    row.update({t: "+" if bool(cov.loc[k, t]) else "–" for t in crit_cols})
    rows26.append(row)
tot = {"Страна": "Набор покрывает", "Культура": "", "Доля A": np.nan, "R²": np.nan, "V, %": np.nan,
       "Согл. аномалий": sum(r["Согл. аномалий"] for r in rows26)}
tot.update({t: "+" if any(r[t] == "+" for r in rows26) else "–" for t in crit_cols})
tab26 = pd.DataFrame(rows26+[tot])
save_tab(tab26, "tab26_theory_coverage")
tab26

# %% [markdown]
# Таблица 2.7 – Наборы «страны × культуры», покрывающие критерии T1–T7

# %%
tab27 = sol.assign(Страны=sol["countries"].map(lambda c: ", ".join(ru(a) for a in c)),
                   Культуры=sol["crops"].map(lambda c: ", ".join(ru_crop(i) for i in c)),
                   Выбран=["да"]+["нет"]*(len(sol)-1))[["Страны", "Культуры", "n_series", "n_anom", "Выбран"]] \
          .rename(columns={"n_series": "Число рядов", "n_anom": "Согл. аномалий"})
save_tab(tab27, "tab27_candidate_sets")
tab27

# %%
fail_pool = crit[~crit["pass_12"]]
fail_txt = "; ".join(f"{ru(r['area'])} / {ru_crop(r['item'])} (доля флага A {fm(r['shareA'], 3)})" for _, r in fail_pool.iterrows())
n_min = int((sol["n_series"] == best["n_series"]).sum())
say(f"**Результат отбора.** Жёсткие фильтры проходят {len(ok)} из {len(crit)} рядов пула"
    + (f" (не проходят: {fail_txt})" if len(fail_pool) else "") + f". Критерии T1–T7 одновременно покрывают {len(sol)} наборов; "
    f"наименьший размер — {int(best['n_series'])} рядов, таких наборов {n_min}. Выбран набор с наибольшим числом согласованных "
    f"аномалий ({int(best['n_anom'])}): страны — {', '.join(ru(a) for a in SELECTED_AREAS)}; культуры — "
    f"{', '.join(ru_crop(i) for i in SELECTED_ITEMS)}. Остальные ряды пула в основной анализ не входят и "
    f"представлены только разведочной таблицей (приложение Б). Рис (код 27 по справочнику: «{found.get(27, 'не найден')}») "
    f"в пул не включён по ограничению масштаба.")
print("SELECTED:", [(ru(a), ru_crop(i)) for a, i in SELECTED])

# %% [markdown]
# ## Раздел G. Основной анализ (Глава 3.1–3.3)
#
# Анализ выполняется для рядов из `SELECTED` в итоговом окне 1992–2024 гг. Для каждого ряда заранее вычисляются тренд (11)–(13) и относительные отклонения от него (14), которые используются в разделах G–I.

# %%
w0, w1 = CFG["window_final"]
series = {}
for k in SELECTED:
    w = pool_series[k]
    series[k] = w[(w["year"] >= w0) & (w["year"] <= w1)].dropna(subset=["yield_t_ha"]).reset_index(drop=True)
main_g = series[MAIN_ROW]
det_store = {k: detrended_pct(g["year"].values, g["yield_t_ha"].values) for k, g in series.items()}
print(len(series), "рядов в анализе; длины рядов:", sorted({len(v) for v in series.values()}))
print("Главный ряд:", ru(MAIN_ROW[0]), "/", ru_crop(MAIN_ROW[1]), "|", int(main_g.year.min()), "–", int(main_g.year.max()))

# %% [markdown]
# ### 3.1. Динамика урожайности (формулы (4)–(7))
#
# Цепные и базисные абсолютные приросты вычисляются по (4), темпы роста по (5), темпы прироста по (6), средние показатели ряда по (7) [1]. Таблица 3.1 приводит фрагмент (первые годы) для главного ряда, полная таблица — в приложении В; таблица 3.2 содержит средние показатели всех рядов. Базисные показатели зависят от первого года ряда: если он нетипичен по погодным условиям, прирост относительно него следует интерпретировать осторожно [1].
#
# Таблица 3.1 – Показатели динамики урожайности: Россия, пшеница (фрагмент)

# %%
yrs = main_g["year"].values; y = main_g["yield_t_ha"].values
res31, det31 = dynamics(y)
tab31 = pd.DataFrame({
    "Год": yrs[1:], "Урожайность, т/га": y[1:].round(3),
    "Δ цепной (4), т/га": det31["dy_chain"].round(3), "Δ базисный (4), т/га": det31["dy_base"].round(3),
    "T роста цепной (5), %": det31["tr_chain"].round(1), "T роста базисный (5), %": det31["tr_base"].round(1),
    "T прироста цепной (6), %": det31["tp_chain"].round(1), "T прироста базисный (6), %": det31["tp_base"].round(1)})
save_tab(tab31, "appC_dynamics_main_full")
tab31.head(8)

# %% [markdown]
# Таблица 3.2 – Средние показатели динамики урожайности по рядам, 1992–2024 гг.

# %%
rows = []
for k, g in series.items():
    r, _ = dynamics(g["yield_t_ha"].values)
    rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "Средний уровень ȳ, т/га": r["mean"],
                 "Средний абсолютный прирост Δ̄ (7), т/га в год": r["delta_avg"],
                 "Средний темп роста T̄ (7), %": r["T_avg"], "Базисный прирост за период, т/га": r["d_base_last"]})
tab32 = pd.DataFrame(rows).sort_values(["Культура", "Страна"]).round(3).reset_index(drop=True)
save_tab(tab32, "tab32_dynamics_summary")

# %%
def plot_dynamics(item, fname, num):
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for j, a in enumerate(SELECTED_AREAS):
        g = series[(a, item)]
        ax.plot(g["year"], g["yield_t_ha"], color=PALETTE[j], ls=LINESTYLES[j], marker=MARKERS[j],
                ms=3, lw=1.3, label=ru(a))
    ax.set_xlabel("Год"); ax.set_ylabel("Урожайность, т/га")
    ax.set_title(f"Урожайность: {ru_crop(item)}, {w0}–{w1} гг."); ax.legend(ncol=3, fontsize=8)
    fig_save(fig, fname)
    say(f"Рисунок 3.{num} – Урожайность {CROP_GEN.get(item, ru_crop(item))} по странам, {w0}–{w1} гг.")

for n_, it in enumerate(SELECTED_ITEMS, start=1):
    plot_dynamics(it, f"fig3{n_}_dyn", n_)

# %% [markdown]
# ### 3.2. Вариация урожайности (формулы (8)–(10))
#
# Для каждого ряда вычисляются дисперсионные показатели (8), коэффициент вариации (9) и робастные меры MAD и IQR (10) [14]; MAD считается функцией `scipy.stats.median_abs_deviation` [25]. Чтобы показать влияние тренда, те же меры считаются для относительных отклонений `d_t` (14): коэффициент вариации исходного ряда смешивает направленный рост и колебания вокруг него, тогда как `σ(d_t)` характеризует только колебания [3; 5].
#
# Таблица 3.3 – Показатели вариации урожайности и отклонений от тренда, 1992–2024 гг.

# %%
rows = []
for k, g in series.items():
    v = variation(g["yield_t_ha"].values); vd = variation(det_store[k][1])
    rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "ȳ, т/га": v["mean"], "s, т/га": v["s"],
                 "V, %": v["V"], "R, т/га": v["R"], "MAD, т/га": v["MAD"], "IQR, т/га": v["IQR"],
                 "σ(d_t), %": vd["s"], "MAD(d_t), %": vd["MAD"],
                 "σ/(1,4826·MAD)": vd["s"]/(1.4826*vd["MAD"])})
tab33 = pd.DataFrame(rows).sort_values(["Культура", "Страна"]).round(3).reset_index(drop=True)
save_tab(tab33, "tab33_variation")

# %%
gt = int((tab33["V, %"] > tab33["σ(d_t), %"]).sum())
diff = (tab33["V, %"]-tab33["σ(d_t), %"]); i_max = diff.idxmax()
i_tail = tab33["σ/(1,4826·MAD)"].idxmax()
say(f"У {gt} из {len(tab33)} рядов коэффициент вариации исходного ряда V превышает σ(d_t): часть изменчивости "
    f"объясняется трендом. Наибольшая разница — у ряда «{tab33.loc[i_max, 'Страна']}, {tab33.loc[i_max, 'Культура']}» "
    f"(V = {fm(tab33.loc[i_max, 'V, %'], 1)} %, σ(d_t) = {fm(tab33.loc[i_max, 'σ(d_t), %'], 1)} %). Робастная мера расходится "
    f"с классической сильнее всего у ряда «{tab33.loc[i_tail, 'Страна']}, {tab33.loc[i_tail, 'Культура']}»: "
    f"σ(d_t) = {fm(tab33.loc[i_tail, 'σ(d_t), %'], 1)} % при MAD(d_t) = {fm(tab33.loc[i_tail, 'MAD(d_t), %'], 1)} %, то есть "
    f"стандартное отклонение определяется немногими крупными отклонениями [14].")

# %%
long_rows = []
for k, g in series.items():
    for y_, d_ in zip(g["yield_t_ha"].values, det_store[k][1]):
        long_rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "Урожайность, т/га": y_, "d_t, %": d_})
long_ = pd.DataFrame(long_rows)
fig, axes = plt.subplots(2, len(SELECTED_ITEMS), figsize=(5.4*len(SELECTED_ITEMS), 7), squeeze=False)
for c, it in enumerate(SELECTED_ITEMS):
    sub_ = long_[long_["Культура"] == ru_crop(it)]
    for r, col in enumerate(("Урожайность, т/га", "d_t, %")):
        ax = axes[r, c]
        sns.boxplot(data=sub_, x="Страна", y=col, ax=ax, fill=False, color="black", width=0.5, linewidth=1.2)
        ax.set_title(ru_crop(it) + (": урожайность" if r == 0 else ": отклонения от тренда"), fontsize=10)
        ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=9)
        if r == 1:
            ax.axhline(0, color="0.5", lw=0.8)
fig.suptitle(f"Вариация урожайности по странам, {w0}–{w1} гг.")
fig.tight_layout()
fig_save(fig, "fig33_boxplots")

# %% [markdown]
# Рисунок 3.3 – Диаграммы размаха (seaborn) урожайности (верхний ряд) и относительных отклонений от тренда (нижний ряд) по странам

# %% [markdown]
# ### 3.3. Тренд и колебания вокруг тренда (формулы (11)–(15))
#
# Линейный тренд (11) оценивается методом наименьших квадратов (12) средствами `statsmodels` [22; 23]; качество — по (13). Правильность расчёта проверяется равенством сумм фактических и выровненных уровней [1]. Относительные отклонения `d_t` — формула (14). Для проверки изменчивости во времени ряд делится на две части (первые 16 лет против последних 17) и применяется F-критерий (15) к дисперсиям отклонений [5; 24]. В расчёте `F = s₁²/s₂²` (первая половина к второй), p-значение двустороннее, поэтому таблица показывает обе величины `s` и направление изменения. Критерий предполагает нормальность отклонений, а для урожайности она обычно не выполняется [5], поэтому результат используется как ориентир.
#
# Таблица 3.4 – Параметры линейного тренда и проверка изменчивости колебаний по половинам периода

# %%
rows = []; sum_err = []
for k, g in series.items():
    fit, d = det_store[k]; f = f_test_halves(d)
    sum_err.append(abs(g["yield_t_ha"].sum()-fit["yhat"].sum()))
    sig = f["p"] < CFG["alpha"]
    rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "a0": fit["a0"], "a1, т/га в год": fit["a1"],
                 "R²": fit["R2"], "p тренда": fit["p"], "s₁(d_t), %": f["s1"], "s₂(d_t), %": f["s2"],
                 "F (15)": f["F"], "p (F)": f["p"],
                 "Колебания во 2-й половине": f["direction"] if sig else "различия незначимы"})
tab34 = pd.DataFrame(rows).sort_values(["Культура", "Страна"]).reset_index(drop=True)
save_tab(tab34.round(4), "tab34_trend")
tab34.round(4)

# %%
sig_rows = tab34[tab34["p (F)"] < CFG["alpha"]]
weak = sig_rows[sig_rows["Колебания во 2-й половине"] == "слабее"]
strong = sig_rows[sig_rows["Колебания во 2-й половине"] == "сильнее"]
lst = lambda df_: ", ".join(f"{r['Страна']} ({r['Культура']})" for _, r in df_.iterrows()) or "таких рядов нет"
a1_main = det_store[MAIN_ROW][0]["a1"]*1000
say(f"Проверка Σy = Σŷ выполнена для всех рядов (наибольшее расхождение {fm(max(sum_err), 6)} т/га). По F-критерию "
    f"(двусторонний, α = 0,05) различия дисперсий отклонений между половинами периода значимы у {len(sig_rows)} из "
    f"{len(tab34)} рядов. Колебания во второй половине слабее, чем в первой, у: {lst(weak)}. Сильнее — у: {lst(strong)}. "
    f"Для главного ряда ({ru(MAIN_ROW[0])}, {ru_crop(MAIN_ROW[1])}) средний годовой прирост выровненного уровня равен "
    f"{fm(a1_main, 0)} кг/га; для сравнения, оценка для мировой урожайности пшеницы в [4] составляет около 33 кг/га в год "
    f"(сравниваются порядки величин: объекты и периоды различаются).")

# %%
# Подробный отчёт statsmodels по главному ряду
print(det_store[MAIN_ROW][0]["ols"].summary(xname=["const", "year"], yname="yield_t_ha"))

# %% [markdown]
# **Выбор формы тренда.** Согласно п. 1.2 форма выбирается по характеру ряда: прямая — при стабильных цепных приростах, показательная кривая — при стабильных цепных темпах прироста, парабола второй степени — при равномерно растущих или убывающих приростах [1]. Для проверки линейной формы (11) сравниваются коэффициенты детерминации трёх форм (на исходной шкале) и значимость квадратичного члена параболы.
#
# Таблица 3.5 – Сравнение форм тренда по коэффициенту детерминации

# %%
rows = []
for k, g in series.items():
    tf = trend_forms(g["year"].values, g["yield_t_ha"].values)
    rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "R² прямой": tf["R2_lin"],
                 "R² параболы": tf["R2_par"], "R² показательной": tf["R2_exp"], "p при t² (парабола)": tf["p_quad"]})
tab35 = pd.DataFrame(rows).sort_values(["Культура", "Страна"]).round(3).reset_index(drop=True)
save_tab(tab35, "tab35_trend_forms")

# %%
gain_par = (tab35["R² параболы"]-tab35["R² прямой"]); sig_q = tab35[tab35["p при t² (парабола)"] < CFG["alpha"]]
say(f"Прирост R² от перехода к параболе — от {fm(gain_par.min(), 3)} до {fm(gain_par.max(), 3)}; показательная кривая лучше прямой у "
    f"{int((tab35['R² показательной'] > tab35['R² прямой']).sum())} из {len(tab35)} рядов. Квадратичный член значим (p < 0,05) у "
    f"{len(sig_q)} рядов" + (": " + ", ".join(f"{r['Страна']} ({r['Культура']})" for _, r in sig_q.iterrows()) if len(sig_q) else "")
    + ". Линейная форма (11) принята как базовая в соответствии с [4], но у рядов со значимым квадратичным членом "
    "она описывает динамику хуже, что учитывается при интерпретации аномалий в начале ряда (раздел H).")

# %%
fit_m, d_m = det_store[MAIN_ROW]
ci = fit_m["ols"].get_prediction(fit_m["X"]).summary_frame(alpha=CFG["alpha"])      # доверительная полоса среднего тренда
fig, ax = plt.subplots(figsize=(8.6, 4.4))
ax.plot(main_g["year"], main_g["yield_t_ha"], "k-o", ms=3.5, lw=1.2, label="факт")
ax.plot(main_g["year"], fit_m["yhat"], "k--", lw=1.4, label=f"тренд (11): ŷ = {fm(fit_m['a0'], 2)} + {fm(fit_m['a1'], 4)}·t")
ax.fill_between(main_g["year"], ci["mean_ci_lower"], ci["mean_ci_upper"], color="0.6", alpha=0.3,
                label="95 %-й доверительный интервал тренда")
ax.set_xlabel("Год"); ax.set_ylabel("Урожайность, т/га")
ax.set_title(f"Линейный тренд: {ru(MAIN_ROW[0])} / {ru_crop(MAIN_ROW[1])} (R² = {fm(fit_m['R2'], 2)})")
ax.legend(fontsize=8)
fig_save(fig, "fig34_trend_main")

# %% [markdown]
# Рисунок 3.4 – Фактическая урожайность, линейный тренд и его доверительный интервал: Россия, пшеница

# %% [markdown]
# **Агрегирование по формуле (3).** Урожайность группы стран — это отношение суммарного производства к суммарной площади, а не простое среднее урожайностей: простое среднее не учитывает различия в площадях. Расчёт выполняется по схеме «разделение – применение – объединение» (`groupby`) [21] для каждой культуры набора.
#
# Таблица 3.6 – Взвешенная и простая урожайность группы стран, 2022 г.

# %%
DEMO_YEAR = 2022
rows = []
for k in SELECTED:
    r = series[k][series[k]["year"] == DEMO_YEAR].iloc[0]
    rows.append({"item": k[1], "area": k[0], "Q": r["production_t"], "A": r["area_ha"], "y": r["yield_t_ha"]})
dd = pd.DataFrame(rows)
grp = dd.groupby("item")                                                   # split
agg = grp[["Q", "A"]].sum()                                                # apply + combine
agg["Y_w"] = agg["Q"]/agg["A"]                                             # (3)
agg["Y_simple"] = grp["y"].mean()                                          # простое среднее
out_rows = []
for it in SELECTED_ITEMS:
    for r in dd[dd["item"] == it].itertuples():
        out_rows.append({"Культура": ru_crop(it), "Страна / показатель": ru(r.area), "Производство, тыс. т": r.Q/1e3,
                         "Площадь, тыс. га": r.A/1e3, "Урожайность, т/га": r.y})
    out_rows.append({"Культура": ru_crop(it), "Страна / показатель": "Группа: взвешенная по (3)",
                     "Производство, тыс. т": agg.loc[it, "Q"]/1e3, "Площадь, тыс. га": agg.loc[it, "A"]/1e3,
                     "Урожайность, т/га": agg.loc[it, "Y_w"]})
    out_rows.append({"Культура": ru_crop(it), "Страна / показатель": "Группа: простое среднее",
                     "Производство, тыс. т": np.nan, "Площадь, тыс. га": np.nan, "Урожайность, т/га": agg.loc[it, "Y_simple"]})
tab36 = pd.DataFrame(out_rows).round(3)
save_tab(tab36, "tab36_weighted_vs_simple")

# %%
parts = []
for it in SELECTED_ITEMS:
    sub_ = dd[dd["item"] == it]
    parts.append(f"{ru_crop(it)}: простое среднее {fm(agg.loc[it, 'Y_simple'], 2)} т/га, взвешенное по (3) {fm(agg.loc[it, 'Y_w'], 2)} т/га "
                 f"(разница {fm(abs(agg.loc[it, 'Y_simple']-agg.loc[it, 'Y_w']), 2)} т/га, "
                 f"{fm(abs(agg.loc[it, 'Y_simple']-agg.loc[it, 'Y_w'])/agg.loc[it, 'Y_w']*100, 1)} %; убранные площади стран различаются в "
                 f"{fm(sub_['A'].max()/sub_['A'].min(), 1)} раза)")
say(f"Результаты за {DEMO_YEAR} г.: " + "; ".join(parts) + ". Поэтому при агрегировании следует использовать формулу (3).")

# %% [markdown]
# ## Раздел H. Аномальные годы (Глава 3.4)
#
# К относительным отклонениям `d_t` каждого ряда применяются три признака: стандартизированное отклонение (16) при `|Z| > 3`; модифицированная Z-оценка (17) при `|M| > 3,5` [15]; границы межквартильного размаха (18) при `k = 1,5` (внутренние) и `k = 3` (внешние) [16]. Год считается согласованно аномальным, если его отметили не менее двух признаков; единичные срабатывания помечаются отдельно. Выявленные годы не удаляются [15]. Причины аномалий не устанавливаются предположениями: объяснение допускается только со ссылкой на источник, иначе — «причина требует проверки». Связь минимумов урожайности с минимумами осадков в литературе показана, например, для Ставропольского края [3].
#
# Таблица 3.7 – Годы, согласованно отмеченные признаками аномалий (не менее двух признаков из трёх)

# %%
an_rows = []; an_store = {}
for k, g in series.items():
    fit, d = det_store[k]; an = anomaly_flags(d); an_store[k] = an
    for i in np.where(an["hit_z"] | an["hit_m"] | an["hit_iqr"])[0]:
        nh = int(an["hit_z"][i]) + int(an["hit_m"][i]) + int(an["hit_iqr"][i])
        ext = bool(d[i] < an["bounds"][2] or d[i] > an["bounds"][3])
        an_rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "Год": int(g["year"][i]),
                        "d_t, %": round(d[i], 1), "Z (16)": round(an["Z"][i], 2), "M (17)": round(an["M"][i], 2),
                        "Z": "да" if an["hit_z"][i] else "–", "M": "да" if an["hit_m"][i] else "–",
                        "IQR": "да" if an["hit_iqr"][i] else "–", "Вне границ k = 3": "да" if ext else "–",
                        "Признаков": nh, "Статус": "согласованная" if nh >= 2 else "единичная"})
an_all = pd.DataFrame(an_rows)
save_tab(an_all, "appC_anomalies_full")
tab37 = an_all[an_all["Статус"] == "согласованная"].sort_values(["Культура", "Страна", "Год"]).reset_index(drop=True)
save_tab(tab37, "tab37_anomalies")

# %% [markdown]
# Таблица 3.8 – Три наибольших отрицательных отклонения от тренда: Россия, пшеница

# %%
d_main = det_store[MAIN_ROW][1]; an_m = an_store[MAIN_ROW]
order = np.argsort(d_main)[:3]
tab38 = pd.DataFrame({
    "Год": main_g["year"].values[order], "d_t, %": d_main[order].round(1),
    "Z (16)": an_m["Z"][order].round(2), "M (17)": an_m["M"][order].round(2),
    "Внутри внутренних границ IQR": ["да" if not an_m["hit_iqr"][i] else "нет" for i in order],
    "Согласованная аномалия": ["да" if an_m["consistent"][i] else "нет" for i in order]})
save_tab(tab38, "tab38_deepest_negative_main")

# %%
cons_main = main_g["year"].values[an_m["consistent"]]
lo_in, hi_in, lo_out, hi_out = an_m["bounds"]
inside = int((tab38["Внутри внутренних границ IQR"] == "да").sum())
say(f"Для главного ряда согласованно отмечены годы: {', '.join(map(str, cons_main)) or 'нет'}. Границы IQR "
    f"составляют от {fm(lo_in, 1)} % до {fm(hi_in, 1)} % (внутренние) и от {fm(lo_out, 1)} % до {fm(hi_out, 1)} % (внешние). "
    f"Три наибольших отрицательных отклонения (таблица 3.8) приходятся на {', '.join(map(str, tab38['Год']))} гг. "
    f"({', '.join(fm(v, 1)+' %' for v in tab38['d_t, %'])}); {inside} из 3 лежат внутри внутренних границ IQR, то есть "
    f"правило `k = 1,5` на коротком ряду консервативно и не выделяет такие провалы. Причины этих отклонений "
    f"требуют проверки по источникам (для Ставропольского края связь минимумов урожайности с минимумами осадков "
    f"показана в [3]).")

# %% [markdown]
# Таблица 3.9 – Число срабатываний признаков аномалий по всем рядам

# %%
tot_obs = sum(len(g) for g in series.values())
n_z = sum(int(a["hit_z"].sum()) for a in an_store.values())
n_m = sum(int(a["hit_m"].sum()) for a in an_store.values())
n_i = sum(int(a["hit_iqr"].sum()) for a in an_store.values())
n_x = int((an_all["Вне границ k = 3"] == "да").sum())
n_c = sum(int(a["consistent"].sum()) for a in an_store.values())
n_s = sum(int(a["single"].sum()) for a in an_store.values())
tab39 = pd.DataFrame({"Признак": ["|Z| > 3 (16)", "|M| > 3,5 (17)", "Вне внутренних границ IQR, k = 1,5 (18)",
                                  "Вне внешних границ IQR, k = 3 (18)",
                                  "Согласованные годы (≥ 2 признаков)", "Единичные срабатывания (1 признак)"],
                      "Число срабатываний": [n_z, n_m, n_i, n_x, n_c, n_s]})
save_tab(tab39, "tab39_signal_counts")

# %%
cmp_txt = "чаще" if n_m > n_z else ("реже" if n_m < n_z else "так же часто")
say(f"Всего проанализировано {tot_obs} наблюдений; хотя бы одним признаком помечено {n_c+n_s}, согласованно — {n_c}; "
    f"вне внешних границ (k = 3) — {n_x}. Робастный признак M срабатывает {cmp_txt}, чем классическая Z-оценка "
    f"({n_m} против {n_z} раз): Z-оценка на коротком ряду ограничена сверху величиной (n−1)/√n [15], а стандартное "
    f"отклонение чувствительно к самим выбросам.")

# %% [markdown]
# **Реализация через `groupby` и проверка.** Те же показатели вычисляются по схеме «разделение – применение – объединение» [21]: Z-оценка — через `transform` (стандартизация внутри группы), квартили — методом `quantile`, MAD — функцией `scipy.stats.median_abs_deviation` [25]. Результаты сопоставляются с покадровым расчётом функций раздела A; для (17) проверяется, что формула с коэффициентом 0,6745 совпадает с вариантом `scale='normal'`.

# %%
long_dt = pd.concat([pd.DataFrame({"area": k[0], "item": k[1], "year": series[k]["year"].values,
                                   "d_t": det_store[k][1]}) for k in SELECTED], ignore_index=True)
g_ = long_dt.groupby(["area", "item"])["d_t"]
long_dt["Z_gb"] = g_.transform(lambda s_: (s_-s_.mean())/s_.std(ddof=1))           # (16)
quart = g_.quantile([0.25, 0.75]).unstack()                                       # квартили для (18)
mad_gb = g_.agg(stats.median_abs_deviation)                                       # MAD (10)
mad_norm = g_.agg(lambda s_: stats.median_abs_deviation(s_, scale="normal"))      # scale='normal'
checks = []
for k in SELECTED:
    d = det_store[k][1]; an = an_store[k]
    z_ok = np.allclose(long_dt[(long_dt.area == k[0]) & (long_dt.item == k[1])]["Z_gb"].values, an["Z"])
    q_ok = np.allclose(quart.loc[k].values, np.percentile(d, [25, 75]))
    m_ok = np.allclose(0.6745*(d-np.median(d))/mad_gb.loc[k], (d-np.median(d))/mad_norm.loc[k], rtol=1e-3)
    checks.append((z_ok, q_ok, m_ok))
print("Совпадение groupby-расчёта с функциями раздела A (Z, квартили, M по scale='normal'):", all(all(c) for c in checks))
assert all(all(c) for c in checks)

# %% [markdown]
# Таблица 3.10 – Чувствительность согласованных аномалий к началу окна

# %%
rows = []
EARLY_END = 1997
for k, g in series.items():
    an = an_store[k]; cy = g["year"].values[an["consistent"]]
    m0 = full_row_metrics(pool_series[k], *CFG["window_probe"])
    rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]),
                 f"Согл. аномалий, {w0}–{w1}": len(cy), f"из них в {w0}–{EARLY_END}": int((cy <= EARLY_END).sum()),
                 f"Согл. аномалий, {CFG['window_probe'][0]}–{w1}": m0["n_anom"] if m0 else np.nan,
                 f"R², {w0}–{w1}": round(det_store[k][0]["R2"], 3),
                 f"R², {CFG['window_probe'][0]}–{w1}": round(m0["R2"], 3) if m0 else np.nan})
tab310 = pd.DataFrame(rows).sort_values(["Культура", "Страна"]).reset_index(drop=True)
save_tab(tab310, "tab310_start_sensitivity")

# %%
c_full = int(tab310.iloc[:, 2].sum()); c_early = int(tab310.iloc[:, 3].sum()); c_probe = int(tab310.iloc[:, 4].sum())
say(f"Из {c_full} согласованных аномалий окна {w0}–{w1} {c_early} ({fm(c_early/max(c_full, 1)*100, 0)} %) приходятся на "
    f"{w0}–{EARLY_END} гг.; при начале окна в {CFG['window_probe'][0]} г. число согласованных аномалий равно {c_probe}. "
    f"Аномалии в начале ряда, таким образом, чувствительны к выбору окна и к линейной форме тренда, и их "
    f"интерпретация требует осторожности.")

# %%
def draw_dt(ax, k, title=None, annotate=True):
    g = series[k]; d = det_store[k][1]; an = an_store[k]; yrs_ = g["year"].values
    lo_i, hi_i, lo_o, hi_o = an["bounds"]
    ax.bar(yrs_, d, color="0.45", width=0.8)
    for v, ls in ((lo_i, ":"), (hi_i, ":"), (lo_o, "--"), (hi_o, "--")):
        ax.axhline(v, color="black", ls=ls, lw=1.0)
    ax.axhline(0, color="black", lw=0.8)
    idx = np.where(an["consistent"])[0]
    ax.scatter(yrs_[idx], d[idx], s=70, facecolors="none", edgecolors="black", linewidths=1.4, zorder=3)
    if annotate:
        for i in idx:
            ax.annotate(str(int(yrs_[i])), (yrs_[i], d[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_title(title or f"{ru(k[0])} / {ru_crop(k[1])}", fontsize=10)
    ax.set_xlabel("Год"); ax.set_ylabel("d_t, %")

fig, ax = plt.subplots(figsize=(8.6, 4.4))
draw_dt(ax, MAIN_ROW, f"Отклонения от тренда d_t (14): {ru(MAIN_ROW[0])} / {ru_crop(MAIN_ROW[1])}")
ax.plot([], [], color="black", ls=":", lw=1.0, label="внутренние границы IQR (k = 1,5)")
ax.plot([], [], color="black", ls="--", lw=1.0, label="внешние границы IQR (k = 3)")
ax.scatter([], [], s=70, facecolors="none", edgecolors="black", linewidths=1.4, label="согласованная аномалия")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
fig_save(fig, "fig35_anomaly_main")

# %% [markdown]
# Рисунок 3.5 – Относительные отклонения от тренда и границы IQR: Россия, пшеница (пунктир — внешние границы, точки — внутренние; кружком отмечены согласованные аномалии)

# %%
nI, nJ = len(SELECTED_AREAS), len(SELECTED_ITEMS)
fig, axes = plt.subplots(nI, nJ, figsize=(5.4*nJ, 2.9*nI), squeeze=False, sharex=True)
for i_, a in enumerate(SELECTED_AREAS):
    for j_, it in enumerate(SELECTED_ITEMS):
        draw_dt(axes[i_, j_], (a, it))
fig.suptitle("Отклонения от тренда d_t и границы IQR (точки – k = 1,5, пунктир – k = 3)")
fig.tight_layout()
fig_save(fig, "fig36_anomaly_panel")

# %% [markdown]
# Рисунок 3.6 – Относительные отклонения от тренда и границы IQR по всем рядам итогового набора (кружком отмечены согласованные аномалии)

# %% [markdown]
# ## Раздел I. Проверка устойчивости и выводы (Глава 3.5)
#
# Устойчивость показателей главного ряда проверяется тремя способами: сдвигом начала окна (1992 → 2000), исключением 2024 г. (оценочные значения E) и сверкой алгоритма МНК (`statsmodels.OLS` и `scipy.stats.linregress`). Влияние окна 1961–2024 оценено на рядах с полной историей в таблице 2.5: для главного ряда (данные с 1992 г.) такое окно невозможно.
#
# Таблица 3.11 – Чувствительность показателей главного ряда

# %%
variants = [("Окно 1992–2024 (основное)", (1992, 2024)), ("Окно 2000–2024", CFG["window_probe"]),
            ("Окно 1992–2023 (без 2024 г.)", (1992, 2023))]
rows = []
for name, win in variants:
    m = full_row_metrics(pool_series[MAIN_ROW], *win)
    rows.append({"Вариант": name, "n": m["n"], "a1, кг/га в год": m["a1"]*1000, "R²": m["R2"],
                 "V, %": m["V_raw"], "σ(d_t), %": m["s_det"], "Согласованных аномалий": m["n_anom"]})
lr = stats.linregress(main_g["year"].values, main_g["yield_t_ha"].values)
rows.append({"Вариант": "Сверка МНК: scipy.stats.linregress (окно 1992–2024)", "n": len(main_g),
             "a1, кг/га в год": lr.slope*1000, "R²": lr.rvalue**2, "V, %": np.nan, "σ(d_t), %": np.nan,
             "Согласованных аномалий": np.nan})
tab311 = pd.DataFrame(rows)
tab311["n"] = tab311["n"].astype(int); tab311["Согласованных аномалий"] = tab311["Согласованных аномалий"].astype("Int64")
tab311 = tab311.round(3)
save_tab(tab311, "tab311_robustness")

# %%
core3 = tab311.iloc[:3]
a1_rng = (core3["a1, кг/га в год"].min(), core3["a1, кг/га в год"].max())
r2_rng = (core3["R²"].min(), core3["R²"].max())
spread = (a1_rng[1]-a1_rng[0])/core3["a1, кг/га в год"].mean()
say(f"Годовой прирост тренда главного ряда в проверенных вариантах окна — от {fm(a1_rng[0], 0)} до {fm(a1_rng[1], 0)} кг/га, "
    f"R² — от {fm(r2_rng[0], 2)} до {fm(r2_rng[1], 2)}; разброс прироста составляет {fm(spread*100, 0)} % от среднего, что "
    f"{'позволяет считать оценку тренда устойчивой' if spread < 0.2 else 'говорит о заметной чувствительности оценки тренда к выбору окна'}. "
    f"Наклон по OLS и по linregress {'совпадает' if abs(tab311.iloc[0]['a1, кг/га в год']-tab311.iloc[3]['a1, кг/га в год']) < 1e-6 else 'различается'} "
    f"(это сверка реализации, а не независимая проверка).")

# %% [markdown]
# Таблица 3.12 – Ключевые показатели итоговых рядов, 1992–2024 гг.

# %%
rows = []
for k, g in series.items():
    fit, d = det_store[k]; v = variation(g["yield_t_ha"].values); vd = variation(d)
    an = an_store[k]
    rows.append({"Страна": ru(k[0]), "Культура": ru_crop(k[1]), "n": len(g), "ȳ, т/га": v["mean"],
                 "a1, кг/га в год": fit["a1"]*1000, "R²": fit["R2"], "p тренда": fit["p"], "V, %": v["V"],
                 "σ(d_t), %": vd["s"], "MAD(d_t), %": vd["MAD"], "Согл. аномалий": int(an["consistent"].sum()),
                 "Единичных": int(an["single"].sum()),
                 "Доля флага A": float((pool_series[k].query(f"{w0} <= year <= {w1}")["flag"] == "A").mean())})
tab312 = pd.DataFrame(rows).sort_values(["Культура", "Страна"]).round(3).reset_index(drop=True)
save_tab(tab312, "tab312_key_metrics")

# %%
t = tab312
top = lambda col, n=3, asc=False: "; ".join(f"{r['Страна']} ({r['Культура']}, {fm(r[col], 1)} %)"
                                            for _, r in t.sort_values(col, ascending=asc).head(n).iterrows())
strong_t = t[t["R²"] >= CFG["R2_strong"]]; weak_t = t[t["p тренда"] >= CFG["p_notrend"]]
by_crop = t.groupby("Культура")["Согл. аномалий"].sum()
crop_txt = ", ".join(f"{c} — {int(n)}" for c, n in by_crop.sort_values(ascending=False).items())
lst2 = lambda df_: ", ".join(f"{r['Страна']} ({r['Культура']}, R² = {fm(r['R²'], 3)})" for _, r in df_.iterrows()) or "таких рядов нет"
main_sd = t[(t['Страна'] == ru(MAIN_ROW[0])) & (t['Культура'] == ru_crop(MAIN_ROW[1]))]['σ(d_t), %'].iloc[0]
say("**Практически значимые выводы** (по таблицам 3.3–3.12):\n\n"
    f"1. Наибольший коэффициент вариации исходного ряда: {top('V, %')}. Наибольшие колебания вокруг тренда по σ(d_t): {top('σ(d_t), %')}.\n"
    f"2. Выраженный линейный тренд (R² ≥ 0,8): {lst2(strong_t)}. Незначимый тренд (p ≥ 0,05): {lst2(weak_t)}; для таких рядов линейный "
    f"тренд описывает динамику плохо, и мониторинг целесообразно вести по уровню и размаху, а не по трендовым показателям.\n"
    f"3. Согласованные аномалии по культурам: {crop_txt} (всего {int(by_crop.sum())}); {c_early} из {c_full} приходятся на {w0}–{EARLY_END} гг. "
    f"и зависят от начала окна (таблица 3.10).\n"
    f"4. Главный ряд ({ru(MAIN_ROW[0])}, {ru_crop(MAIN_ROW[1])}): прирост тренда около {fm(a1_main, 0)} кг/га в год, "
    f"σ(d_t) = {fm(main_sd, 1)} %, согласованные аномалии: {', '.join(map(str, cons_main)) or 'нет'}; наибольшие отрицательные отклонения — "
    f"{', '.join(map(str, tab38['Год']))} гг. (таблица 3.8), причины требуют проверки по источникам.\n"
    f"5. При агрегировании по группе стран применять формулу (3): простое среднее смещает результат (таблица 3.6).")

# %% [markdown]
# **Предложения и рекомендации (по результатам анализа).**
#
# 1. Для выявления аномальных лет использовать относительные отклонения от тренда `d_t` и правило согласованности (не менее двух признаков из трёх); одиночные срабатывания проверять отдельно, а не исключать автоматически. Модифицированную Z-оценку применять вместе с классической: на коротких рядах Z-оценка может не отметить очевидный выброс.
# 2. Перед трендовым анализом оценивать качество линейного тренда (R², значимость наклона, форма тренда); для рядов со слабым трендом вести мониторинг по уровню и размаху.
# 3. Учитывать флаги качества и оценочный характер последнего года (раздел I), а при сравнении стран — методологию расчёта урожайности в источнике [6].
# 4. Агрегировать урожайность по формуле (3) (производство / площадь), а не простым средним.
# 5. Воспроизводимость: фиксировать параметры в конфигурации, сохранять исходные и промежуточные данные и журнал очистки [28].

# %% [markdown]
# ## Раздел J. Экспорт и приложения

# %%
sample_in = df[(df["area"] == MAIN_ROW[0]) & (df["item"] == MAIN_ROW[1])] \
    .sort_values(["element", "year"]).head(10).copy()
for c in ("area", "item", "element", "flag"):
    sample_in[c] = sample_in[c].astype(str)
save_tab(sample_in, "appA_input_sample")
save_tab(tab312.head(10), "appA_output_sample")
print("Таблицы, сохранённые в этом прогоне:")
for f in sorted(set(ARTIFACTS["tables"])):
    print("  outputs/tables/" + f)
print("Рисунки, сохранённые в этом прогоне:")
for f in sorted(set(ARTIFACTS["figures"])):
    print("  outputs/figures/" + f)
stale = [os.path.join(d_, f) for d_, key_ in ((TABLES, "tables"), (FIGURES, "figures"))
         for f in sorted(os.listdir(d_)) if f not in set(ARTIFACTS[key_])]
print("Устаревшие файлы (не созданы этим прогоном, можно удалить):", stale or "нет")

# %% [markdown]
# **Приложения (для Word):** А — примеры входных и выходных данных (`appA_input_sample.csv`, `appA_output_sample.csv`); Б — разведочная таблица пула рядов (`appB_scouting_pool.csv`); В — полная таблица динамики главного ряда и полный список отмеченных лет (`appC_dynamics_main_full.csv`, `appC_anomalies_full.csv`).
#
# ## Правки текста Глав 1–2 для переноса в Word
#
# 1. **Прогноз не входит в работу.** Удалить: в Введении — формулировку задачи 6 «построить краткосрочный прогноз» (оставить выявление аномальных лет и выводы); в п. 1.3 — строку таблицы «Прогноз и точность» (формулы (19)–(20), MAE/RMSE/MAPE); источник [17] (Hyndman, оценка точности прогноза) — из списка с перенумерацией [18]–[28] → [17]–[27] во всём тексте. Метод `get_prediction` в п. 1.3 используется в ноутбуке для доверительного интервала тренда (рисунок 3.4) и остаётся.
# 2. **Формула (2) и единица урожайности.** Делитель определяется по данным (раздел B). Для использованной выгрузки урожайность выражена в кг/га (проверено по столбцу `Unit`), делитель равен 1000; в ранних версиях FAO — гг/га (делитель 10 000). В п. 1.2 указать обе единицы и привязать формулу (2) к используемой выгрузке.
# 3. **Формула (15).** Уточнить: `F = s₁²/s₂²` (первая половина периода к второй), p-значение двустороннее; в таблице 3.4 показываются обе величины `s` и направление изменения.
# 4. **Нумерация таблиц.** В п. 1.3 текст ссылается на «таблицу 1.3», подпись таблицы — «Таблица 1.2»: привести в соответствие.
# 5. **Пакет `faostat`.** В таблице п. 1.3 он указан для получения данных, но в практической части не используется (данные взяты из локального выгруженного CSV). Либо убрать его из таблицы и источник [20] из списка, либо добавить в Главу 2 демонстрацию запроса через API.
# 6. **Задача 5 введения.** Набор рядов определяется критериями раздела F: минимальный набор «страны × культуры», на котором работают все методы Главы 1 (формулы (1)–(18)); фактический состав — в таблицах 2.6–2.7.
# 7. **Оформление.** В Word подписи таблиц ставить над таблицами, рисунков — под рисунками; нумерация по главам (2.x, 3.x); практическая часть — 10–15 страниц печатного текста; большие таблицы — в приложения.
'''

def parse(src):
    cells, cur = [], None
    for line in src.splitlines():
        if line.startswith("# %%"):
            if cur is not None:
                cells.append(cur)
            tag = line[4:].strip()
            cur = {"kind": "markdown" if tag.startswith("[markdown]") else "code", "tag": tag, "lines": []}
        elif cur is not None:
            cur["lines"].append(line)
    if cur is not None:
        cells.append(cur)
    for c in cells:
        lines = c["lines"]
        if c["kind"] == "markdown":
            lines = [l[2:] if l.startswith("# ") else ("" if l.strip() == "#" else l) for l in lines]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        c["text"] = "\n".join(lines)
    return cells

def to_notebook(cells):
    nb_cells = []
    for i, c in enumerate(cells):
        src = c["text"].splitlines(keepends=True)
        base = {"id": f"kp-{i:03d}", "metadata": {}, "source": src}
        if c["kind"] == "markdown":
            nb_cells.append({"cell_type": "markdown", **base})
        else:
            nb_cells.append({"cell_type": "code", "execution_count": None, "outputs": [], **base})
    return {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}

def write_core(cells):
    body = "\n\n".join(c["text"] for c in cells if c["kind"] == "code" and c["tag"] == "core")
    header = ('''# -*- coding: utf-8 -*-
"""kp_core.py — ядро расчётов курсового проекта (формулы (1)–(20) текста Главы 1).

ФАЙЛ СГЕНЕРИРОВАН build_notebook.py из ячеек раздела A ноутбука (тег `core`); вручную не редактировать.
Загрузка данных, аудит, статистические функции — те же, что выполняются в kp_yield_analysis.ipynb.
"""
import os, re, time, math, json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

''')
    with open(CORE_PATH, "w", encoding="utf-8") as f:
        f.write(header + body + "\n")

def execute(nb_path):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(nb_path, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
    nbformat.write(nb, nb_path)

if __name__ == "__main__":
    cells = parse(SRC)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        json.dump(to_notebook(cells), f, ensure_ascii=False, indent=1)
    write_core(cells)
    print(f"Ноутбук: {len(cells)} ячеек -> {NB_PATH}")
    if "--execute" in sys.argv:
        execute(NB_PATH)
        print("Ноутбук выполнен.")
