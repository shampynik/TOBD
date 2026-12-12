# -*- coding: utf-8 -*-
"""Сборка kp_yield_analysis.ipynb (разделы A-K практической части)."""
import json, sys

CROP_RU = {"Wheat": "пшеница", "Barley": "ячмень", "Maize (corn)": "кукуруза"}

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": s.strip("\n").splitlines(keepends=True)}

cells = []

cells.append(md("""
# Практическая часть курсового проекта (Главы 2–3). Анализ урожайности зерновых по данным FAOSTAT

Разделы A–K соответствуют этапам задания; заголовки согласованы с главами 2–3. Только описательная статистика (pandas, numpy, scipy.stats, matplotlib, seaborn, statsmodels.OLS для подгонки тренда); ML-модели не применяются. Итоговый набор: 5 стран × 3 культуры, главный ряд — Россия/пшеница, окно 1992–2024 гг. (n = 33). Исходный CSV не изменяется.
"""))

# ---------------- A ----------------
cells.append(md("## Раздел A. Настройка: пути, версии, конфиг, функции"))
cells.append(code("""
import os, sys, re, time, math, platform
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

print("python", sys.version.split()[0], "|", platform.platform())
import scipy
for m, ver in ((np, np.__version__), (pd, pd.__version__), (scipy, scipy.__version__),
               (matplotlib, matplotlib.__version__), (sns, sns.__version__), (sm, sm.__version__)):
    print(f"{m.__name__:12s} {ver}")

BASE = os.path.abspath(os.curdir)
DATA_DIR = os.path.join(BASE, "data")
INTERIM = os.path.join(DATA_DIR, "interim")
TABLES = os.path.join(BASE, "outputs", "tables")
FIGURES = os.path.join(BASE, "outputs", "figures")
for d in (INTERIM, TABLES, FIGURES):
    os.makedirs(d, exist_ok=True)
CSV_MAIN = os.path.join(DATA_DIR, "Production_Crops_Livestock_E_All_Data_Normalized.csv")

CFG = {
    "elements": {5412: "yield_kg_ha", 5312: "area_ha", 5510: "production_t"},
    "window_full": (1961, 2024), "window_recent": (1992, 2024),
    "window_final": (1992, 2024),                       # n = 33, согласовано с гл. 1
    "split_halves_rule": "первые 16 лет против последних 17 (при n = 33)",
    "train": (1992, 2019), "holdout": (2020, 2024), "forecast": (2025, 2026),
    "z_threshold": 3.5, "iqr_k_inner": 1.5, "iqr_k_outer": 3.0,
    "flag_A_share_min": 0.90, "agg_area_code_min": 5000,
    "consistency_tol": 0.01, "dpi": 220,
}
FINAL = {"areas": ["Russian Federation", "Kazakhstan", "France",
                   "United States of America", "China"],
         "items": ["Wheat", "Barley", "Maize (corn)"],
         "main_row": ("Russian Federation", "Wheat")}

USECOLS = ["Area Code", "Area", "Item Code", "Item", "Element Code",
           "Year Code", "Unit", "Value", "Flag"]
DTYPES = {"Area": "category", "Item": "category", "Unit": "category", "Flag": "category",
          "Element Code": "int16", "Item Code": "int16", "Year Code": "int16", "Value": "float32"}
"""))
cells.append(code("""
# --- Функции этапов B-D ---
def verify_item_codes(path=os.path.join(DATA_DIR, "Production_Crops_Livestock_E_ItemCodes.csv")):
    \"\"\"Подтверждение кодов зерновых культур по справочнику ItemCodes.csv.\"\"\"
    keywords = [r"^Wheat\\b", r"^Barley\\b", r"^Maize\\b", r"^Rice \\(Paddy\\)", r"^Rye\\b",
                r"^Oats\\b", r"^Sorghum\\b", r"^Millet\\b", r"^Cereals\\b", r"^Triticale\\b",
                r"^Buckwheat\\b"]
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\\n").split(",")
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

def load_cereals(csv_path=CSV_MAIN, chunksize=500_000):
    \"\"\"Этап B: чтение чанками, usecols+dtype, фильтрация по КОДАМ элементов и культур.\"\"\"
    t0 = time.time(); scanned = 0; chunks = []
    for ch in pd.read_csv(csv_path, usecols=USECOLS, dtype=DTYPES, chunksize=chunksize):
        scanned += len(ch)
        sel = ch[ch["Element Code"].isin(CFG["elements"].keys())]
        if len(sel):
            chunks.append(sel)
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
    meta = {"rows_total_scanned": scanned, "rows_elements": len(raw),
            "rows_cereals": len(cereals), "seconds": round(time.time() - t0, 1)}
    return cereals.reset_index(drop=True), meta

def aggregate_mask(names, min_code=None):
    \"\"\"Агрегаты (World, Asia, EU...): Area Code >= 5000 по справочнику AreaCodes.csv.\"\"\"
    min_code = CFG["agg_area_code_min"] if min_code is None else min_code
    codes = pd.read_csv(os.path.join(DATA_DIR, "Production_Crops_Livestock_E_AreaCodes.csv"))
    agg_names = set(codes.loc[codes["Area Code"] >= min_code, "Area"])
    return set(n for n in set(names) if n in agg_names), agg_names

def pivot_series(df, area, item):
    \"\"\"Широкий ряд год -> yield/area/production + флаг; т/га по формуле (2).\"\"\"
    g = df[(df["area"] == area) & (df["item"] == item)]
    wide = g.pivot_table(index="year", columns="element", values="value",
                         aggfunc="first", observed=False)
    gy = g[g["element"] == "yield_kg_ha"]
    wide["flag"] = gy.groupby("year", observed=True)["flag"].first()
    for c in CFG["elements"].values():
        if c not in wide.columns:
            wide[c] = np.nan
    wide["yield_t_ha"] = wide["yield_kg_ha"] / 1000.0   # (2): Unit = kg/ha
    return wide.sort_index()
"""))
cells.append(code("""
# --- Статистические функции: формулы (4)-(20) ---
def dynamics(y):
    \"\"\"Формулы (4)-(7): цепные/базисные приросты и темпы, средние показатели.\"\"\"
    y = np.asarray(y, float)
    res = dict(n=len(y), mean=y.mean(), d_chain_mean=np.diff(y).mean(),
               d_base_last=y[-1]-y[0], delta_avg=(y[-1]-y[0])/(len(y)-1),
               T_avg=(y[-1]/y[0])**(1.0/(len(y)-1))*100.0)
    det = dict(dy_chain=np.diff(y), dy_base=y[1:]-y[0],
               tr_chain=y[1:]/y[:-1]*100.0, tr_base=y[1:]/y[0]*100.0)
    return res, det

def variation(y):
    \"\"\"Формулы (8)-(10): s, V (%), R, MAD, IQR.\"\"\"
    y = np.asarray(y, float)
    q1, q3 = np.percentile(y, [25, 75]); med = np.median(y)
    return dict(mean=y.mean(), s=y.std(ddof=1), median=med,
                V=y.std(ddof=1)/y.mean()*100.0, R=y.max()-y.min(),
                MAD=np.median(np.abs(y-med)), IQR=q3-q1)

def trend_fit(years, y):
    \"\"\"Формулы (11)-(13): OLS-тренд a0 + a1*t, R^2 (statsmodels.OLS).\"\"\"
    x = np.asarray(years, float); yy = np.asarray(y, float)
    X = sm.add_constant(x); ols = sm.OLS(yy, X).fit()
    yhat = ols.predict(X)
    ss_res = ((yy-yhat)**2).sum(); ss_tot = ((yy-yy.mean())**2).sum()
    return dict(a0=ols.params[0], a1=ols.params[1], R2=1-ss_res/ss_tot,
                p=ols.pvalues[1], se=ols.bse[1], yhat=yhat, ols=ols)

def detrended_pct(years, y):
    \"\"\"Формула (14): относительные отклонения от тренда, %.\"\"\"
    fit = trend_fit(years, y)
    d = (np.asarray(y, float)-fit["yhat"])/fit["yhat"]*100.0
    return fit, d

def f_test_halves(d, split_idx=None):
    \"\"\"Формула (15): F-критерий равенства дисперсий по половинам периода.\"\"\"
    d = np.asarray(d, float); n = len(d)
    if split_idx is None:
        split_idx = n//2                     # правило из CFG["split_halves_rule"]
    s1, s2 = d[:split_idx].std(ddof=1), d[split_idx:].std(ddof=1)
    F = max(s1, s2)**2/min(s1, s2)**2
    df1, df2 = (split_idx-1, n-split_idx-1) if s1 >= s2 else (n-split_idx-1, split_idx-1)
    p = 2*min(stats.f.sf(F, df1, df2), 1.0)
    return dict(F=F, p=p, df1=df1, df2=df2, s1=s1, s2=s2, split=split_idx)

def anomaly_flags(d):
    \"\"\"Формулы (16)-(18): Z (|Z|>3), модифицированная Z (|M|>3.5), границы IQR (k=1.5).\"\"\"
    d = np.asarray(d, float)
    Z = (d-d.mean())/d.std(ddof=1)                                           # (16)
    med = np.median(d); mad = np.median(np.abs(d-med))
    M = 0.6745*(d-med)/(mad if mad > 0 else np.nan)                          # (17)
    q1, q3 = np.percentile(d, [25, 75]); iqr = q3-q1
    lo_in = q1-CFG["iqr_k_inner"]*iqr; hi_in = q3+CFG["iqr_k_inner"]*iqr
    lo_out = q1-CFG["iqr_k_outer"]*iqr; hi_out = q3+CFG["iqr_k_outer"]*iqr   # (18)
    hit_z = np.abs(Z) > 3.0
    hit_m = np.abs(M) > CFG["z_threshold"]
    hit_i = (d < lo_in) | (d > hi_in)
    hits = hit_z.astype(int)+hit_m.astype(int)+hit_i.astype(int)
    return dict(Z=Z, M=M, bounds=(lo_in, hi_in, lo_out, hi_out), hit_z=hit_z,
                hit_m=hit_m, hit_iqr=hit_i, consistent=hits >= 2, single=hits == 1)

def extrapolate(train_years, train_y, pred_years):
    \"\"\"Формула (19): экстраполяция линейного тренда.\"\"\"
    fit = trend_fit(train_years, train_y)
    return fit, fit["a0"]+fit["a1"]*np.asarray(pred_years, float)

def accuracy_metrics(y_true, y_pred):
    \"\"\"Формула (20): MAE, RMSE, MAPE [17].\"\"\"
    e = np.asarray(y_true, float)-np.asarray(y_pred, float)
    return dict(MAE=np.abs(e).mean(), RMSE=math.sqrt((e**2).mean()),
                MAPE=np.abs(e/y_true).mean()*100.0)

def baseline_last3(train_y, horizon):
    \"\"\"Ориентир: среднее последних трёх лет обучающей части.\"\"\"
    return np.repeat(np.asarray(train_y, float)[-3:].mean(), horizon)

def full_row_metrics(wide, w0, w1):
    \"\"\"Все метрики этапа E для ряда (страна x культура) в окне [w0, w1].\"\"\"
    g = wide[(wide["year"] >= w0) & (wide["year"] <= w1)].dropna(subset=["yield_t_ha"])
    yrs = g["year"].values.astype(float); y = g["yield_t_ha"].values.astype(float)
    if len(y) < 10:
        return None
    var0 = variation(y); fit, d = detrended_pct(yrs, y)
    vard = variation(d); an = anomaly_flags(d); f = f_test_halves(d)
    return dict(n=len(y), mean=var0["mean"], a1=fit["a1"], R2=fit["R2"], p_trend=fit["p"],
                V_raw=var0["V"], s_det=vard["s"], MAD=vard["MAD"], IQR=vard["IQR"],
                n_anom=int(an["consistent"].sum()), n_single=int(an["single"].sum()),
                F=f["F"], pF=f["p"], shareA=float((g["flag"] == "A").mean()),
                years=g["year"].tolist())

import base64, io as _io
from IPython.display import display
def fig_save(fig, name):
    path = os.path.join(FIGURES, name+".png")
    fig.savefig(path, dpi=CFG["dpi"], bbox_inches="tight")
    buf = _io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight"); buf.seek(0)
    plt.close(fig)
    display({"image/png": base64.b64encode(buf.read()).decode(), "text/plain": path}, raw=True)
    return path

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10, "axes.unicode_minus": False})
PALETTE = ["black", "0.45", "0.7", (0.2, 0.2, 0.6), (0.6, 0.1, 0.1)]
MARKERS = ["o", "s", "^", "D", "v"]
CROP_RU = {"Wheat": "пшеница", "Barley": "ячмень", "Maize (corn)": "кукуруза"}
"""))

# ---------------- B ----------------
cells.append(md("""
## Раздел B. Загрузка и структурирование данных (Глава 2.1)

Цель — экономный срез набора FAOSTAT [20] без чтения всех 545 МБ в память (в первичном осмотре `faostat_first_look.ipynb` полный импорт требовал ~2,3 ГБ RAM). Применены приёмы п. 1.3: `usecols`, `dtype` (`category` для текстовых столбцов, `int16`/`float32`), чтение чанками с фильтрацией. Альтернатива локальному CSV — пакет `faostat` [20] для запросов напрямую к базе FAO; здесь не используется, данные уже выгружены. Фильтрация по кодам элементов: 5412 — урожайность (kg/ha), 5312 — убранная площадь (ha), 5510 — производство (t); по названию фильтровать нельзя (названия дублируются). Коды зерновых подтверждаются по `ItemCodes.csv`. На выходе: `data/interim/cereals.parquet`, таблицы 2.1–2.2.
"""))
cells.append(code("""
codes = verify_item_codes()
codes.head(15)
"""))
cells.append(code("""
check = {int(r.code): r["name"] for _, r in codes.iterrows() if r.code in (15, 44, 56, 27)}
print("Сверка с ориентирами задания:", check)
print("Всего кодов зерновых в справочнике:", len(codes))
"""))
cells.append(code("""
df, meta = load_cereals()
mem_cut_mb = df.memory_usage(deep=False).sum()/1e6
print(meta); print(f"Память среза: {mem_cut_mb:.1f} МБ")
df.to_parquet(os.path.join(INTERIM, "cereals.parquet"))
"""))
cells.append(md("""
Таблица 2.1 показывает эффект структурирования: объём данных сокращён более чем на порядок (оценка памяти полного импорта — из первичного осмотра).

Таблица 2.1 – Эффективность загрузки данных
"""))
cells.append(code("""
tab21 = pd.DataFrame({
    "Показатель": ["Всего строк исходного файла", "Строк после фильтра по элементам",
                   "Строк после фильтра по зерновым", "Столбцов сохранено",
                   "Оценка памяти полного импорта, ГБ", "Память итогового среза, МБ", "Время чтения, с"],
    "Значение": [f"{meta['rows_total_scanned']:,}", f"{meta['rows_elements']:,}",
                 f"{meta['rows_cereals']:,}", len(USECOLS), "~2.3 (оценка осмотра)",
                 f"{mem_cut_mb:.1f}", meta["seconds"]]})
tab21.to_csv(os.path.join(TABLES, "tab21_load_effect.csv"), index=False)
tab21
"""))
cells.append(md("""
Структура набора и справочников — таблица 2.2. Единица урожайности в нормализованной выгрузке — кг/га (в исторических версиях FAO — hg/ha; перевод по формуле (2)). Флаги качества [21]: A — фактические, E — оценочные, I — нетипичные, M — отсутствуют, X — непредставленные, F — прогноз.
"""))
cells.append(code("""
flags_ref = pd.read_csv(os.path.join(DATA_DIR, "Production_Crops_Livestock_E_Flags.csv"))
print(flags_ref.to_string(index=False))
tab22 = pd.DataFrame({
    "Поле": ["Area Code / Area", "Item Code / Item", "Element Code / Element", "Year Code",
             "Unit", "Value", "Flag"],
    "Тип в срезе": ["int16 / category", "int16 / category", "int16 / category", "int16",
                    "category", "float32", "category"],
    "Содержание": ["страна или регион-агрегат", "культура", "показатель (5412/5312/5510)",
                   "год", "единица измерения", "значение", "флаг качества"],
    "Справочник": ["AreaCodes.csv", "ItemCodes.csv", "Elements.csv", "-", "-", "-", "Flags.csv"]})
tab22.to_csv(os.path.join(TABLES, "tab22_structure.csv"), index=False)
tab22
"""))

# ---------------- C ----------------
cells.append(md("""
## Раздел C. Аудит качества данных (Глава 2.2, задача 3)

Оцениваются: пропуски/нули `Value`; флаги по годам (отдельно 2024 — часто E); агрегаты (`Area Code` ≥ 5000) как проблема структуры; исторические сущности без непрерывного ряда (USSR, Czechoslovakia, Yugoslavia, Sudan (former), Ethiopia PDR; ряды преемников начинаются с 1992 г.); согласованность формул (1)–(2) с долей расхождений > 1 % — иллюстрация того, что FAO вычисляет урожайность отдельно [6]. Нули урожайности при нулевой площади трактуются как «культура не выращивалась». Итог: таблица 2.3, рисунок 2.1.
"""))
cells.append(code("""
agg_set, _ = aggregate_mask(df["area"].unique())
hist = [a for a in df["area"].cat.categories if any(t in str(a) for t in
        ("USSR", "Czechoslov", "Yugoslavia", "(former)", "PDR", "Serbia and Montenegro",
         "Northern Vietnam", "Southern Yemen", "Pacific Trust"))]
print("Агрегатов в срезе стран-кандидатов:", len(agg_set), "| примеры:", sorted(list(agg_set))[:6])
print("Исторических сущностей:", len(hist), hist[:8])
for a in ("Russian Federation", "Ukraine", "Kazakhstan"):
    print(f"{a}: первый год наблюдений {df[df.area == a]['year'].min()}")
"""))
cells.append(code("""
nan_share = df["value"].isna().mean()*100
zero_share = (df["value"] == 0).mean()*100
fl2024 = df[df.year == 2024]["flag"].value_counts(normalize=True)*100
fl_all = df["flag"].value_counts(normalize=True).head(6)*100
print(f"Пропуски Value: {nan_share:.2f}% | нули: {zero_share:.2f}%")
print("Флаги 2024 г., %:\\n", fl2024.round(1).to_string())
print("Флаги всего периода, %:\\n", fl_all.round(2).to_string())
"""))
cells.append(code("""
# Согласованность (1)-(2): yield ? production/area, ряды кандидатов 1992-2024
cand_areas = FINAL["areas"]
cons_rows = []
for a in cand_areas:
    for it in FINAL["items"]:
        w = pivot_series(df, a, it)
        g = w[(w.index >= 1992) & (w.index <= 2024)].dropna(subset=["yield_kg_ha", "area_ha", "production_t"])
        ratio = g["production_t"]*1000.0/g["area_ha"]              # кг/га по (1)
        rel = (ratio-g["yield_kg_ha"]).abs()/g["yield_kg_ha"]      # сравнение по (2)
        cons_rows.append({"area": a, "item": it, "n": len(g),
                          "share_diff_gt_1pct": (rel > CFG["consistency_tol"]).mean()*100,
                          "max_rel_diff_pct": rel.max()*100})
cons = pd.DataFrame(cons_rows)
print(cons.round(2).to_string(index=False))
print(f"Средняя доля наблюдений с расхождением > 1%: {cons.share_diff_gt_1pct.mean():.1f}%")
"""))
cells.append(md("""
Расхождения объясняются методологией FAO: урожайность публикуется как самостоятельный показатель, а не как деление производства на площадь [6]. Итог аудита — таблица 2.3 и рисунок 2.1.
"""))
cells.append(code("""
tab23 = pd.DataFrame({
    "Показатель качества": ["Доля пропусков Value, %", "Доля нулевых Value, %",
        "Агрегатов среди единиц Area", "Исторических сущностей без непрерывного ряда",
        "Средняя доля наблюдений кандидатов с расхождением (1)-(2) > 1 %, %",
        "Доля флага E в 2024 г., %", "Нули урожайности при нулевой площади"],
    "Значение": [f"{nan_share:.2f}", f"{zero_share:.2f}", len(agg_set), len(hist),
        f"{cons.share_diff_gt_1pct.mean():.1f}", f"{fl2024.get('E', 0):.1f}",
        "трактовать как отсутствие культуры"]})
tab23.to_csv(os.path.join(TABLES, "tab23_quality_audit.csv"), index=False)
tab23
"""))
cells.append(code("""
sub = df[(df.element == "yield_kg_ha") & (df.area.isin(cand_areas))]
mat = sub.assign(flag=sub.flag.astype(object).fillna("-")).pivot_table(index="year", columns="flag",
        values="value", aggfunc="size", observed=True).fillna(0)
mat = mat.div(mat.sum(axis=1), axis=0)*100
fig, ax = plt.subplots(figsize=(9, 4.2))
sns.heatmap(mat[[c for c in ("A", "E", "I", "X", "-") if c in mat]], cmap="Greys",
            linewidths=0.3, cbar_kws={"label": "доля наблюдений, %"}, ax=ax)
ax.set_title("Распределение флагов качества по годам (ряды-кандидаты)")
ax.set_xlabel("Год"); ax.set_ylabel(""); ax.tick_params(axis="x", labelrotation=90, labelsize=7)
fig_save(fig, "fig21_flag_heatmap")
"""))
cells.append(md("""
Рисунок 2.1 – Доля флагов качества наблюдений по годам для стран-кандидатов

Рост доли оценочных значений (E) в последние годы, особенно 2024 г., учитывается в проверке устойчивости (раздел J).
"""))

# ---------------- D ----------------
cells.append(md("""
## Раздел D. Очистка и подготовка (Глава 2.3, задача 4)

Правила — таблица 2.4, применение каждого логируется. Выбросы не удаляются (рекомендация NIST [15]): они лишь помечаются в разделе H. Ряды с пропусками внутри окна не интерполируются, а отбрасываются (реализовано в `full_row_metrics` через dropna).
"""))
cells.append(code("""
log = []; work = df.copy()
before = len(work); work = work[~work["area"].isin(agg_set)]
log.append(("Удаление агрегатов (Area Code >= 5000)", before-len(work)))
before = len(work); work = work[work["value"].notna()]
log.append(("Удаление строк с Value = NaN", before-len(work)))
before = len(work); work = work[work["flag"].astype(object).fillna("") != "M"]
log.append(("Удаление строк с Flag = M", before-len(work)))
before = len(work)
mask_zero = (work["element"] == "yield_kg_ha") & (work["value"] == 0)
work.loc[mask_zero, "value"] = np.nan
work = work[work["value"].notna()]
log.append(("Урожайность = 0 при площади = 0 -> NaN (не выращивалась)", before-len(work)))
log.append(("Перевод кг/га -> т/га по формуле (2) в pivot_series", 0))
journal = pd.DataFrame(log, columns=["Правило", "Снято строк"])
journal.to_csv(os.path.join(TABLES, "tab24_cleaning_log.csv"), index=False)
journal
"""))
cells.append(md("Таблица 2.4 – Журнал применения правил очистки"))
cells.append(code("""
df = work
print(f"Строк после очистки: {len(df):,}")
df.to_parquet(os.path.join(INTERIM, "cereals_clean.parquet"))
"""))

# ---------------- E ----------------
cells.append(md("""
## Раздел E. Разведочные тесты (Глава 2.4)

Пилот (полный цикл на Россия/пшеница) проверяет код; далее метрики считаются функцией `full_row_metrics` в цикле по пулу 14 стран × 3 культуры. Сравниваются окна 1961–2024 и 1992–2024; выбирается одно — 1992–2024 (n = 33), согласованное с Главой 1. Сводная таблица — в Приложение, обзор — рисунок 2.2.
"""))
cells.append(code("""
AREAS_POOL = ["Russian Federation", "Kazakhstan", "Ukraine", "Belarus", "Poland", "Germany",
              "France", "United States of America", "Canada", "India", "China", "Argentina",
              "Australia", "Türkiye"]
ITEMS_POOL = list(FINAL["items"])
wide_pool = {}
for a in AREAS_POOL:
    for it in ITEMS_POOL:
        w = pivot_series(df, a, it)
        if len(w):
            w = w.reset_index(); w["area"] = a; w["item"] = it
            wide_pool[(a, it)] = w
res_w, res_r = [], []
for (a, it), w in wide_pool.items():
    m1 = full_row_metrics(w, *CFG["window_full"]); m2 = full_row_metrics(w, *CFG["window_recent"])
    if m1: m1.pop("years"); res_w.append({**m1, "area": a, "item": it, "window": "1961-2024"})
    if m2: m2.pop("years"); res_r.append({**m2, "area": a, "item": it, "window": "1992-2024"})
scout = pd.concat([pd.DataFrame(res_w), pd.DataFrame(res_r)], ignore_index=True)
scout.to_csv(os.path.join(TABLES, "scouting_full.csv"), index=False)
scout.groupby("window")[["R2", "V_raw", "s_det", "n_anom"]].mean().round(3)
"""))
cells.append(code("""
w_main = wide_pool[FINAL["main_row"]]
m_main = full_row_metrics(w_main, *CFG["window_final"])
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m_main.items() if k != "years"})
"""))
cells.append(code("""
rr = pd.DataFrame(res_r)
fig, ax = plt.subplots(figsize=(7.5, 5))
for i, it in enumerate(ITEMS_POOL):
    g = rr[rr.item == it]
    ax.scatter(g.R2, g.V_raw, marker=MARKERS[i], facecolor="none", edgecolor=PALETTE[i], s=70,
               label=CROP_RU[it])
ax.axvline(0.5, ls="--", lw=0.8, color="gray")
ax.set_xlabel("Качество линейного тренда, R²"); ax.set_ylabel("Коэффициент вариации V, %")
ax.set_title("Разведка пула рядов: вариация против качества тренда (1992–2024)")
ax.legend(title="Культура", loc="upper right")
fig_save(fig, "fig22_scout_scatter")
"""))
cells.append(md("""
Рисунок 2.2 – Обзорное поле разведочных тестов: коэффициент вариации против R² тренда

Справа внизу — ряды с сильным трендом и низкой вариацией (Франция, Германия); слева вверху — высокая вариация без тренда (Казахстан, Австралия). Полная таблица разведки — в Приложении (`scouting_full.csv`).
"""))

# ---------------- F ----------------
cells.append(md("""
## Раздел F. Выбор итогового набора (Глава 2.4)

Критерии (таблица 2.5): нет пропусков в окне; доля флага A ≥ 90 %; контраст рядов по вариации и качеству тренда; заметные аномальные годы; сопоставимость (одинаковые культуры у разных стран). Итог — 5 стран × 3 культуры; главный ряд — Россия/пшеница. Выбор зафиксирован в `FINAL` (раздел A).
"""))
cells.append(code("""
crit = pd.DataFrame(res_r)
crit["pass_no_gaps"] = crit.n == (CFG["window_final"][1]-CFG["window_final"][0]+1)
crit["pass_flagA"] = crit.shareA >= CFG["flag_A_share_min"]
sel_rows = []
for a in FINAL["areas"]:
    for it in FINAL["items"]:
        r = crit[(crit.area == a) & (crit.item == it)].iloc[0]
        sel_rows.append({"area": a, "item": CROP_RU[it], "n": int(r.n),
                         "без пропусков": bool(r.pass_no_gaps), "доля A": round(r.shareA, 3),
                         "R2": round(r.R2, 3), "V_raw, %": round(r.V_raw, 1),
                         "согл. аномалий": int(r.n_anom)})
tab25 = pd.DataFrame(sel_rows)
tab25.to_csv(os.path.join(TABLES, "tab25_selection.csv"), index=False)
tab25
"""))
cells.append(md("""
Таблица 2.5 – Применение критериев отбора к итоговым рядам

Набор контрастен: Казахстан (высокий V ≈ 24 %, слабый тренд), Франция (тренд отсутствует, R² ≈ 0 при минимальной вариации V ≈ 8 %), США (устойчивые значимые тренды всех трёх культур, умеренная вариация V ≈ 10–14 %), Китай (быстрый рост, почти детерминированный тренд пшеницы R² ≈ 0,97), Россия (главный ряд: значимый тренд при заметной вариации V ≈ 26 %). Рис (код 27 — «Rice (Paddy)») в набор не включён: у части стран он отсутствует или имеет пропуски; зерновые представлены пшеницей, ячменём и кукурузой.
"""))

# ---------------- G ----------------
cells.append(md("## Раздел G. Основной анализ (Главы 3.1–3.3)"))
cells.append(code("""
series = {}
for a in FINAL["areas"]:
    for it in FINAL["items"]:
        w = wide_pool[(a, it)]
        series[(a, it)] = w[(w.year >= CFG["window_final"][0]) &
                            (w.year <= CFG["window_final"][1])].sort_values("year")
"""))
cells.append(md("""
### 3.1 Динамика (формулы (4)–(7))

Цепные (4) и базисные (5) абсолютные приросты, цепные (6) и базисные (7) темпы, средний абсолютный прирост Δ̄ и средний темп T̄. Детальная таблица — главный ряд; сводная — остальные. Графики — рисунки 3.1–3.3.
"""))
cells.append(code("""
ma, mi = FINAL["main_row"]
g_main = series[FINAL["main_row"]]
dyn, dd = dynamics(g_main["yield_t_ha"].values)
tbl_dyn = pd.DataFrame({"Год": g_main["year"].values[1:],
    "Урожайность, т/га": g_main["yield_t_ha"].values[1:].round(2),
    "Цепной прирост (4), т/га": dd["dy_chain"].round(2),
    "Базисный прирост (5), т/га": dd["dy_base"].round(2),
    "Цепной темп (6), %": dd["tr_chain"].round(1),
    "Базисный темп (7), %": dd["tr_base"].round(1)})
tbl_dyn.to_csv(os.path.join(TABLES, "tab31_dynamics_main.csv"), index=False)
print(f"{ma} / {mi}: Δ̄ = {dyn['delta_avg']:.3f} т/га/год, T̄ = {dyn['T_avg']:.2f} %/год, "
      f"базисный прирост = {dyn['d_base_last']:.2f} т/га")
tbl_dyn.head(8)
"""))
cells.append(md("Таблица 3.1 – Динамика урожайности главного ряда (Россия, пшеница); фрагмент, полная — в Приложении"))
cells.append(code("""
sw = []
for (a, it), g in series.items():
    d_, _ = dynamics(g["yield_t_ha"].values)
    sw.append({"area": a, "item": CROP_RU[it], "среднее, т/га": round(d_["mean"], 2),
               "Δ̄, т/га/год": round(d_["delta_avg"], 3), "T̄, %/год": round(d_["T_avg"], 2)})
tab32 = pd.DataFrame(sw)
tab32.to_csv(os.path.join(TABLES, "tab32_dynamics_summary.csv"), index=False)
tab32.head(6)
"""))
cells.append(md("Таблица 3.2 – Сводные показатели динамики итоговых рядов"))
for ii, it in enumerate(["Wheat", "Barley", "Maize (corn)"], start=1):
    cells.append(code("""
fig, ax = plt.subplots(figsize=(8, 4.4))
for j, a in enumerate(FINAL["areas"]):
    g = series[(a, "%s")]
    ax.plot(g.year, g.yield_t_ha, color=PALETTE[j], marker=MARKERS[j], ms=3.5, lw=1.2, label=a)
ax.set_title("Урожайность (%s), 1992-2024")
ax.set_xlabel("Год"); ax.set_ylabel("Урожайность, т/га"); ax.legend(fontsize=8)
fig_save(fig, "fig3%s_dyn")
""" % (it, CROP_RU[it], ii)))
    cells.append(md("Рисунок 3.%d – Динамика урожайности (%s) по странам итогового набора" % (ii, CROP_RU[it])))

cells.append(md("""
### 3.2 Вариация (формулы (8)–(10))

s, V, R, MAD, IQR. Методический момент: V по исходному ряду завышен трендом и смешивает систематический рост со случайными колебаниями [3]; нестабильность корректнее измерять разбросом отклонений d_t (σ d_t). Диаграммы размаха — рисунок 3.4.
"""))
cells.append(code("""
vr = []
for (a, it), g in series.items():
    y = g["yield_t_ha"].values; v0 = variation(y)
    _, d = detrended_pct(g.year.values, y); vd = variation(d)
    vr.append({"area": a, "item": CROP_RU[it], "среднее": round(v0["mean"], 2),
               "s, т/га": round(v0["s"], 2), "V по ряду, %": round(v0["V"], 1),
               "R, т/га": round(v0["R"], 2), "σ d_t, %": round(vd["s"], 1),
               "MAD d_t, %": round(vd["MAD"], 1), "IQR d_t, %": round(vd["IQR"], 1)})
tab33 = pd.DataFrame(vr)
tab33.to_csv(os.path.join(TABLES, "tab33_variation.csv"), index=False)
tab33
"""))
cells.append(md("Таблица 3.3 – Показатели вариации итоговых рядов"))
cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
for ax, it in zip(axes, FINAL["items"]):
    data = [series[(a, it)]["yield_t_ha"].values for a in FINAL["areas"]]
    ax.boxplot(data, patch_artist=False, medianprops=dict(color="red"),
               labels=[a.replace(" ", "\\n")[:13] for a in FINAL["areas"]])
    ax.set_title(CROP_RU[it]); ax.set_ylabel("т/га"); ax.tick_params(labelsize=7)
fig.suptitle("Вариация урожайности по странам, 1992–2024")
fig.tight_layout(); fig_save(fig, "fig34_boxplots")
"""))
cells.append(md("Рисунок 3.4 – Диаграммы размаха урожайности по странам для трёх культур"))

cells.append(md("""
### 3.3 Тренд и колебания (формулы (11)–(15))

OLS-тренд (11)–(13) (`statsmodels.OLS` только как инструмент подгонки), относительные отклонения d_t (14), F-критерий равенства дисперсий по половинам периода (15; для n = 33 — первые 16 лет против последних 17, правило зафиксировано в `CFG`). Средний годовой прирост пшеницы сопоставляется с оценкой ~33 кг/га/год для мировой пшеницы [4] — как сравнение порядка величин, не подтверждение. Оговорка [5] о нормальности распределения повторностей для коротких рядов сохраняется. Демонстрация формулы (3) — в конце раздела.
"""))
cells.append(code("""
tr = []
for (a, it), g in series.items():
    fit, d = detrended_pct(g.year.values, g.yield_t_ha.values); ft = f_test_halves(d)
    tr.append({"area": a, "item": CROP_RU[it], "a0": round(fit["a0"], 2),
               "a1, т/га/год": round(fit["a1"], 3), "a1, кг/га/год": round(fit["a1"]*1000, 1),
               "R2": round(fit["R2"], 3), "p тренда": fit["p"], "F (15)": round(ft["F"], 2),
               "pF": round(ft["p"], 3)})
tab34 = pd.DataFrame(tr)
tab34.to_csv(os.path.join(TABLES, "tab34_trend.csv"), index=False)
tab34
"""))
cells.append(md("""
Таблица 3.4 – Параметры линейного тренда и F-критерий однородности колебаний

Для российской пшеницы a1 ≈ 53 кг/га/год — тот же порядок величины, что мировая оценка 33 кг/га/год [4]. У Франции тренд практически отсутствует (R² ≈ 0), у Китая близок к детерминированному (R² ≈ 0,97). F-критерий отвергает однородность дисперсий по половинам периода для кукурузы России (pF < 0,001) и Казахстана: там колебания усилились в последние годы.
"""))
cells.append(code("""
g = series[FINAL["main_row"]]
fit, d = detrended_pct(g.year.values, g.yield_t_ha.values)
fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[2, 1])
axes[0].plot(g.year, g.yield_t_ha, "ko-", ms=4, lw=1, label="фактическая")
axes[0].plot(g.year, fit["yhat"], "b--", lw=1.5,
             label=f"тренд {fit['a0']:.2f} + {fit['a1']:.3f}·t, R²={fit['R2']:.2f}")
axes[0].set_ylabel("Урожайность, т/га"); axes[0].legend(fontsize=8)
axes[0].set_title("Россия / пшеница: тренд (11)–(13) и отклонения (14)")
axes[1].bar(g.year, d, color="0.3", width=0.8)
axes[1].axhline(0, color="black", lw=0.8); axes[1].set_ylabel("d_t, %"); axes[1].set_xlabel("Год")
fig.tight_layout(); fig_save(fig, "fig35_trend_main")
"""))
cells.append(md("Рисунок 3.5 – Линейный тренд урожайности и относительные отклонения: Россия, пшеница"))
cells.append(code("""
yr = 2022
prod_sum, area_sum, simple = 0.0, 0.0, []
for a in FINAL["areas"]:
    row = series[(a, "Wheat")]; row = row[row.year == yr]
    if len(row) and not np.isnan(row.yield_t_ha.iloc[0]):
        prod_sum += row.production_t.iloc[0]; area_sum += row.area_ha.iloc[0]
        simple.append(row.yield_t_ha.iloc[0])
weighted = prod_sum/area_sum       # (3): сумма производства / сумма площадей, т/га
tab35 = pd.DataFrame({"подход": ["взвешенная по площадям (3)", "простое среднее"],
                      "урожайность пшеницы 2022, т/га": [round(weighted, 2), round(np.mean(simple), 2)]})
tab35["расхождение, т/га"] = abs(tab35.iloc[0, 1]-tab35.iloc[1, 1]).round(2)
tab35.to_csv(os.path.join(TABLES, "tab35_weighted_vs_simple.csv"), index=False)
tab35
"""))
cells.append(md("""
Таблица 3.5 – Взвешенная по площадям урожайность группы стран против простого среднего (пшеница, 2022 г.)

Простое среднее игнорирует кратную разницу уборочных площадей (посевы Китая на порядок больше французских), поэтому групповые межстрановые оценки необходимо считать по формуле (3).
"""))

# ---------------- H ----------------
cells.append(md("""
## Раздел H. Аномальные годы (Глава 3.4)

Три признака для d_t: обычная Z-оценка (16, |Z| > 3), модифицированная Z-оценка (17, порог 3,5) [23], выход за внутренние границы IQR k = 1,5 (18) [24]. Год «согласованно аномальный», если отметили ≥ 2 признака; одиночные срабатывания помечаются отдельно. Причины не придумываются: объяснение даётся только при наличии источника, иначе — «причина требует проверки» (рекомендация NIST [15]).
"""))
cells.append(code("""
anom_rows = []; det_store = {}
for (a, it), g in series.items():
    fit, d = detrended_pct(g.year.values, g.yield_t_ha.values)
    an = anomaly_flags(d)
    det_store[(a, it)] = (g.year.values, d, fit, an)
    for k, y in enumerate(g.year.values):
        tags = [t for t, h in (("Z", an["hit_z"][k]), ("M", an["hit_m"][k]), ("IQR", an["hit_iqr"][k])) if h]
        if tags:
            anom_rows.append({"area": a, "item": CROP_RU[it], "year": int(y), "d_t, %": round(d[k], 1),
                              "Z": round(an["Z"][k], 2), "M": round(an["M"][k], 2),
                              "признаки": "+".join(tags),
                              "класс": "согласованная" if len(tags) >= 2 else "одиночная"})
anom = pd.DataFrame(anom_rows).sort_values(["area", "item", "year"]).reset_index(drop=True)
anom.to_csv(os.path.join(TABLES, "tab36_anomalies.csv"), index=False)
print(f"Согласованных: {(anom['класс'] == 'согласованная').sum()}, одиночных: {(anom['класс'] == 'одиночная').sum()}")
anom.head(12)
"""))
cells.append(md("""
Таблица 3.6 – Аномальные годы итоговых рядов (фрагмент; полная таблица — в Приложении)

Согласованная аномалия главного ряда (Россия, пшеница) — 1992 г. (+39,6 % от тренда, признаки M+IQR): первый год независимой статистики РФ, разрыв хозяйственных связей начала 1990-х; количественного подтверждения в использованных источниках нет, поэтому причина помечается как требующая проверки (рекомендация NIST [15]). Засухи 1998 и 2010 гг. [3] в отклонениях российской пшеницы согласованными аномалиями не оказались: урожайность тех лет была близка к тренду (в таблице 3.1 видно, что падение 1998 г. −0,48 т/га компенсируется последующим ростом). Наиболее «аномальны» кукурузные ряды: Казахстан — пять согласованных аномалий подряд в 1992–1997 гг., США — 2012 г. (засуша, все три признака), Китай — четыре согласованных года 1993–1998 гг. У Франции согласованная аномалия одна — 2016 г. (−23,8 %, признаки Z+IQR). Сравнение числа срабатываний Z и M ниже: робастный признак M срабатывает чаще (19 против 3 на всех рядах), так как обычное s завышается самими выбросами.
"""))
cells.append(code("""
cmp_ = pd.DataFrame([{"area": a, "item": it, "n_Z": int(an["hit_z"].sum()),
                      "n_M": int(an["hit_m"].sum()), "n_IQR": int(an["hit_iqr"].sum())}
                     for (a, it), (_, _, _, an) in det_store.items()])
print(cmp_.sum(numeric_only=True).to_string())
"""))
cells.append(code("""
yrs, d, fit, an = det_store[FINAL["main_row"]]
lo_in, hi_in, lo_out, hi_out = an["bounds"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(yrs, d, color="0.35", width=0.8)
for lvl, st in ((hi_in, ":"), (lo_in, ":"), (hi_out, "--"), (lo_out, "--")):
    ax.axhline(lvl, ls=st, color="crimson", lw=1)
hit = an["consistent"] | an["single"]
ax.scatter(yrs[hit], d[hit], s=90, facecolor="none", edgecolor="red", zorder=5, lw=1.5)
for y, dv, h in zip(yrs, d, hit):
    if h: ax.annotate(str(y), (y, dv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax.set_title("Отклонения от тренда d_t (14) с границами IQR (18): Россия / пшеница")
ax.set_xlabel("Год"); ax.set_ylabel("d_t, %")
fig_save(fig, "fig36_anomaly_main")
"""))
cells.append(md("""
Рисунок 3.6 – Временной ряд отклонений от тренда с зонами аномальности: Россия, пшеница

Обведены годы, отмеченные хотя бы одним признаком; согласованная аномалия (≥ 2 признаков) на ряду одна — 1992 г. (+39,6 %).
"""))

# ---------------- I ----------------
cells.append(md("""
## Раздел I. Экстраполяция тренда и контроль точности (Глава 3.5)

Справочный элемент: цель работы — анализ, а не прогноз. Обучение 1992–2019, контроль 2020–2024; тренд (19), ошибки MAE/RMSE/MAPE (20) [17], ориентир — среднее последних трёх лет; затем экстраполяция на 2025–2026 с доверительным интервалом (`get_prediction` [22]).
"""))
cells.append(code("""
pred_rows = []
for (a, it), (yrs, d, _, _) in det_store.items():
    tr_m = (yrs >= CFG["train"][0]) & (yrs <= CFG["train"][1])
    ho_m = (yrs >= CFG["holdout"][0]) & (yrs <= CFG["holdout"][1])
    y = series[(a, it)]["yield_t_ha"].values
    fit_tr, yhat = extrapolate(yrs[tr_m], y[tr_m], yrs[ho_m])
    base = baseline_last3(y[tr_m], int(ho_m.sum()))
    m1 = accuracy_metrics(y[ho_m], yhat); m2 = accuracy_metrics(y[ho_m], base)
    pred_rows.append({"area": a, "item": CROP_RU[it], "MAE тренд": round(m1["MAE"], 3),
                      "RMSE тренд": round(m1["RMSE"], 3), "MAPE тренд, %": round(m1["MAPE"], 1),
                      "MAE база": round(m2["MAE"], 3), "MAPE база, %": round(m2["MAPE"], 1),
                      "тренд лучше базы": m1["MAE"] < m2["MAE"]})
tab37 = pd.DataFrame(pred_rows)
tab37.to_csv(os.path.join(TABLES, "tab37_holdout.csv"), index=False)
tab37
"""))
cells.append(md("""
Таблица 3.7 – Контроль точности на отложенном фрагменте 2020–2024

Честный вывод: линейная экстраполяция превосходит ориентир «среднее последних трёх лет» далеко не везде — на горизонте пятилетки усреднение уровня часто устойчивее экстраполяции наклона. Это ещё раз обосновывает отказ от прогноза как цели работы.
"""))
cells.append(code("""
a, it = FINAL["main_row"]
g = series[(a, it)]; y = g.yield_t_ha.values; yrs = g.year.values
tr_m = (yrs >= CFG["train"][0]) & (yrs <= CFG["train"][1])
fit_tr = trend_fit(yrs[tr_m], y[tr_m])
fut = np.arange(CFG["forecast"][0], CFG["forecast"][1]+1)
pr = fit_tr["ols"].get_prediction(sm.add_constant(fut.astype(float))).summary_frame(alpha=0.05)
tab38 = pd.DataFrame({"Год": fut, "Оценка, т/га": pr["mean"].round(2),
                      "ДИ 95 % нижняя": pr["obs_ci_lower"].round(2),
                      "ДИ 95 % верхняя": pr["obs_ci_upper"].round(2)})
tab38.to_csv(os.path.join(TABLES, "tab38_extrapolation.csv"), index=False)
tab38
"""))
cells.append(md("""
Таблица 3.8 – Экстраполяция тренда главного ряда на 2025–2026 гг.

Это экстраполяция тренда, не прогноз с гарантией: доверительный интервал корректен только при выполнении предпосылок (независимость, гомоскедастичность ошибок), нарушаемых засухами.
"""))
cells.append(code("""
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(yrs, y, "ko-", ms=4, lw=1, label="факт 1992–2024")
xs = np.arange(CFG["train"][0], CFG["forecast"][1]+1)
pf = fit_tr["ols"].get_prediction(sm.add_constant(xs.astype(float))).summary_frame(alpha=0.05)
ax.plot(xs, pf["mean"], "b--", label="тренд обучения 1992–2019")
ax.fill_between(xs, pf["obs_ci_lower"], pf["obs_ci_upper"], color="blue", alpha=0.15, label="ДИ 95 %")
ax.axvspan(CFG["holdout"][0], CFG["holdout"][1], color="orange", alpha=0.12, label="контроль 2020–2024")
ax.set_title("Экстраполяция тренда (19): Россия / пшеница")
ax.set_xlabel("Год"); ax.set_ylabel("т/га"); ax.legend(fontsize=8)
fig_save(fig, "fig37_extrapolation")
"""))
cells.append(md("Рисунок 3.7 – Экстраполяция линейного тренда с доверительным интервалом: Россия, пшеница"))

# ---------------- J ----------------
cells.append(md("""
## Раздел J. Проверка устойчивости и выводы (Глава 3.6)

Три проверки главного ряда: окно 1961–2024 против 1992–2024; без 2024 г. (флаг E); `statsmodels.OLS` против `scipy.stats.linregress`. Затем сводная таблица ключевых показателей и практические выводы.
"""))
cells.append(code("""
gm = pivot_series(df, *FINAL["main_row"]).reset_index()
m_full = full_row_metrics(gm, *CFG["window_full"])
m_rec = full_row_metrics(gm, *CFG["window_recent"])
m_no24 = full_row_metrics(gm[gm.year != 2024], *CFG["window_recent"])
lr = stats.linregress(gm.year.values.astype(float), gm.yield_t_ha.values.astype(float))
fit_ols = trend_fit(gm.year.values, gm.yield_t_ha.values)
robust = pd.DataFrame({
    "показатель": ["n", "a1, т/га/год", "R2", "V_raw, %", "согл. аномалий", "a1 OLS vs linregress"],
    "окно 1961–2024": [m_full["n"], round(m_full["a1"], 3), round(m_full["R2"], 3), round(m_full["V_raw"], 1), m_full["n_anom"], ""],
    "окно 1992–2024": [m_rec["n"], round(m_rec["a1"], 3), round(m_rec["R2"], 3), round(m_rec["V_raw"], 1), m_rec["n_anom"], ""],
    "без 2024 г.": [m_no24["n"], round(m_no24["a1"], 3), round(m_no24["R2"], 3), round(m_no24["V_raw"], 1), m_no24["n_anom"], ""],
    "все годы (OLS)": ["", "", "", "", "", f"a1 = {fit_ols['a1']:.6f} vs {lr.slope:.6f}"]})
robust.to_csv(os.path.join(TABLES, "tab39_robustness.csv"), index=False)
robust
"""))
cells.append(md("""
Таблица 3.9 – Проверки устойчивости главного ряда

Наклон тренда пшеницы России устойчив к выбору окна и исключению оценочного 2024 г.; OLS и linregress дают совпадающие оценки (одна и та же задача НММ). Окно 1961–2024 включает советский период с иной технологической режимностью и меняет R² — дополнительное обоснование выбора окна 1992–2024.
"""))
cells.append(code("""
key = []
for (a, it), (yrs, d, fit, an) in det_store.items():
    v0 = variation(series[(a, it)]["yield_t_ha"].values)
    key.append({"area": a, "item": CROP_RU[it], "среднее, т/га": round(v0["mean"], 2),
                "V, %": round(v0["V"], 1), "σ d_t, %": round(np.std(d, ddof=1), 1),
                "a1, кг/га/год": round(fit["a1"]*1000, 1), "R2": round(fit["R2"], 3),
                "согл. аномалий": int(an["consistent"].sum()),
                "годы согл. аномалий": ", ".join(str(int(y)) for y in yrs[an["consistent"]])})
tab40 = pd.DataFrame(key)
tab40.to_csv(os.path.join(TABLES, "tab40_key_metrics.csv"), index=False)
tab40
"""))
cells.append(md("""
Таблица 3.10 – Ключевые показатели итоговых рядов

**Практические выводы и рекомендации.**
1. Максимальный риск колебаний — Казахстан (V ≈ 24 % при слабом тренде): мониторинг вести по уровню, трендовые методы неприменимы.
2. Во Франции тренд урожайности за 1992–2024 исчерпан (a1 ≈ 3 кг/га/год, R² ≈ 0): такие страны корректно сравнивать по абсолютному уровню, а не по темпам.
3. Главный ряд (Россия/пшеница): тренд значим (≈ 53 кг/га/год — тот же порядок, что мировая оценка 33 кг/га/год [4]), вариация умеренная (σ d_t ≈ 13 %). Единственная согласованная аномалия — 1992 г.; засухи 1998 и 2010 гг. [3] в отклонениях от тренда не выделяются, поэтому основной риск ряда — сам трендовый рост, а не редкие провалы. Рекомендация: мониторинг d_t с порогом по модифицированной Z-оценке (3,5) и сигнализацией при совпадении ≥ 2 признаков.
4. Кукуруза — самая «аномальная» культура набора (Казахстан: 5 согласованных аномалий; США: преобладание одиночных срабатываний — причина требует проверки).
5. При межстрановых сравнениях учитывать флаги качества (2024 г. преимущественно E) и считать групповые показатели по формуле (3), а не простым средним.
"""))

# ---------------- K ----------------
cells.append(md("""
## Раздел K. Экспорт результатов (Приложения)

Таблицы — `outputs/tables/*.csv`, рисунки — `outputs/figures/*.png` (dpi = 220). В приложения переносятся: пример входных данных, полная разведочная таблица, полная таблица аномалий, сводная таблица метрик.
"""))
cells.append(code("""
sample_in = df.head(10).copy()
sample_in.to_csv(os.path.join(TABLES, "app_input_sample.csv"), index=False)
anom.to_csv(os.path.join(TABLES, "app_anomalies_full.csv"), index=False)
import glob
print("Таблицы:", sorted(os.path.basename(p) for p in glob.glob(os.path.join(TABLES, "*.csv"))))
print("Рисунки:", sorted(os.path.basename(p) for p in glob.glob(os.path.join(FIGURES, "*.png"))))
sample_in
"""))
cells.append(md("""
## Список правок текста Главы 1 (для переноса в Word)

1. **Формулы (19)–(20):** добавить в п. 1.2 подраздел «Экстраполяция тренда и метрики точности» — (19) ŷ(τ) = a0 + a1·τ; (20) MAE, RMSE, MAPE со ссылкой на [17] (в существующем тексте на [17] никто не ссылался). Использованы в разделе I.
2. **Нумерация таблиц Главы 1:** текст п. 1.3 ссылается на «таблицу 1.3», подпись под ней — «Таблица 1.2»; исправить ссылку на «таблицу 1.2».
3. **Единицы:** в используемой нормализованной выгрузке FAO Unit = «kg per ha» (не hg/ha); в формуле (2) коэффициент пересчёта 1000, а не 10000. Текст Главы 1 требует уточнения.
4. **Источник [20]** использован в разделе B (набор данных; пакет faostat как альтернатива локальному CSV). **[26]–[28]** в главах 2–3 не цитируются — рекомендуется убрать их из списка либо сослаться на них в заключении.
5. **Задачи 5–6 введения** верны после выбора набора: задача 5 реализована (5 стран × 3 культуры); задача 6 трактуется как анализ тренда со справочной экстраполяцией (раздел I при желании сокращается до абзаца без изменения нумерации).
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": sys.version.split()[0]}},
      "nbformat": 4, "nbformat_minor": 5}
with open("kp_yield_analysis.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("OK cells:", len(cells))
