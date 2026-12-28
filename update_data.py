import json
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

CONFIG_FILE = "config.json"
OUTPUT_FILE = "dashboard_data.json"


def load_config():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_ms_forms_excel(excel_path):
    if not os.path.exists(excel_path):
        return []

    df = pd.read_excel(excel_path, sheet_name=0)
    if df.empty:
        return []

    # Map columns dynamically so slight punctuation changes in MS Forms never break the script
    cols = list(df.columns)
    col_id = next((c for c in cols if c.strip().upper() == "ID"), cols[0])
    col_end = next((c for c in cols if "finalización" in c.lower() or "modificación" in c.lower()), None)
    col_name = next((c for c in cols if "nombre y apellido" in c.lower() or "razón social" in c.lower()), None)
    if not col_name:
        # Fallback to second 'Nombre' column if MS Forms named it 'Nombre2'
        name_cols = [c for c in cols if "nombre" in c.lower()]
        col_name = name_cols[-1] if name_cols else cols[4]

    col_oficial = next((c for c in cols if "oficial" in c.lower()), None)
    col_tesis = next((c for c in cols if "tesis" in c.lower()), None)

    ticker_cols = []
    for i in range(1, 6):
        tc = next((c for c in cols if f"ticker {i}" in c.lower() or f"activo #{i}" in c.lower() or f"etf #{i}" in c.lower()), None)
        if tc:
            ticker_cols.append(tc)

    if len(ticker_cols) < 5:
        raise ValueError(f"No se encontraron las 5 columnas de tickers en {excel_path}. Columnas detectadas: {cols}")

    # Sort by ID ascending so latest submission overwrites earlier ones if same participant submits twice
    if col_id in df.columns:
        df = df.sort_values(by=col_id, ascending=True)

    participants_map = {}
    for _, row in df.iterrows():
        raw_name = str(row.get(col_name, "")).strip()
        if not raw_name or raw_name.lower() == "nan":
            continue

        oficial = str(row.get(col_oficial, "Sin Asignar")).strip() if col_oficial else "Sin Asignar"
        if not oficial or oficial.lower() == "nan":
            oficial = "Sin Asignar"

        tesis = str(row.get(col_tesis, "")).strip() if col_tesis else ""
        if tesis.lower() == "nan":
            tesis = ""

        tickers = []
        for tc in ticker_cols:
            t = str(row.get(tc, "")).strip().upper().replace("$", "")
            if t and t != "NAN":
                tickers.append(t)

        if len(tickers) != 5:
            print(f"[WARN] Participante '{raw_name}' tiene {len(tickers)} tickers válidos ({tickers}). Se omite.")
            continue

        key = raw_name.lower()
        participants_map[key] = {
            "nombre": raw_name,
            "oficial": oficial,
            "tickers": tickers,
            "tesis": tesis,
        }

    return list(participants_map.values())


def fetch_prices(tickers, start_str, end_str):
    unique_tickers = sorted(list(set(tickers)))
    if not unique_tickers:
        return pd.DataFrame(), {}

    # Download a few extra days prior to start_str to capture the reference close right before start_date
    start_dt = datetime.strptime(start_str, "%Y-%m-%d") - timedelta(days=7)
    end_dt = datetime.strptime(end_str, "%Y-%m-%d") + timedelta(days=1)

    raw = yf.download(
        unique_tickers,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        return pd.DataFrame(), {t: "Sin datos" for t in unique_tickers}

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].copy()
    else:
        closes = raw[["Close"]].copy()
        closes.columns = unique_tickers

    closes = closes.ffill().dropna(how="all")

    # Anchor base price at last available close strictly before start_date (or first trading day >= start_date)
    pre_start = closes[closes.index < start_str]
    on_or_after = closes[closes.index >= start_str]

    if on_or_after.empty:
        return pd.DataFrame(), {}

    if not pre_start.empty:
        base_row = pre_start.iloc[[-1]]
        prices = pd.concat([base_row, on_or_after])
    else:
        prices = on_or_after

    prices = prices.ffill().bfill()

    # Fetch short names safely
    names_map = {}
    for t in unique_tickers:
        try:
            info = yf.Ticker(t).fast_info
            names_map[t] = t
        except Exception:
            names_map[t] = t

    return prices, names_map


def compute_metrics(series_base100, rf_annual=0.042):
    returns = series_base100.pct_change().dropna()
    total_ret = (series_base100.iloc[-1] / series_base100.iloc[0] - 1.0) * 100.0

    if len(series_base100) >= 6:
        weekly_ret = (series_base100.iloc[-1] / series_base100.iloc[-6] - 1.0) * 100.0
    else:
        weekly_ret = total_ret

    if len(returns) >= 2 and returns.std() > 0:
        ann_vol = returns.std() * np.sqrt(252) * 100.0
        ann_ret = returns.mean() * 252
        sharpe = (ann_ret - rf_annual) / (returns.std() * np.sqrt(252))
    else:
        ann_vol = 0.0
        sharpe = 0.0

    running_max = series_base100.cummax()
    drawdown = (series_base100 / running_max - 1.0) * 100.0
    max_dd = drawdown.min()

    return {
        "retorno_pct": round(float(total_ret), 2),
        "retorno_semanal_pct": round(float(weekly_ret), 2),
        "volatilidad_pct": round(float(ann_vol), 2),
        "sharpe": round(float(sharpe), 2),
        "max_drawdown_pct": round(float(max_dd), 2),
    }


def process_stage(stage_key, stage_cfg, benchmarks_cfg, rf_annual, today_str):
    participants = parse_ms_forms_excel(stage_cfg["excel_path"])
    if not participants:
        return {
            "activa": False,
            "preview_mode": False,
            "titulo": stage_cfg["titulo"],
            "start_date": stage_cfg["start_date"],
            "end_date": stage_cfg["end_date"],
            "fechas": [],
            "participantes": [],
            "oficiales": [],
            "benchmarks": [],
            "consenso": None,
            "top_tickers": [],
        }

    # Check if competition start date is still in the future -> run 30-day preview simulation
    preview_mode = today_str < stage_cfg["start_date"]
    if preview_mode:
        sim_end = datetime.strptime(today_str, "%Y-%m-%d")
        sim_start = sim_end - timedelta(days=45)
        eff_start = sim_start.strftime("%Y-%m-%d")
        eff_end = sim_end.strftime("%Y-%m-%d")
    else:
        eff_start = stage_cfg["start_date"]
        eff_end = min(today_str, stage_cfg["end_date"])

    all_tickers = [b["ticker"] for b in benchmarks_cfg]
    for p in participants:
        all_tickers.extend(p["tickers"])

    prices, _ = fetch_prices(all_tickers, eff_start, eff_end)
    if prices.empty or len(prices) < 2:
        return {
            "activa": False,
            "preview_mode": preview_mode,
            "titulo": stage_cfg["titulo"],
            "start_date": stage_cfg["start_date"],
            "end_date": stage_cfg["end_date"],
            "fechas": [],
            "participantes": [],
            "oficiales": [],
            "benchmarks": [],
            "consenso": None,
            "top_tickers": [],
        }

    dates_list = [d.strftime("%Y-%m-%d") for d in prices.index]
    norm_prices = prices.div(prices.iloc[0]) * 100.0

    # Benchmarks
    bench_results = []
    spy_ret = 0.0
    for b in benchmarks_cfg:
        tk = b["ticker"]
        if tk in norm_prices.columns and not norm_prices[tk].isna().all():
            s = norm_prices[tk]
            m = compute_metrics(s, rf_annual)
            if tk == "SPY":
                spy_ret = m["retorno_pct"]
            bench_results.append({
                "ticker": tk,
                "nombre": b["nombre"],
                **m,
                "serie": [round(float(v), 2) for v in s.values],
            })

    # Participants
    part_results = []
    ticker_counts = {}
    for p in participants:
        valid_tks = [t for t in p["tickers"] if t in norm_prices.columns and not norm_prices[t].isna().all()]
        invalid_tks = [t for t in p["tickers"] if t not in valid_tks]
        if not valid_tks:
            continue

        for t in valid_tks:
            ticker_counts[t] = ticker_counts.get(t, 0) + 1

        # Equal-weighted portfolio Base 100 (rebalanced at inception, Buy & Hold)
        port_series = norm_prices[valid_tks].mean(axis=1)
        m = compute_metrics(port_series, rf_annual)
        alfa_spy = round(m["retorno_pct"] - spy_ret, 2)

        detalle_activos = []
        for t in p["tickers"]:
            if t in valid_tks:
                tk_ret = (norm_prices[t].iloc[-1] / norm_prices[t].iloc[0] - 1.0) * 100.0
                detalle_activos.append({
                    "ticker": t,
                    "valido": True,
                    "retorno_pct": round(float(tk_ret), 2),
                })
            else:
                detalle_activos.append({
                    "ticker": t,
                    "valido": False,
                    "retorno_pct": 0.0,
                })

        part_results.append({
            "nombre": p["nombre"],
            "oficial": p["oficial"],
            "tickers": p["tickers"],
            "invalid_tickers": invalid_tks,
            "tesis": p["tesis"],
            **m,
            "alfa_spy_pct": alfa_spy,
            "activos": detalle_activos,
            "serie": [round(float(v), 2) for v in port_series.values],
        })

    part_results.sort(key=lambda x: x["retorno_pct"], reverse=True)
    for idx, p in enumerate(part_results, start=1):
        p["rank"] = idx

    # Consenso Equipo Marconi (promedio de todas las carteras)
    consenso_obj = None
    if part_results:
        all_series_df = pd.DataFrame({p["nombre"]: p["serie"] for p in part_results}, index=prices.index)
        consenso_series = all_series_df.mean(axis=1)
        cm = compute_metrics(consenso_series, rf_annual)
        consenso_obj = {
            "nombre": "Consenso Equipo Marconi",
            **cm,
            "alfa_spy_pct": round(cm["retorno_pct"] - spy_ret, 2),
            "serie": [round(float(v), 2) for v in consenso_series.values],
        }

    # Copa de Oficiales
    oficiales_map = {}
    for p in part_results:
        of = p["oficial"]
        oficiales_map.setdefault(of, []).append(p)

    oficiales_results = []
    for of, plist in oficiales_map.items():
        of_series_df = pd.DataFrame({p["nombre"]: p["serie"] for p in plist}, index=prices.index)
        of_avg_series = of_series_df.mean(axis=1)
        om = compute_metrics(of_avg_series, rf_annual)
        best_p = max(plist, key=lambda x: x["retorno_pct"])
        oficiales_results.append({
            "oficial": of,
            "cantidad_ifas": len(plist),
            "retorno_promedio_pct": round(float(np.mean([x["retorno_pct"] for x in plist])), 2),
            "sharpe_promedio": round(float(np.mean([x["sharpe"] for x in plist])), 2),
            "drawdown_promedio_pct": round(float(np.mean([x["max_drawdown_pct"] for x in plist])), 2),
            "mejor_ifa": best_p["nombre"],
            "mejor_ifa_ret": best_p["retorno_pct"],
            "alfa_spy_pct": round(om["retorno_pct"] - spy_ret, 2),
            "serie": [round(float(v), 2) for v in of_avg_series.values],
        })

    oficiales_results.sort(key=lambda x: x["retorno_promedio_pct"], reverse=True)
    for idx, o in enumerate(oficiales_results, start=1):
        o["rank"] = idx

    # Top tickers más elegidos
    top_tickers = []
    for tk, cnt in sorted(ticker_counts.items(), key=lambda x: (-x[1], x[0])):
        tk_ret = (norm_prices[tk].iloc[-1] / norm_prices[tk].iloc[0] - 1.0) * 100.0
        top_tickers.append({
            "ticker": tk,
            "cantidad": cnt,
            "pct_carteras": round((cnt / len(part_results)) * 100.0, 1),
            "retorno_pct": round(float(tk_ret), 2),
        })

    return {
        "activa": True,
        "preview_mode": preview_mode,
        "effective_start": eff_start,
        "effective_end": eff_end,
        "titulo": stage_cfg["titulo"],
        "start_date": stage_cfg["start_date"],
        "end_date": stage_cfg["end_date"],
        "fechas": dates_list,
        "participantes": part_results,
        "oficiales": oficiales_results,
        "benchmarks": bench_results,
        "consenso": consenso_obj,
        "top_tickers": top_tickers,
    }


def build_annual(apertura, clausura, rf_annual):
    if not apertura.get("activa"):
        return {"activa": False}

    # If Clausura is not active yet, Annual mirrors Apertura
    if not clausura.get("activa"):
        return {
            "activa": True,
            "solo_apertura": True,
            "titulo": "Tabla Anual 2027 (Acumulado)",
            "fechas": apertura["fechas"],
            "participantes": apertura["participantes"],
            "oficiales": apertura["oficiales"],
            "benchmarks": apertura["benchmarks"],
            "consenso": apertura["consenso"],
        }

    # Chain S1 + S2 compounded returns for participants present in either or both
    ap_map = {p["nombre"].lower(): p for p in apertura["participantes"]}
    cl_map = {p["nombre"].lower(): p for p in clausura["participantes"]}
    all_keys = set(ap_map.keys()) | set(cl_map.keys())

    annual_parts = []
    for k in all_keys:
        p1 = ap_map.get(k)
        p2 = cl_map.get(k)
        r1 = (p1["retorno_pct"] / 100.0) if p1 else 0.0
        r2 = (p2["retorno_pct"] / 100.0) if p2 else 0.0
        comp_ret = ((1.0 + r1) * (1.0 + r2) - 1.0) * 100.0

        ref = p2 if p2 else p1
        s1_series = p1["serie"] if p1 else [100.0] * len(apertura["fechas"])
        last_s1 = s1_series[-1]
        s2_scaled = [round(last_s1 * (v / 100.0), 2) for v in (p2["serie"] if p2 else [100.0] * len(clausura["fechas"]))]
        full_series = pd.Series(s1_series + s2_scaled)
        m = compute_metrics(full_series, rf_annual)

        annual_parts.append({
            "nombre": ref["nombre"],
            "oficial": ref["oficial"],
            "tickers": ref["tickers"],
            "tesis": ref["tesis"],
            "retorno_s1_pct": round(r1 * 100.0, 2) if p1 else None,
            "retorno_s2_pct": round(r2 * 100.0, 2) if p2 else None,
            "retorno_pct": round(comp_ret, 2),
            "retorno_semanal_pct": m["retorno_semanal_pct"],
            "volatilidad_pct": m["volatilidad_pct"],
            "sharpe": m["sharpe"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "serie": list(full_series.values),
        })

    annual_parts.sort(key=lambda x: x["retorno_pct"], reverse=True)
    for idx, p in enumerate(annual_parts, start=1):
        p["rank"] = idx

    # Chain benchmarks
    b1_map = {b["ticker"]: b for b in apertura["benchmarks"]}
    b2_map = {b["ticker"]: b for b in clausura["benchmarks"]}
    annual_bench = []
    for tk, b1 in b1_map.items():
        b2 = b2_map.get(tk)
        r1 = b1["retorno_pct"] / 100.0
        r2 = (b2["retorno_pct"] / 100.0) if b2 else 0.0
        comp_ret = ((1.0 + r1) * (1.0 + r2) - 1.0) * 100.0
        s1_s = b1["serie"]
        s2_s = [round(s1_s[-1] * (v / 100.0), 2) for v in (b2["serie"] if b2 else [])]
        full_s = pd.Series(s1_s + s2_s)
        bm = compute_metrics(full_s, rf_annual)
        annual_bench.append({
            "ticker": tk,
            "nombre": b1["nombre"],
            "retorno_pct": round(comp_ret, 2),
            "sharpe": bm["sharpe"],
            "max_drawdown_pct": bm["max_drawdown_pct"],
            "serie": list(full_s.values),
        })

    # Oficiales annual
    of_map = {}
    for p in annual_parts:
        of_map.setdefault(p["oficial"], []).append(p)
    annual_of = []
    for of, plist in of_map.items():
        best_p = max(plist, key=lambda x: x["retorno_pct"])
        annual_of.append({
            "oficial": of,
            "cantidad_ifas": len(plist),
            "retorno_promedio_pct": round(float(np.mean([x["retorno_pct"] for x in plist])), 2),
            "sharpe_promedio": round(float(np.mean([x["sharpe"] for x in plist])), 2),
            "drawdown_promedio_pct": round(float(np.mean([x["max_drawdown_pct"] for x in plist])), 2),
            "mejor_ifa": best_p["nombre"],
            "mejor_ifa_ret": best_p["retorno_pct"],
        })
    annual_of.sort(key=lambda x: x["retorno_promedio_pct"], reverse=True)
    for idx, o in enumerate(annual_of, start=1):
        o["rank"] = idx

    return {
        "activa": True,
        "solo_apertura": False,
        "titulo": "Tabla Anual 2027 (Apertura + Clausura)",
        "fechas": apertura["fechas"] + clausura["fechas"],
        "participantes": annual_parts,
        "oficiales": annual_of,
        "benchmarks": annual_bench,
    }


def main():
    cfg = load_config()
    now_arg = datetime.now(timezone(timedelta(hours=-3)))
    today_str = now_arg.strftime("%Y-%m-%d")

    apertura = process_stage(
        "apertura", cfg["etapas"]["apertura"], cfg["benchmarks"], cfg["risk_free_rate"], today_str
    )
    clausura = process_stage(
        "clausura", cfg["etapas"]["clausura"], cfg["benchmarks"], cfg["risk_free_rate"], today_str
    )
    anual = build_annual(apertura, clausura, cfg["risk_free_rate"])

    output = {
        "torneo_nombre": cfg["torneo_nombre"],
        "actualizado_el": now_arg.strftime("%d/%m/%Y %H:%M hs (ART)"),
        "apertura": apertura,
        "clausura": clausura,
        "anual": anual,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"OK -> {OUTPUT_FILE} generado ({output['actualizado_el']}).")


if __name__ == "__main__":
    main()
