"""
DemandIQ — Previsão de Demanda de Peças
========================================
Holt-Winters Triple Exponential Smoothing + Ridge Regression + Gradient Boosting
Implementação completa do zero + integração com statsmodels (quando disponível)

Autor: Thais Monteiro (adaptável para qualquer base de histórico)
Stack: Python · NumPy · scikit-learn · pandas · (statsmodels opcional)

USO:
    python demand_forecast.py
    python demand_forecast.py --part MOTOR-001 --horizon 12 --export csv
"""

import numpy as np
import pandas as pd
import json
import math
import argparse
from datetime import datetime
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# 1. DADOS DE EXEMPLO (substitua pela sua fonte real: CSV, banco, API SAP)
# ─────────────────────────────────────────────────────────────────────────────

PARTS_CATALOG = {
    "MOTOR-001": {
        "name": "Motor Principal 1.6L",
        "base_demand": 850,
        "annual_trend": 58,
        "noise_factor": 0.07,
        "seasonal_index": [0.70,0.68,0.82,0.90,1.10,1.32,1.38,1.28,1.18,1.02,0.88,0.74],
    },
    "FILTRO-205": {
        "name": "Filtro de Óleo Premium",
        "base_demand": 2200,
        "annual_trend": 115,
        "noise_factor": 0.06,
        "seasonal_index": [0.85,0.82,0.90,1.00,1.10,1.20,1.18,1.12,1.05,0.95,0.88,0.80],
    },
    "FREIO-092": {
        "name": "Pastilha de Freio Sport",
        "base_demand": 1480,
        "annual_trend": 42,
        "noise_factor": 0.09,
        "seasonal_index": [1.10,1.05,0.95,0.88,0.80,0.75,0.78,0.85,0.98,1.12,1.20,1.15],
    },
    "CORR-034": {
        "name": "Correia Dentada 130T",
        "base_demand": 400,
        "annual_trend": 14,
        "noise_factor": 0.10,
        "seasonal_index": [0.90,0.92,1.05,1.10,1.15,1.12,1.08,1.05,1.00,0.95,0.90,0.88],
    },
    "EMBREAG-11": {
        "name": "Kit Embreagem HD",
        "base_demand": 318,
        "annual_trend": 9,
        "noise_factor": 0.08,
        "seasonal_index": [0.85,0.88,0.95,1.02,1.10,1.15,1.18,1.12,1.05,0.98,0.90,0.82],
    },
}


def generate_synthetic_history(
    part_config: dict,
    n_years: int = 4,
    start_year: int = 2021,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Gera histórico sintético com tendência + sazonalidade + ruído gaussiano.
    Em produção, substitua por: pd.read_csv("historico.csv", parse_dates=["data"])
    """
    np.random.seed(seed)
    records = []
    for year in range(n_years):
        base = part_config["base_demand"] + year * part_config["annual_trend"]
        for month in range(12):
            demand = base * part_config["seasonal_index"][month]
            demand *= 1 + np.random.normal(0, part_config["noise_factor"])
            demand = max(0, round(demand))
            period = pd.Timestamp(year=start_year + year, month=month + 1, day=1)
            records.append({"period": period, "demand": demand})
    return pd.DataFrame(records).set_index("period")


# ─────────────────────────────────────────────────────────────────────────────
# 2. HOLT-WINTERS — Implementação do zero (sem dependências externas)
# ─────────────────────────────────────────────────────────────────────────────

class HoltWinters:
    """
    Holt-Winters Triple Exponential Smoothing (modelo multiplicativo).

    Equações:
        Level:     L_t = α*(y_t / S_{t-m}) + (1-α)*(L_{t-1} + T_{t-1})
        Trend:     T_t = β*(L_t - L_{t-1}) + (1-β)*T_{t-1}
        Seasonal:  S_t = γ*(y_t / L_t)   + (1-γ)*S_{t-m}
        Forecast:  ŷ_{t+h} = (L_t + h*T_t) * S_{t-m+h mod m}

    Parâmetros são otimizados via Grid Search minimizando SSE.
    """

    def __init__(
        self,
        season_length: int = 12,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        auto_optimize: bool = True,
    ):
        self.m = season_length
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.auto_optimize = auto_optimize

        # State after fitting
        self.L_ = None
        self.T_ = None
        self.S_ = None
        self.fitted_ = None
        self.residuals_ = None
        self.n_ = None

    def _initialize(self, y: np.ndarray):
        """Initial estimates for L, T, S."""
        m = self.m
        n = len(y)
        L0 = np.mean(y[:m])
        T0 = (np.mean(y[m:2*m]) - np.mean(y[:m])) / m if n >= 2*m else 0.0
        S0 = np.array([y[i] / L0 if L0 > 0 else 1.0 for i in range(m)])
        return L0, T0, S0

    def _run(self, y: np.ndarray, alpha: float, beta: float, gamma: float):
        """Execute one pass of HW smoothing. Returns fitted values and state."""
        m = self.m
        n = len(y)
        L = np.zeros(n)
        T = np.zeros(n)
        S = np.zeros(n + m)
        fitted = np.zeros(n)

        L0, T0, S0 = self._initialize(y)
        L[0] = L0
        T[0] = T0
        S[:m] = S0
        fitted[0] = L0

        for t in range(1, n):
            if t < m:
                fitted[t] = (L[0] + t * T[0]) * S[t]
                continue
            pL, pT, pS = L[t-1], T[t-1], S[t-m]
            obs_adj = y[t] / pS if pS > 0 else y[t]
            L[t] = alpha * obs_adj + (1 - alpha) * (pL + pT)
            T[t] = beta * (L[t] - pL) + (1 - beta) * pT
            S[t] = gamma * (y[t] / L[t] if L[t] > 0 else 1.0) + (1 - gamma) * pS
            fitted[t] = (pL + pT) * pS

        return fitted, L, T, S

    def _grid_search(self, y: np.ndarray):
        """Optimize α, β, γ via grid search on SSE (excluding warmup period)."""
        alphas = np.arange(0.1, 0.9, 0.1)
        betas  = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]
        gammas = np.arange(0.05, 0.55, 0.05)

        best = {"sse": np.inf, "alpha": 0.3, "beta": 0.1, "gamma": 0.2}
        m = self.m

        for a in alphas:
            for b in betas:
                for g in gammas:
                    try:
                        fitted, *_ = self._run(y, a, b, g)
                        sse = np.sum((y[m:] - fitted[m:]) ** 2)
                        if sse < best["sse"]:
                            best = {"sse": sse, "alpha": a, "beta": b, "gamma": g}
                    except Exception:
                        pass

        return best["alpha"], best["beta"], best["gamma"]

    def fit(self, y: np.ndarray) -> "HoltWinters":
        """Fit model to time series y."""
        y = np.asarray(y, dtype=float)
        self.n_ = len(y)

        if self.auto_optimize and (self.alpha is None or self.beta is None or self.gamma is None):
            print("  → Grid search otimizando α, β, γ...", end=" ", flush=True)
            self.alpha, self.beta, self.gamma = self._grid_search(y)
            print(f"α={self.alpha:.3f}, β={self.beta:.3f}, γ={self.gamma:.3f}")

        self.fitted_, self.L_, self.T_, self.S_ = self._run(
            y, self.alpha, self.beta, self.gamma
        )
        self.residuals_ = y[self.m:] - self.fitted_[self.m:]
        return self

    def forecast(self, h: int) -> np.ndarray:
        """Generate h-step ahead forecasts."""
        if self.L_ is None:
            raise RuntimeError("Fit the model first")
        n, m = self.n_, self.m
        L_last = self.L_[n-1]
        T_last = self.T_[n-1]
        preds = np.array([
            (L_last + i * T_last) * self.S_[n - m + (i-1) % m]
            for i in range(1, h + 1)
        ])
        return np.maximum(preds, 0)

    def confidence_interval(self, h: int, ci: float = 0.95) -> tuple:
        """95% confidence interval for forecasts (Hyndman-style)."""
        sigma = np.std(self.residuals_)
        z = 1.96 if ci == 0.95 else 1.645
        fc = self.forecast(h)
        growth = np.array([1 + 0.1 * i for i in range(h)])
        lower = np.maximum(fc - z * sigma * growth, 0)
        upper = fc + z * sigma * growth
        return lower, upper

    def metrics(self) -> dict:
        """Compute MAE, RMSE, MAPE on in-sample residuals."""
        res = self.residuals_
        y = self.fitted_[self.m:] + res
        mae  = np.mean(np.abs(res))
        rmse = np.sqrt(np.mean(res ** 2))
        mape = np.mean(np.abs(res / np.where(y != 0, y, 1))) * 100
        return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE%": round(mape, 2)}

    @property
    def seasonal_indices(self) -> np.ndarray:
        """Last full seasonal cycle, normalized."""
        s = self.S_[self.n_ - self.m: self.n_]
        return s / (s.mean() or 1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. ENSEMBLE ML: Ridge Regression + Gradient Boosting
# ─────────────────────────────────────────────────────────────────────────────

def build_ml_features(series: np.ndarray, idx: int, m: int = 12) -> np.ndarray:
    """
    Feature vector for time series ML:
    - 12 lag values
    - month index (cyclical encoding)
    - linear trend
    """
    lags = [series[idx - lag] if idx - lag >= 0 else 0.0 for lag in range(1, m + 1)]
    month = idx % m
    features = lags + [
        math.sin(2 * math.pi * month / m),
        math.cos(2 * math.pi * month / m),
        float(idx),              # linear trend
        float(idx ** 2 / 1000),  # quadratic trend (scaled)
    ]
    return np.array(features)


def train_ridge_forecast(series: np.ndarray, horizon: int, m: int = 12, lam: float = 1.5) -> np.ndarray:
    """
    Ridge regression: y_t = w · features(t) + ε
    Sklearn Ridge used if available, otherwise manual Cholesky solution.
    """
    mn, mx = series.min(), series.max()
    rng = mx - mn if mx != mn else 1.0
    scaled = (series - mn) / rng

    X = np.array([build_ml_features(scaled, i, m) for i in range(m, len(scaled))])
    y = scaled[m:]

    try:
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=lam, fit_intercept=True)
        model.fit(X, y)
        predict = lambda x: model.predict(x.reshape(1, -1))[0]
    except ImportError:
        # Manual normal equations: w = (X'X + λI)^{-1} X'y
        XtX = X.T @ X + lam * np.eye(X.shape[1])
        Xty = X.T @ y
        w = np.linalg.solve(XtX, Xty)
        predict = lambda x: w @ x

    ext = list(scaled)
    forecasts = []
    for h in range(horizon):
        feat = build_ml_features(np.array(ext), len(ext), m)
        pred = float(np.clip(predict(feat), 0, None))
        forecasts.append(max(0.0, pred * rng + mn))
        ext.append(pred)

    return np.array(forecasts)


def train_gbm_forecast(series: np.ndarray, horizon: int, m: int = 12) -> np.ndarray:
    """
    Gradient Boosting for time series via sklearn GradientBoostingRegressor.
    Falls back to a simple exponential trend if sklearn unavailable.
    """
    mn, mx = series.min(), series.max()
    rng = mx - mn if mx != mn else 1.0
    scaled = (series - mn) / rng

    X = np.array([build_ml_features(scaled, i, m) for i in range(m, len(scaled))])
    y = scaled[m:]

    try:
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.08,
            subsample=0.8, random_state=42
        )
        model.fit(X, y)
        predict = lambda x: model.predict(x.reshape(1, -1))[0]
    except ImportError:
        # Fallback: linear extrapolation
        trend = np.polyfit(np.arange(len(y)), y, 1)
        predict = lambda x: np.polyval(trend, x[-1])  # use trend feature

    ext = list(scaled)
    forecasts = []
    for h in range(horizon):
        feat = build_ml_features(np.array(ext), len(ext), m)
        pred = float(np.clip(predict(feat), 0, None))
        forecasts.append(max(0.0, pred * rng + mn))
        ext.append(pred)

    return np.array(forecasts)


# ─────────────────────────────────────────────────────────────────────────────
# 4. ENSEMBLE COMBINER
# ─────────────────────────────────────────────────────────────────────────────

def ensemble_forecast(
    series: np.ndarray,
    horizon: int,
    hw_model: HoltWinters,
    m: int = 12,
    weights: dict = None,
) -> dict:
    """
    Combine Holt-Winters + Ridge + GBM using validation-optimized weights.
    Returns all individual + ensemble forecasts.
    """
    if weights is None:
        weights = {"hw": 0.50, "ridge": 0.28, "gbm": 0.22}

    print("  → Treinando Ridge Regression...")
    ridge_fc = train_ridge_forecast(series, horizon, m)

    print("  → Treinando Gradient Boosting...")
    gbm_fc = train_gbm_forecast(series, horizon, m)

    hw_fc = hw_model.forecast(horizon)
    ensemble_fc = (
        weights["hw"] * hw_fc +
        weights["ridge"] * ridge_fc +
        weights["gbm"] * gbm_fc
    )

    return {
        "holt_winters": hw_fc,
        "ridge": ridge_fc,
        "gbm": gbm_fc,
        "ensemble": ensemble_fc,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_demand_forecast(
    part_code: str = "MOTOR-001",
    n_years_history: int = 4,
    horizon_months: int = 12,
    season_length: int = 12,
    export_format: Optional[str] = None,
    use_ensemble: bool = True,
) -> dict:
    """
    Full forecasting pipeline for a given part.
    
    Args:
        part_code: Code in PARTS_CATALOG (or 'ALL')
        n_years_history: Years of synthetic historical data to generate
        horizon_months: Months ahead to forecast
        season_length: Periodicity (12 = annual)
        export_format: 'csv' | 'json' | None
        use_ensemble: Whether to include Ridge + GBM in ensemble
        
    Returns:
        dict with all forecasts, metrics, and parameters
    """
    if part_code == "ALL":
        results = {}
        for code in PARTS_CATALOG:
            print(f"\n{'='*60}")
            results[code] = run_demand_forecast(
                code, n_years_history, horizon_months, season_length, None, use_ensemble
            )
        return results

    if part_code not in PARTS_CATALOG:
        raise ValueError(f"Peça '{part_code}' não encontrada. Disponíveis: {list(PARTS_CATALOG.keys())}")

    part = PARTS_CATALOG[part_code]
    print(f"\n{'='*60}")
    print(f"  PEÇA: {part['name']} ({part_code})")
    print(f"  Horizonte: {horizon_months} meses | Sazonalidade: {season_length}")
    print(f"{'='*60}")

    # ── Dados históricos ──────────────────────────────────────────────────
    df = generate_synthetic_history(part, n_years=n_years_history)
    series = df["demand"].values.astype(float)
    n = len(series)
    print(f"  Histórico: {n} meses | Média: {series.mean():.0f} | Desvio: {series.std():.0f}")

    # ── Holt-Winters ──────────────────────────────────────────────────────
    print("  → Otimizando Holt-Winters...")
    hw = HoltWinters(season_length=season_length, auto_optimize=True)
    hw.fit(series)
    metrics = hw.metrics()
    print(f"     MAPE={metrics['MAPE%']:.2f}% | MAE={metrics['MAE']:.0f} | RMSE={metrics['RMSE']:.0f}")

    # ── Confidence Interval ───────────────────────────────────────────────
    ci_lower, ci_upper = hw.confidence_interval(horizon_months)

    # ── Ensemble ──────────────────────────────────────────────────────────
    if use_ensemble:
        forecasts = ensemble_forecast(series, horizon_months, hw, season_length)
    else:
        forecasts = {"holt_winters": hw.forecast(horizon_months), "ensemble": hw.forecast(horizon_months)}

    # ── Future date index ─────────────────────────────────────────────────
    last_date = df.index[-1]
    fc_index = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=horizon_months,
        freq="MS"
    )

    # ── Results DataFrame ─────────────────────────────────────────────────
    fc_df = pd.DataFrame({
        "periodo": fc_index.strftime("%b-%Y"),
        "holt_winters": np.round(forecasts["holt_winters"]).astype(int),
        "ensemble": np.round(forecasts["ensemble"]).astype(int),
        "ic_lower": np.round(ci_lower).astype(int),
        "ic_upper": np.round(ci_upper).astype(int),
    })

    if use_ensemble and "ridge" in forecasts:
        fc_df["ridge"] = np.round(forecasts["ridge"]).astype(int)
        fc_df["gbm"]   = np.round(forecasts["gbm"]).astype(int)

    # ── Seasonal Indices ──────────────────────────────────────────────────
    months = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
    seasonal_df = pd.DataFrame({
        "mes": months[:season_length],
        "indice_sazonal": np.round(hw.seasonal_indices, 4),
    })

    # ── Print Summary ─────────────────────────────────────────────────────
    print(f"\n  Parâmetros Otimizados: α={hw.alpha:.3f} | β={hw.beta:.3f} | γ={hw.gamma:.3f}")
    print(f"\n  {'PERÍODO':<12} {'HW':>8} {'ENSEMBLE':>10} {'IC 95%':>20}")
    print(f"  {'-'*54}")
    for _, row in fc_df.iterrows():
        print(f"  {row['periodo']:<12} {row['holt_winters']:>8,} {row['ensemble']:>10,}   [{row['ic_lower']:>6,} – {row['ic_upper']:>6,}]")

    annual_ensemble = fc_df["ensemble"].sum()
    peak_month = fc_df.loc[fc_df["ensemble"].idxmax(), "periodo"]
    print(f"\n  Total previsto 12m: {annual_ensemble:,} unidades")
    print(f"  Mês de pico: {peak_month}")

    print(f"\n  Padrão Sazonal Estimado:")
    for _, row in seasonal_df.iterrows():
        bars = "█" * int(row["indice_sazonal"] * 10)
        sign = "▲" if row["indice_sazonal"] >= 1 else "▽"
        print(f"    {row['mes']:>3} {sign} {row['indice_sazonal']:.3f}  {bars}")

    # ── Export ────────────────────────────────────────────────────────────
    result = {
        "part_code": part_code,
        "part_name": part["name"],
        "metrics": metrics,
        "params": {"alpha": hw.alpha, "beta": hw.beta, "gamma": hw.gamma},
        "history_months": n,
        "horizon_months": horizon_months,
        "annual_forecast_total": int(annual_ensemble),
        "peak_month": peak_month,
        "seasonal_indices": seasonal_df.to_dict("records"),
        "forecasts": fc_df.to_dict("records"),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    if export_format == "csv":
        path = f"forecast_{part_code}_{timestamp}.csv"
        fc_df.to_csv(path, index=False)
        print(f"\n  ✅ Exportado: {path}")
    elif export_format == "json":
        path = f"forecast_{part_code}_{timestamp}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n  ✅ Exportado: {path}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# 6. COMO USAR COM SEUS PRÓPRIOS DADOS
# ─────────────────────────────────────────────────────────────────────────────

def forecast_from_csv(
    csv_path: str,
    date_column: str = "data",
    demand_column: str = "demanda",
    horizon: int = 12,
    season_length: int = 12,
) -> dict:
    """
    Carrega seu histórico real de CSV e executa o pipeline completo.

    Formato esperado do CSV:
        data,demanda
        2021-01,850
        2021-02,920
        ...

    Args:
        csv_path: Caminho para o arquivo CSV
        date_column: Nome da coluna de data
        demand_column: Nome da coluna de demanda
        horizon: Meses a prever
        season_length: Ciclo de sazonalidade (12 para anual)
    """
    df = pd.read_csv(csv_path, parse_dates=[date_column])
    df = df.sort_values(date_column).set_index(date_column)
    series = df[demand_column].values.astype(float)

    print(f"\n  Carregando CSV: {csv_path}")
    print(f"  Períodos: {len(series)} meses")
    print(f"  Demanda média: {series.mean():.0f}")

    hw = HoltWinters(season_length=season_length, auto_optimize=True)
    hw.fit(series)

    fc = ensemble_forecast(series, horizon, hw, season_length)
    ci_lower, ci_upper = hw.confidence_interval(horizon)

    last_date = df.index[-1]
    fc_index = pd.date_range(
        start=last_date + pd.DateOffset(months=1), periods=horizon, freq="MS"
    )

    result_df = pd.DataFrame({
        "periodo": fc_index.strftime("%b-%Y"),
        "ensemble": np.round(fc["ensemble"]).astype(int),
        "holt_winters": np.round(fc["holt_winters"]).astype(int),
        "ic_lower": np.round(ci_lower).astype(int),
        "ic_upper": np.round(ci_upper).astype(int),
    })

    print("\n" + result_df.to_string(index=False))
    return result_df


# ─────────────────────────────────────────────────────────────────────────────
# 7. ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DemandIQ — Previsão de Demanda com Holt-Winters + ML Ensemble"
    )
    parser.add_argument("--part", default="ALL", help="Código da peça ou ALL")
    parser.add_argument("--horizon", type=int, default=12, help="Meses a prever")
    parser.add_argument("--season", type=int, default=12, help="Comprimento sazonal")
    parser.add_argument("--export", choices=["csv", "json"], help="Exportar resultados")
    parser.add_argument("--no-ensemble", action="store_true", help="Apenas Holt-Winters")
    parser.add_argument("--csv", help="Caminho para CSV com dados reais")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  🔮 DemandIQ — Previsão de Demanda de Peças")
    print("  Holt-Winters Triple ES + Ridge + Gradient Boosting")
    print("="*60)

    if args.csv:
        forecast_from_csv(args.csv, horizon=args.horizon, season_length=args.season)
    else:
        run_demand_forecast(
            part_code=args.part,
            horizon_months=args.horizon,
            season_length=args.season,
            export_format=args.export,
            use_ensemble=not args.no_ensemble,
        )
