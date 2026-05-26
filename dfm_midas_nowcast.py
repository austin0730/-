import argparse
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize


@dataclass(frozen=True)
class ModelConfig:
    file_path: str = "样本.xlsx"
    prediction_start_year: int = 2024
    prediction_end_year: int = 2024
    max_backtest_quarters: int = 4
    training_window_years: int = 3
    dfm_window_years: int = 2
    dfm_maxiter: int = 60
    run_dfm_stage: bool = True
    factors_file: str = "grouped_dfm_factors.xlsx"
    diagnostics_file: str = "grouped_dfm_diagnostics.xlsx"
    weekly_nowcasts_file: str = "grouped_gdp_weekly_nowcasts.xlsx"
    quarter_summary_file: str = "grouped_quarter_final_prediction_vs_actual.xlsx"


GROUP_NAMES = [
    "industrial_production",
    "consumption_services",
    "real_estate_investment",
    "external_logistics",
    "price_disturbance",
]


def parse_args() -> ModelConfig:
    parser = argparse.ArgumentParser(
        description="Grouped DFM factor extraction plus MIDAS GDP nowcast backtest."
    )
    parser.add_argument("--file", default="样本.xlsx")
    parser.add_argument("--prediction-start-year", type=int, default=2024)
    parser.add_argument("--prediction-end-year", type=int, default=2024)
    parser.add_argument("--max-backtest-quarters", type=int, default=4)
    parser.add_argument("--training-window-years", type=int, default=3)
    parser.add_argument("--dfm-window-years", type=int, default=2)
    parser.add_argument("--dfm-maxiter", type=int, default=60)
    parser.add_argument("--skip-dfm", action="store_true")
    args = parser.parse_args()
    return ModelConfig(
        file_path=args.file,
        prediction_start_year=args.prediction_start_year,
        prediction_end_year=args.prediction_end_year,
        max_backtest_quarters=args.max_backtest_quarters,
        training_window_years=args.training_window_years,
        dfm_window_years=args.dfm_window_years,
        dfm_maxiter=args.dfm_maxiter,
        run_dfm_stage=not args.skip_dfm,
    )


def read_indexed_sheet(file_path: str, sheet_index: int) -> pd.DataFrame:
    df = pd.read_excel(file_path, sheet_name=sheet_index)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=0, how="all")
    df = df.loc[:, df.notna().any()]
    return df


def select_columns(df: pd.DataFrame, positions: list[int], prefix: str) -> pd.DataFrame:
    positions = [i for i in positions if i < df.shape[1]]
    selected = df.iloc[:, positions].copy()
    selected.columns = [f"{prefix}_{i:02d}" for i in positions]
    return selected


def build_group_source_panels(file_path: str) -> dict[str, pd.DataFrame]:
    weekly_raw = read_indexed_sheet(file_path, 0)
    monthly_raw = read_indexed_sheet(file_path, 1)

    weekly_yoy = weekly_raw.pct_change(52, fill_method=None) * 100
    weekly_yoy = weekly_yoy.replace([np.inf, -np.inf], np.nan).resample("W-SUN").last()

    monthly_yoy = monthly_raw.replace([np.inf, -np.inf], np.nan).resample("W-SUN").last()

    groups = {
        "industrial_production": [
            select_columns(weekly_yoy, list(range(0, 11)), "w_ind"),
            select_columns(monthly_yoy, [0, 1], "m_ind"),
        ],
        "consumption_services": [
            select_columns(weekly_yoy, [17, 18, 19, 22, 23], "w_cons"),
            select_columns(monthly_yoy, [8, 9, 10], "m_cons"),
        ],
        "real_estate_investment": [
            select_columns(weekly_yoy, list(range(11, 17)), "w_re"),
            select_columns(monthly_yoy, [2, 3, 4], "m_re"),
        ],
        "external_logistics": [
            select_columns(weekly_yoy, [20, 21, 24, 25, 28, 29], "w_ext"),
            select_columns(monthly_yoy, [11, 12], "m_ext"),
        ],
        "price_disturbance": [
            select_columns(weekly_yoy, [26, 27], "w_price"),
        ],
    }

    source_panels = {}
    for group_name, frames in groups.items():
        panel = pd.concat(frames, axis=1).sort_index()
        panel = panel.loc[panel.index >= "2019-01-01"]
        source_panels[group_name] = panel
        print(f"Group {group_name}: {panel.shape[1]} indicators")
    return source_panels


def prepare_panel_for_dfm(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy().replace([np.inf, -np.inf], np.nan)
    min_obs = max(8, int(len(panel) * 0.20))
    panel = panel.dropna(axis=1, thresh=min_obs)

    if panel.empty:
        return panel

    for col in panel.columns:
        valid = panel[col].dropna()
        if len(valid) >= 12:
            lower, upper = valid.quantile([0.01, 0.99])
            panel[col] = panel[col].clip(lower, upper)

    std = panel.std(skipna=True)
    panel = panel.loc[:, std > 0]
    if panel.empty:
        return panel

    panel = (panel - panel.mean(skipna=True)) / panel.std(skipna=True)
    return panel.dropna(axis=0, how="all")


def orient_and_standardize_factor(factor: pd.Series, panel: pd.DataFrame) -> pd.Series:
    factor = pd.Series(factor, index=panel.index).astype(float)
    corr_values = []
    for col in panel.columns:
        pair = pd.concat([factor, panel[col]], axis=1).dropna()
        if len(pair) >= 8:
            corr_values.append(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
    mean_corr = np.nanmean(corr_values) if corr_values else np.nan
    if pd.notna(mean_corr) and mean_corr < 0:
        factor = -factor
    std = factor.std(skipna=True)
    if pd.notna(std) and std > 0:
        factor = (factor - factor.mean(skipna=True)) / std
    return factor


def extract_one_group_factor(
    panel: pd.DataFrame,
    group_name: str,
    maxiter: int,
    start_params: np.ndarray | None = None,
) -> tuple[pd.Series, dict, np.ndarray | None]:
    panel = prepare_panel_for_dfm(panel)
    diagnostic = {
        "Group": group_name,
        "Rows": len(panel),
        "Columns": panel.shape[1],
        "Method": "mle_dfm",
        "Converged": False,
        "LLF": np.nan,
        "Warning_Count": 0,
        "Fallback_Used": False,
    }

    if panel.empty or panel.shape[1] == 0:
        diagnostic["Method"] = "empty"
        return pd.Series(dtype=float), diagnostic, None

    if panel.shape[1] == 1:
        factor = panel.iloc[:, 0].copy()
        diagnostic["Method"] = "single_indicator"
        diagnostic["Converged"] = True
        return orient_and_standardize_factor(factor, panel), diagnostic, None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = sm.tsa.DynamicFactor(
                panel,
                k_factors=1,
                factor_order=1,
                error_order=0,
                enforce_stationarity=True,
            )
            fit_kwargs = {"disp": False, "maxiter": maxiter, "method": "lbfgs"}
            if start_params is not None and len(start_params) == len(model.start_params):
                fit_kwargs["start_params"] = start_params
                fit_kwargs["transformed"] = True
                diagnostic["Warm_Start_Used"] = True
            else:
                diagnostic["Warm_Start_Used"] = False
            results = model.fit(**fit_kwargs)
            smoothed = results.factors.smoothed
            if isinstance(smoothed, pd.DataFrame):
                factor = smoothed.iloc[:, 0]
            else:
                arr = np.asarray(smoothed)
                if arr.ndim == 2 and arr.shape[0] == 1:
                    arr = arr[0]
                elif arr.ndim == 2:
                    arr = arr[:, 0]
                factor = pd.Series(arr, index=panel.index[-len(arr):])
            factor = orient_and_standardize_factor(factor, panel.loc[factor.index])
            diagnostic["Converged"] = bool(results.mle_retvals.get("converged", False))
            diagnostic["LLF"] = results.llf
            diagnostic["Warning_Count"] = len(caught)
            diagnostic["Parameter_Count"] = len(results.params)
            return factor, diagnostic, np.asarray(results.params)
        except Exception as exc:
            diagnostic["Method"] = "dfm_failed"
            diagnostic["Fallback_Used"] = False
            diagnostic["Warning_Count"] = len(caught)
            diagnostic["Error"] = str(exc)[:300]
            return pd.Series(dtype=float), diagnostic, None


def generate_rolling_group_factors(config: ModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_panels = build_group_source_panels(config.file_path)
    factor_start_year = config.prediction_start_year - config.training_window_years
    factor_dates = pd.date_range(
        start=f"{factor_start_year}-01-01",
        end=f"{config.prediction_end_year}-12-31",
        freq="W-SUN",
    )

    factor_rows = []
    diagnostics = []
    start_params_by_group: dict[str, np.ndarray] = {}
    for week_date in factor_dates:
        window_start = week_date - pd.DateOffset(years=config.dfm_window_years)
        row = {"Date": week_date}
        print(f"Generating grouped DFM factors for {week_date.date()}")
        for group_name in GROUP_NAMES:
            panel_window = source_panels[group_name].loc[window_start:week_date]
            factor, diagnostic, fitted_params = extract_one_group_factor(
                panel_window,
                group_name,
                config.dfm_maxiter,
                start_params_by_group.get(group_name),
            )
            if fitted_params is not None:
                start_params_by_group[group_name] = fitted_params
            diagnostic["Date"] = week_date
            diagnostics.append(diagnostic)
            row[group_name] = factor.iloc[-1] if not factor.empty else np.nan
        factor_rows.append(row)

    factors = pd.DataFrame(factor_rows).set_index("Date")
    diagnostics_df = pd.DataFrame(diagnostics)
    factors.to_excel(config.factors_file)
    diagnostics_df.to_excel(config.diagnostics_file, index=False)
    return factors, diagnostics_df


def read_gdp_series(file_path: str) -> pd.Series:
    gdp_df = read_indexed_sheet(file_path, 2)
    gdp = gdp_df.iloc[:, 0].dropna().sort_index()
    gdp.name = "Actual_GDP_for_Quarter"
    return gdp


def bet_normalized_weights(lags: int, params: np.ndarray) -> np.ndarray:
    theta1, theta2 = params
    u = np.linspace(1e-6, 1 - 1e-6, lags)
    numerator = u ** (theta1 - 1) * (1 - u) ** (theta2 - 1)
    total = np.sum(numerator)
    return numerator / total if total != 0 else np.full(lags, 1 / lags)


def midas_objective_and_predict(params, y, x_high_freq, predict_mode=False):
    theta1, theta2 = params[:2]
    beta_coeffs = params[2:]
    y_series = y if isinstance(y, pd.Series) else pd.Series([y])

    y_preds = []
    valid_y = []
    for date_lf, actual in y_series.items():
        quarter_start = pd.Period(date_lf, freq="Q").start_time
        available_hf_dates = x_high_freq.index[x_high_freq.index <= date_lf]
        if available_hf_dates.empty:
            if predict_mode:
                return np.nan
            continue
        aligned_end_date = available_hf_dates.max()
        x_window = x_high_freq.loc[quarter_start:aligned_end_date]
        if x_window.dropna(how="all").empty:
            if predict_mode:
                return np.nan
            continue

        x_window = x_window.interpolate(limit_direction="both").ffill().bfill()
        weights = bet_normalized_weights(len(x_window), [theta1, theta2])
        midas_agg = np.dot(weights, x_window.values)
        y_pred = np.dot(np.insert(midas_agg, 0, 1.0), beta_coeffs)
        y_preds.append(y_pred)
        valid_y.append(actual)

    if not y_preds:
        return np.nan if predict_mode else np.inf
    if predict_mode:
        return y_preds[0]

    residuals = np.array(valid_y) - np.array(y_preds)
    return np.nansum(residuals**2)


def train_midas_model(train_y: pd.Series, train_factors: pd.DataFrame):
    initial_params = np.array([1.0, 5.0, train_y.mean()] + [0.0] * train_factors.shape[1])
    bounds = [(1, None), (1, None)] + [(None, None)] * (train_factors.shape[1] + 1)
    return minimize(
        midas_objective_and_predict,
        initial_params,
        args=(train_y, train_factors, False),
        method="L-BFGS-B",
        bounds=bounds,
    )


def run_midas_backtest(config: ModelConfig, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gdp = read_gdp_series(config.file_path)
    all_weekly_nowcasts = []
    processed_quarters = 0

    for year in range(config.prediction_start_year, config.prediction_end_year + 1):
        train_start = pd.Timestamp(f"{year - config.training_window_years}-01-01")
        train_end = pd.Timestamp(f"{year - 1}-12-31")
        train_y = gdp.loc[train_start:train_end]
        train_factors = factors.loc[train_start:train_end].dropna(how="all")

        if train_y.empty or train_factors.empty:
            print(f"Skipping {year}: insufficient MIDAS training data")
            continue

        first_factor_date = train_factors.index.min()
        train_y = train_y[train_y.index >= first_factor_date]
        print(f"Training MIDAS for {year}: {len(train_y)} GDP obs, {len(train_factors)} factor rows")
        result = train_midas_model(train_y, train_factors)
        print(f"MIDAS {year} success={result.success}, objective={result.fun:.4f}")

        for quarter in range(1, 5):
            if processed_quarters >= config.max_backtest_quarters:
                break
            target_period = pd.Period(f"{year}Q{quarter}", freq="Q")
            quarter_start = target_period.start_time
            quarter_end = target_period.end_time.normalize()
            weekly_dates = pd.date_range(quarter_start, quarter_end, freq="W-SUN")
            actual_obs = gdp[(gdp.index.year == year) & (gdp.index.quarter == quarter)]
            actual = actual_obs.iloc[0] if not actual_obs.empty else np.nan

            for week_date in weekly_dates:
                predict_factors = factors.loc[:week_date]
                dummy_y = pd.Series([0.0], index=[quarter_end])
                nowcast = midas_objective_and_predict(
                    result.x,
                    dummy_y,
                    predict_factors,
                    predict_mode=True,
                )
                all_weekly_nowcasts.append(
                    {
                        "Date": week_date,
                        "Target_Quarter": f"{year}-Q{quarter}",
                        "Actual_GDP_for_Quarter": actual,
                        "Weekly_Nowcast": nowcast,
                    }
                )
            processed_quarters += 1

    weekly_df = pd.DataFrame(all_weekly_nowcasts)
    if weekly_df.empty:
        return weekly_df, pd.DataFrame()

    weekly_df = weekly_df.set_index("Date")
    final_df = (
        weekly_df.reset_index()
        .sort_values("Date")
        .groupby("Target_Quarter", as_index=False)
        .tail(1)
        .copy()
    )
    final_df["Forecast_Error"] = final_df["Weekly_Nowcast"] - final_df["Actual_GDP_for_Quarter"]
    final_df["Abs_Error"] = final_df["Forecast_Error"].abs()
    final_df = final_df[
        [
            "Target_Quarter",
            "Date",
            "Actual_GDP_for_Quarter",
            "Weekly_Nowcast",
            "Forecast_Error",
            "Abs_Error",
        ]
    ].rename(columns={"Date": "Last_Forecast_Date"})

    weekly_df.to_excel(config.weekly_nowcasts_file)
    final_df.to_excel(config.quarter_summary_file, index=False)
    return weekly_df, final_df


def print_backtest_metrics(final_df: pd.DataFrame) -> None:
    valid = final_df.dropna(subset=["Actual_GDP_for_Quarter", "Weekly_Nowcast"])
    if valid.empty:
        print("No valid backtest rows for metrics.")
        return
    err = valid["Forecast_Error"]
    print("\nFinal-quarter backtest results:")
    print(valid.to_string(index=False))
    print("\nMetrics:")
    print(f"MAE  = {err.abs().mean():.4f}")
    print(f"RMSE = {np.sqrt(np.mean(err ** 2)):.4f}")
    print(f"Bias = {err.mean():.4f}")


def main() -> None:
    config = parse_args()
    if config.run_dfm_stage:
        factors, diagnostics = generate_rolling_group_factors(config)
        conv = diagnostics.groupby("Group")["Converged"].mean()
        print("\nDFM convergence rate by group:")
        print(conv.to_string())
    else:
        factors = pd.read_excel(config.factors_file, index_col=0, parse_dates=True)

    print("\nGrouped factors tail:")
    print(factors.tail().to_string())

    _, final_df = run_midas_backtest(config, factors)
    print_backtest_metrics(final_df)


if __name__ == "__main__":
    main()
