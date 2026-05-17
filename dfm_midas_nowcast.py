import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import sxtwl
from datetime import date
import sys

# --- Matplotlib Settings for Chinese Characters ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# --- PART 1: DFM FOR FACTOR EXTRACTION (Vectorized & Robust Preprocessing) ---

def get_lunar_date(d):
    """Converts a pandas datetime object to a lunar date tuple."""
    d_date = d.to_pydatetime().date()
    day = sxtwl.fromSolar(int(d_date.year), int(d_date.month), int(d_date.day))
    return (day.getLunarYear(), day.getLunarMonth(), day.getLunarDay(), day.isLunarLeap())

def extract_weekly_factors(file_path, k_factors, start_date=None, end_date=None):
    print(f"--- Step 1: Extracting {k_factors} weekly factors using DFM (with YoY Growth & Lunar Adjustment) ---")
    xls = pd.ExcelFile(file_path)
    df_weekly_raw = pd.read_excel(xls, '周度', index_col=0, parse_dates=True)
    df_monthly_raw = pd.read_excel(xls, '月度', index_col=0, parse_dates=True)

    if start_date and end_date:
        if start_date not in df_weekly_raw.index:
            nearest_location = df_weekly_raw.index.get_loc(start_date, method='nearest')
            start_date = df_weekly_raw.index[nearest_location]
        df_weekly_raw = df_weekly_raw.loc[start_date:end_date]
        df_monthly_raw = df_monthly_raw.loc[start_date:end_date]

    # --- Data Cleaning ---
    print("  Cleaning and filtering data...")

    # CRITICAL STEP: Ensure data is sorted chronologically
    df_weekly_raw.sort_index(inplace=True)
    df_monthly_raw.sort_index(inplace=True)

    # Filter data to start from 2018 to have enough history for rolling windows
    df_weekly_raw = df_weekly_raw[df_weekly_raw.index >= '2018-01-01']
    df_monthly_raw = df_monthly_raw[df_monthly_raw.index >= '2018-01-01']

    # Drop rows with invalid date index (NaT)
    df_weekly_raw.dropna(axis=0, how='all', inplace=True)
    df_weekly_raw = df_weekly_raw[df_weekly_raw.index.notna()]
    df_monthly_raw.dropna(axis=0, how='all', inplace=True)
    df_monthly_raw = df_monthly_raw[df_monthly_raw.index.notna()]

    # --- Preprocessing (Vectorized Approach) ---
    print("  Processing weekly data with vectorized Lunar/Standard YoY...")

    # 1. Calculate standard 52-week YoY for all data as a baseline
    df_weekly_yoy_std = df_weekly_raw.pct_change(52) * 100

    # 2. Calculate Lunar YoY for Q1 dates in a vectorized way
    # Create a temporary DataFrame with lunar dates
    df_lunar = pd.DataFrame(index=df_weekly_raw.index)
    df_lunar['lunar_date'] = [get_lunar_date(d) for d in df_lunar.index]
    df_lunar['last_year_lunar'] = df_lunar['lunar_date'].apply(lambda x: (x[0] - 1, x[1], x[2], x[3]))
    
    # Create a map from lunar date to solar date
    df_lunar.index.name = 'solar_date' # Explicitly name the index
    lunar_to_solar_map = df_lunar['lunar_date'].reset_index().set_index('lunar_date')['solar_date'].to_dict()
    
    # Map to find the corresponding solar date from last year
    df_lunar['last_year_solar_dt'] = df_lunar['last_year_lunar'].map(lunar_to_solar_map)
    
    # Prepare last year's data for merging
    df_last_year_values = df_weekly_raw.copy()
    df_last_year_values.index.name = 'last_year_solar_dt'
    
    # Merge to align current data with last year's data based on lunar calendar
    df_merged = df_lunar.merge(df_weekly_raw, left_index=True, right_index=True, how='left')
    df_merged = df_merged.merge(df_last_year_values, on='last_year_solar_dt', how='left', suffixes=['_current', '_last_year'])
    df_merged.index = df_weekly_raw.index
    
    # Calculate lunar YoY using aligned data
    current_cols = [col + '_current' for col in df_weekly_raw.columns]
    last_year_cols = [col + '_last_year' for col in df_weekly_raw.columns]
    df_weekly_yoy_lunar = pd.DataFrame(
        (df_merged[current_cols].values / df_merged[last_year_cols].values - 1) * 100,
        index=df_weekly_raw.index,
        columns=df_weekly_raw.columns
    )
    # Keep lunar YoY only for Q1
    condition = df_weekly_yoy_lunar.index.month.isin([1, 2, 3])
    df_weekly_yoy_lunar.loc[~condition] = np.nan

    # 3. Combine the two YoY calculations
    print("  Combining standard and lunar YoY data...")
    df_weekly_yoy = df_weekly_yoy_lunar.combine_first(df_weekly_yoy_std)
    
    # 4. Monthly data: Use as is (already YoY as per user)
    df_monthly_yoy = df_monthly_raw
    
    # 5. Resample to weekly frequency
    df_monthly_resampled = df_monthly_yoy.resample('W-SUN').last() # Use .last() to avoid interpolation
    df_weekly_resampled = df_weekly_yoy.resample('W-SUN').last()

    # 6. Combine into a single panel
    df_hf_panel = pd.concat([df_weekly_resampled, df_monthly_resampled], axis=1)
    df_hf_panel.sort_index(inplace=True)

    # 7. Final cleaning and standardization
    panel_std = (df_hf_panel - df_hf_panel.mean()) / df_hf_panel.std()

    # Output processed data to Excel before modeling
    try:
        panel_std.to_excel("processed_data.xlsx")
        print("\nProcessed data successfully exported to processed_data.xlsx")
    except Exception as e:
        print(f"\nError exporting data to Excel: {e}")

    # The model will now proceed to full execution.
    
    # Filter for data from 2019 onwards before returning
    panel_std = panel_std[panel_std.index >= '2019-01-01']
    print(f"  Final panel shape for DFM: {panel_std.shape}")

    # DFM Model (code below will now be executed)
    print("\nRunning DFM on the preprocessed panel...")
    model = sm.tsa.DynamicFactor(panel_std, k_factors=k_factors, factor_order=2, error_order=1)
    results = model.fit(disp=0)
    
    # --- Factor Interpretation ---
    print("\n--- Factor Interpretation (Top 5 Loadings) ---")
    # The factor loadings are the first k_factors * n_endog parameters in the results
    n_endog = panel_std.shape[1]
    loadings_array = results.params[:n_endog * k_factors].values.reshape(n_endog, k_factors)
    loadings = pd.DataFrame(loadings_array, index=panel_std.columns)

    try:
        loadings.to_excel("factor_loadings.xlsx")
        print("\nFactor loadings successfully exported to factor_loadings.xlsx")
    except Exception as e:
        print(f"\nError exporting factor loadings to Excel: {e}")

    for i in range(k_factors):
        factor_name = f"Factor {i+1}"
        # Get top 5 positive and negative loadings for each factor
        top_positive = loadings[i].sort_values(ascending=False).head(5)
        top_negative = loadings[i].sort_values(ascending=True).head(5)
        print(f"\n{factor_name}:")
        print("  Top Positive Loadings (indicators most positively correlated with this factor):")
        print(top_positive)
        print("\n  Top Negative Loadings (indicators most negatively correlated with this factor):")
        print(top_negative)

    factors = results.factors.smoothed
    if not isinstance(factors, pd.DataFrame):
        factors = pd.DataFrame(factors.T, index=panel_std.index[-len(factors.T):])
    factors.columns = [f'Factor_{i+1}' for i in range(k_factors)]
    print("Factor extraction complete.")

    # Plot and save the extracted factors
    try:
        print("  Plotting and saving extracted factors...")
        plt.figure(figsize=(15, 8))
        factors.plot(subplots=True, title='Extracted Common Factors')
        plt.tight_layout()
        plt.savefig('factors_plot.png')
        plt.close()
    except Exception as e:
        print(f"  Error plotting factors: {e}")

    # --- Save factors to Excel ---
    try:
        factors.to_excel("dfm_factors.xlsx")
        print("  Weekly factors successfully saved to dfm_factors.xlsx")
    except Exception as e:
        print(f"  Error saving factors to Excel: {e}")

    return factors

# --- PART 2: NLS-BASED CUSTOM MIDAS ---
def bet_normalized_weights(lags, params):
    theta1, theta2 = params
    u = np.linspace(1e-6, 1, lags)
    numerator = u**(theta1 - 1) * (1 - u)**(theta2 - 1)
    return numerator / np.sum(numerator)

def midas_objective_and_predict(params, y, x_high_freq, predict_mode=False):
    """
    Objective function for MIDAS regression using NLS, designed for ragged-edge nowcasting.
    Can operate in two modes:
    - Training (predict_mode=False): Returns sum of squared residuals for optimization.
    - Prediction (predict_mode=True): Returns the single nowcast value.
    """
    num_hf_vars = x_high_freq.shape[1]
    theta1, theta2 = params[:2]
    beta_coeffs = params[2:]

    is_single_y = not isinstance(y, pd.Series) or len(y) == 1
    y_series = y if isinstance(y, pd.Series) else pd.Series([y])
    y_index = y_series.index

    y_preds = []
    valid_y = []

    for i, date_lf in enumerate(y_index):
        quarter_start = pd.to_datetime(f'{date_lf.year}-{(date_lf.quarter-1)*3+1}-01')
        
        available_hf_dates = x_high_freq.index[x_high_freq.index <= date_lf]
        if available_hf_dates.empty:
            if predict_mode:
                return np.nan
            continue

        aligned_end_date = available_hf_dates.max()
        x_window = x_high_freq.loc[quarter_start:aligned_end_date]

        if x_window.dropna(how='all').empty:
            if predict_mode:
                return np.nan
            continue

        dynamic_lags = len(x_window)
        weights = bet_normalized_weights(dynamic_lags, [theta1, theta2])
        
        # Interpolate NaNs within the window for robustness before dot product
        x_window_filled = x_window.interpolate(method='linear', limit_direction='both')
        
        midas_agg = np.dot(weights, x_window_filled.values)
        midas_agg_with_const = np.insert(midas_agg, 0, 1)
        y_pred = np.nansum(midas_agg_with_const * beta_coeffs)
        
        y_preds.append(y_pred)
        valid_y.append(y_series.iloc[i])

    if not y_preds:
        return np.nan if predict_mode else np.inf

    if predict_mode:
        return y_preds[0]
    else:
        residuals = np.array(valid_y) - np.array(y_preds)
        return np.nansum(residuals**2)

def train_midas_model(train_y, train_factors, lags):
    initial_params = np.array([1.0, 5.0] + [0.0] * (train_factors.shape[1] + 1))
    opt_results = minimize(
        midas_objective_function, 
        x0=initial_params, 
        args=(train_y, train_factors, lags),
        method='L-BFGS-B'
    )
    return opt_results.x

def perform_nowcast_cycle(estimated_params, factors, target_quarter_start_date, lags):
    nowcast_series = []
    weighted_avg_factors_series = [] # To store the weighted average factors for each week
    midas_weights = bet_normalized_weights(lags, estimated_params[:2])
    
    for week_num in range(1, lags + 1):
        end_date = pd.to_datetime(target_quarter_start_date) + pd.DateOffset(weeks=week_num-1)
        start_date = end_date - pd.DateOffset(weeks=lags-1)
        
        factor_window = factors.loc[start_date:end_date]
        
        if not factor_window.empty:
            available_data = factor_window.tail(week_num)
            available_weights = midas_weights[-len(available_data):]
            
            # Calculate weighted average of factors
            weighted_avg = np.dot(available_weights / np.sum(available_weights), available_data.values)
            weighted_avg_factors_series.append(weighted_avg)
            
            X_nowcast = np.concatenate(([1.0], weighted_avg))
            quarter_nowcast = np.dot(X_nowcast, estimated_params[2:])
            nowcast_series.append(quarter_nowcast)
        else:
            # Append NaNs if no data is available for the week
            weighted_avg_factors_series.append([np.nan] * factors.shape[1])
            nowcast_series.append(np.nan)
            
    return nowcast_series, pd.DataFrame(weighted_avg_factors_series, columns=[f'WAF_{i+1}' for i in range(factors.shape[1])])

# --- PART 3: HISTORICAL BACKTESTING ---
def perform_historical_backtest(y, factors, lags):
    print("\n--- Step 2: Performing historical backtest ---")
    backtest_results = {}
    historical_quarters = y.dropna().index

    for quarter_date in historical_quarters[4:]:
        train_end_date = quarter_date - pd.DateOffset(days=1)
        train_y = y[y.index <= train_end_date].dropna()
        train_factors = factors[factors.index <= train_end_date]
        
        params = train_midas_model(train_y, train_factors, lags)
        
        nowcast_series = perform_nowcast_cycle(params, factors, quarter_date.to_period('Q').start_time, lags)
        backtest_results[quarter_date] = nowcast_series
        if nowcast_series:
            pass # Suppress printing to avoid stubborn TypeError

    print("Historical backtest complete.")
    return backtest_results

# --- PART 4: VISUALIZATION (ENHANCED & FIXED) ---
def plot_future_nowcast(nowcast_series, target_quarter_start_date):
    ax1 = plt.subplot(1, 2, 1)
    ax1.set_title(f'未来季度临近预测 ({target_quarter_start_date.year}Q{target_quarter_start_date.quarter})')
    ax1.set_xlabel('季度内的周数')
    ax1.set_ylabel('预测的GDP增速 (%)')
    ax1.grid(True, axis='y', linestyle='--', alpha=0.6)

    # Robustly check for empty or all-NaN series
    valid_series = [v for v in nowcast_series if pd.notna(v)]
    if not valid_series:
        ax1.text(0.5, 0.5, '无可用数据进行未来预测\n(输入数据未覆盖该季度)', ha='center', va='center', transform=ax1.transAxes)
        ax1.set_ylim([0, 1]) # Set a default view
        ax1.set_xticks([])
        return

    weeks = np.arange(1, len(nowcast_series) + 1)
    # Use original nowcast_series for plotting to keep NaNs as gaps if they exist
    bars = ax1.bar(weeks, nowcast_series, label='周度更新的GDP季度预测值', alpha=0.7, color='lightblue')
    
    for bar in bars:
        yval = bar.get_height()
        # Only add text for valid numbers
        if pd.notna(yval):
            ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f'{yval:.2f}', ha='center', va='bottom')

    min_val, max_val = min(valid_series), max(valid_series)
    # Add a small buffer to the limits, handle case where min==max
    buffer = 0.5 if max_val > min_val else 1.0
    ax1.set_ylim([min_val - buffer, max_val + buffer])
    ax1.set_xticks(weeks)
    ax1.legend()

def plot_historical_backtest(y_true, backtest_results):
    ax2 = plt.subplot(1, 2, 2)
    
    dates = list(backtest_results.keys())
    df_plot = pd.DataFrame(index=dates)
    df_plot['Actual_GDP'] = y_true
    df_plot['Week1_Pred'] = [res[0] if res else np.nan for res in backtest_results.values()]
    df_plot['Final_Pred'] = [res[-1] if res else np.nan for res in backtest_results.values()]

    df_plot['Actual_GDP'].plot(ax=ax2, label='实际GDP增速', color='black', marker='o', linestyle='-', zorder=10)
    if not df_plot['Week1_Pred'].dropna().empty:
        df_plot['Week1_Pred'].plot(ax=ax2, label='第1周预测值', color='green', linestyle=':', marker='x')
    if not df_plot['Final_Pred'].dropna().empty:
        df_plot['Final_Pred'].plot(ax=ax2, label='最终周预测值', color='red', linestyle='--', marker='^')
    
    ax2.set_title('模型历史回测表现')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('GDP增速 (%)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

def analyze_nowcast_changes(nowcast_series, waf_series, final_params):
    print("\n--- Analysis of Weekly Nowcast Changes ---")
    beta_coeffs = final_params[2:] # Get the regression coefficients [const, beta1, beta2, ...]
    factor_betas = beta_coeffs[1:] # Betas for the factors

    for i in range(1, len(nowcast_series)):
        prev_pred = nowcast_series[i-1]
        curr_pred = nowcast_series[i]
        
        if pd.isna(prev_pred) or pd.isna(curr_pred):
            continue

        change_in_pred = curr_pred - prev_pred
        
        prev_waf = waf_series.iloc[i-1]
        curr_waf = waf_series.iloc[i]
        change_in_waf = curr_waf - prev_waf
        
        # Contribution of each factor to the change in prediction
        contributions = change_in_waf * factor_betas
        
        print(f"\nWeek {i} -> Week {i+1}: GDP Nowcast changed by {change_in_pred:.3f}% (from {prev_pred:.3f}% to {curr_pred:.3f}%)")
        
        # Find the factor that contributed the most to the change
        if not contributions.empty:
            max_contrib_idx = contributions.abs().idxmax()
            max_contrib_val = contributions[max_contrib_idx]
            factor_name = f"Factor {int(max_contrib_idx.split('_')[1])}"

            print(f"  - Main Driver: {factor_name} contributed {max_contrib_val:.3f} to the change.")
            print(f"    (Its weighted average changed from {prev_waf[max_contrib_idx]:.3f} to {curr_waf[max_contrib_idx]:.3f}) ")

# --- MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    # --- Model Execution Settings ---
    RUN_DFM_STAGE = True
    FILE_PATH = '样本.xls'
    FACTORS_FILE = 'dfm_factors.xlsx'
    K_FACTORS = 3
    PREDICTION_START_YEAR = 2021
    PREDICTION_END_YEAR = 2026
    TRAINING_WINDOW_YEARS = 2 # This now applies to both DFM and MIDAS

    # --- 1. DFM Stage: Generate Factors with a Rolling Window ---
    if RUN_DFM_STAGE:
        print("--- Stage 1: Running DFM with a weekly rolling window to generate factors ---")
        print("(This will be a very long process, run only once to generate the historical factor file)")

        # Determine the full range for which factors need to be generated
        factor_gen_start_date = pd.to_datetime(f'{PREDICTION_START_YEAR}-01-01')
        factor_gen_end_date = pd.to_datetime('2026-05-03')
        weekly_factor_dates = pd.date_range(start=factor_gen_start_date, end=factor_gen_end_date, freq='W-SUN')

        all_weekly_factors = []
        # Loop through each week to generate a factor based on a rolling window of past data
        for week_date in weekly_factor_dates:
            # Define the 3-year raw data window to get a ~2-year processed window
            end_date_dfm = week_date
            start_date_dfm = end_date_dfm - pd.DateOffset(years=TRAINING_WINDOW_YEARS + 1)
            
            print(f"  Generating factor for week {week_date.date()} using data from {start_date_dfm.date()} to {end_date_dfm.date()}...")

            # Run DFM on this specific 3-year rolling window
            rolling_factors = extract_weekly_factors(
                FILE_PATH,
                k_factors=K_FACTORS,
                start_date=start_date_dfm,
                end_date=end_date_dfm
            )

            # Extract only the very last factor value corresponding to the current week
            if rolling_factors is not None and not rolling_factors.empty:
                latest_factor = rolling_factors.iloc[[-1]] # Keep as DataFrame
                all_weekly_factors.append(latest_factor)
        
        # Concatenate all single-week factors into a full historical series
        if all_weekly_factors:
            hf_factors_full = pd.concat(all_weekly_factors)
            print("\nSuccessfully generated the complete rolling-factor time series.")
            try:
                hf_factors_full.to_excel(FACTORS_FILE)
                print(f"Complete rolling factors saved to {FACTORS_FILE}")
            except Exception as e:
                print(f"Error saving rolling factors to Excel: {e}")
        else:
            print("\nNo factors were generated. Exiting.")
            sys.exit(1)

    else: # If not running the DFM stage, load the pre-generated file
        print(f"--- Stage 1: Skipping DFM, loading factors from {FACTORS_FILE} ---")
        try:
            hf_factors_full = pd.read_excel(FACTORS_FILE, index_col=0, parse_dates=True)
            print("  Factors loaded successfully.")
        except FileNotFoundError:
            print(f"  Error: {FACTORS_FILE} not found. Please run the DFM stage first by setting RUN_DFM_STAGE = True.")
            sys.exit(1)

    # --- 2. MIDAS Stage: Rolling Window Training and Weekly Prediction (Logic Unchanged) ---
    print("\n--- Stage 2: Starting MIDAS rolling window training and weekly prediction ---")
    xls = pd.ExcelFile(FILE_PATH)
    gdp_quarterly_raw = pd.read_excel(xls, '季度', index_col=0, parse_dates=True)['中国:GDP:不变价:当季同比']
    gdp_quarterly_raw.dropna(inplace=True)
    gdp_quarterly_raw.sort_index(inplace=True)

    all_weekly_nowcasts = []

    # Main Loop for Annual MIDAS Training
    for year in range(PREDICTION_START_YEAR, PREDICTION_END_YEAR + 1):
        print(f"\n===== Processing Year: {year} =====")
        
        train_start_date = pd.to_datetime(f'{year - TRAINING_WINDOW_YEARS}-01-01')
        train_end_date = pd.to_datetime(f'{year - 1}-12-31')
        print(f"  Training window: {train_start_date.date()} to {train_end_date.date()}")

        train_gdp = gdp_quarterly_raw.loc[train_start_date:train_end_date]
        train_factors = hf_factors_full.loc[train_start_date:train_end_date]

        first_valid_factor_date = train_factors.dropna(how='all').index.min()
        train_gdp = train_gdp[train_gdp.index >= first_valid_factor_date]
        train_factors = train_factors[train_factors.index >= first_valid_factor_date]

        if train_gdp.empty or train_factors.empty:
            print(f"  Skipping year {year} due to insufficient training data.")
            continue

        print(f"  Training MIDAS model for {year}...")
        initial_params = np.array([1.0, 5.0] + [0.0] * (train_factors.shape[1] + 1))
        bounds = [(1, None), (1, None)] + [(None, None)] * (train_factors.shape[1] + 1)

        result = minimize(
            midas_objective_and_predict,
            initial_params,
            args=(train_gdp, train_factors, False),
            method='L-BFGS-B',
            bounds=bounds
        )
        optimal_params = result.x
        print(f"  MIDAS training for {year} complete.")

        # Weekly Prediction Loop
        pred_start_date = f'{year}-01-01'
        pred_end_date = '2026-05-03' if year == PREDICTION_END_YEAR else f'{year}-12-31'
        weekly_prediction_dates = pd.date_range(start=pred_start_date, end=pred_end_date, freq='W-SUN')

        for week_date in weekly_prediction_dates:
            current_quarter = week_date.quarter
            quarter_end_date = pd.to_datetime(f'{year}-Q{current_quarter}').to_period('Q').end_time

            try:
                gdp_target_observation = gdp_quarterly_raw[(gdp_quarterly_raw.index.year == year) & (gdp_quarterly_raw.index.quarter == current_quarter)]
                actual_gdp = gdp_target_observation.iloc[0] if not gdp_target_observation.empty else np.nan
            except (KeyError, IndexError):
                actual_gdp = np.nan

            predict_factors = hf_factors_full.loc[:week_date]
            
            dummy_y_for_prediction = pd.Series([0], index=[quarter_end_date])

            nowcast_value = midas_objective_and_predict(
                optimal_params,
                dummy_y_for_prediction,
                predict_factors,
                predict_mode=True
            )

            all_weekly_nowcasts.append({
                'Date': week_date,
                'Target_Quarter': f'{year}-Q{current_quarter}',
                'Actual_GDP_for_Quarter': actual_gdp,
                'Weekly_Nowcast': nowcast_value
            })
            print(f"  -> Week {week_date.date()}: Nowcast for Q{current_quarter} = {nowcast_value:.2f}")

    # --- 3. Format and Save Final Results to Excel ---
    print("\n===== Formatting and Saving Weekly Nowcast Results =====")
    results_df = pd.DataFrame(all_weekly_nowcasts).set_index('Date')
    
    print(results_df.head().to_string())
    print("...")
    print(results_df.tail().to_string())
    
    try:
        results_df.to_excel("gdp_weekly_nowcasts.xlsx")
        print("\nWeekly GDP nowcast time series successfully saved to gdp_weekly_nowcasts.xlsx")
    except Exception as e:
        print(f"\nError saving results to Excel: {e}")
