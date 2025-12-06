import pandas as pd
import numpy as np  
import matplotlib as plt
import statsmodels.api as sm
import matplotlib.pyplot as plt
from copulas.multivariate import GaussianMultivariate
from copulas.bivariate import Clayton, Gumbel
sheet_rules = {
    'NAPMPMI': {'agg': 'mean', 'freq': 'monthly'},
    'IP Index': {'agg': 'mean', 'freq': 'monthly'},
    'Unemployment Rate': {'agg': 'sum', 'freq': 'seasonal','seasonal_method': 'same'},
    'NROU': {'agg': 'sum', 'freq': 'seasonal','seasonal_method': 'same'},
    'CPI': {'agg': 'mean', 'freq': 'monthly'},
    'CPUPX': {'agg': 'max', 'freq': 'monthly'},
    'FDTR Index': {'agg': 'max', 'freq': 'daily'},
    'USGGT10Y': {'agg': 'mean', 'freq': 'daily'},
    'DXY Currency': {'agg': 'mean', 'freq': 'daily'},
    'BFCIUS': {'agg': 'mean', 'freq': 'daily'},
    'IG OAS': {'agg': 'mean', 'freq': 'daily'},
    'HY OAS': {'agg': 'mean', 'freq': 'daily'},
    '10y Treasury spread': {'agg': 'sum', 'freq': 'daily'},
    'BAA': {'agg': 'sum', 'freq': 'monthly'},
    'VIX Index': {'agg': 'sum', 'freq': 'daily'},
    'MOVE Index': {'agg': 'mean', 'freq': 'daily'},
    'S&P': {'agg': 'mean', 'freq': 'daily'},
    'GRP': {'agg': 'sum', 'freq': 'daily'},
    'Trade Dependency': {'agg': 'sum', 'freq': 'monthly'},
    'Alliance cohesion': {'agg': 'max', 'freq': 'monthly'},
    'DefenceBurden': {'agg': 'mean', 'freq': 'monthly'},
    'StructuralTradeOpenness': {'agg': 'mean', 'freq': 'monthly'},
    'Real Wage': {'agg': 'mean', 'freq': 'monthly'},
    'PoliticalPolarization': {'agg': 'mean', 'freq': 'monthly'},
    'InstitutionalQuality': {'agg': 'mean', 'freq': 'monthly'},
    'Inequality': {'agg': 'mean', 'freq': 'monthly'},
    'Fiscal impulse': {'agg': 'mean', 'freq': 'yearly',"yearly_method":'same'},
    'GovernmentCons': {'agg': 'mean', 'freq': 'monthly'},
    'GovernmentCapex': {'agg': 'mean', 'freq': 'monthly'},
    'Tariff': {'agg': 'mean', 'freq': 'monthly'},
    'FDI': {'agg': 'mean', 'freq': 'monthly'},
    'Migration': {'agg': 'mean', 'freq': 'monthly'},
    'KOFE': {'agg': 'mean', 'freq': 'monthly'}
    }

# === 2️⃣ Process sheets ===
monthly_data = {}

for sheet, rules in sheet_rules.items():
    agg_type = rules['agg']
    freq_type = rules.get('freq', 'auto')

    df = pd.read_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\Bloomberg data.xlsx", sheet_name=sheet)

    df.columns = ['Date', 'value']

    df = df.dropna(subset=['Date'])
    df = df.sort_values('Date')
    df = df.set_index('Date')

    # Detect frequency if not specified
    inferred = pd.infer_freq(df.index)
    if freq_type == 'auto':
        if inferred in ['D', 'B']:
            freq_type = 'daily'
        elif inferred in ['W', 'W-SUN', 'W-MON']:
            freq_type = 'weekly'
        elif inferred in ['M', 'MS']:
            freq_type = 'monthly'
        elif inferred in ['A', 'YE']:
            freq_type = 'yearly'
        else:
            freq_type = 'monthly' 

    # === Resample to monthly based on frequency type ===
    if freq_type in ['daily', 'weekly', 'monthly']:
        df_monthly = df.resample('ME').agg({'value': agg_type})

    elif freq_type == 'yearly':
        method = rules.get('yearly_method', 'even')
        df_yearly = df.resample('YE').agg({'value': agg_type})
        monthly_list = []

        for date, row in df_yearly.iterrows():
            year = date.year
            val = row['value']

            # Skip if value is missing
            if pd.isna(val):
                continue

            # Always use full year months (Jan–Dec)
            all_months = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31', freq='ME')

            # Create monthly data for this year
            df_monthly = pd.DataFrame(index=all_months)

            if method == 'even' and agg_type == 'sum':
                df_monthly['value'] = val / len(all_months)
            else:
                df_monthly['value'] = val

            monthly_list.append(df_monthly)

        # Combine all years’ data
        if monthly_list:
            df_monthly = pd.concat(monthly_list)
        else:
            df_monthly = pd.DataFrame(columns=['value'])

    elif freq_type == 'seasonal':
        method = rules.get('seasonal_method', 'even')

        df['year'] = df.index.year
        monthly_list = []

        for date, row in df.iterrows():
            val = row['value']
            start = date.replace(day=1)
            # spread into current month and next 2 months
            next_months = pd.date_range(start=start, periods=3, freq='ME')

            df_temp = pd.DataFrame(index=next_months)
            if method == 'even':
                df_temp['value'] = val / 3  # divide evenly across 3 months
            elif method == 'same':
                df_temp['value'] = val   # same value in each month

            monthly_list.append(df_temp)

        # Combine all pieces
        df_monthly = pd.concat(monthly_list)
        # In case some months overlap, sum them up
        df_monthly = df_monthly.groupby(df_monthly.index).sum()
    # Rename column
    df_monthly = df_monthly.rename(columns={'value': f"{sheet}_value"})
    monthly_data[sheet] = df_monthly
# === 4️⃣ Merge all sheets safely ===
merged = pd.concat(monthly_data.values(), axis=1, sort=True)
merged = merged.reset_index()
# The index column from reset_index may be called 'index' or 'date', check with:
merged.rename(columns={'index': 'Date'}, inplace=True)  # rename if needed

# Convert to datetime safely
merged['Date'] = pd.to_datetime(merged['Date'], errors='coerce')
merged.columns = [col.replace('_value', '') for col in merged.columns]
# Drop any rows where Date conversion failed
#merged = merged.dropna(subset=['Date'])
#print(merged)
merged.to_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\Raw_Data_Final.xlsx")

# Doing Monte Carlo simulation in order to fill out some missing data in 2025 (recent time)
df = merged.copy()
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df = df.set_index('Date').sort_index()
fill_windows = {
    'IP Index': ('2025-09-01', '2025-11-30'),
    'Unemployment Rate': ('2025-09-01', '2025-11-30'),
    'CPI': ('2025-10-01', '2025-11-30'),
    'CPUPX': ('2025-10-01', '2025-11-30'),
    'NAPMPMI': ('2025-11-01', '2025-11-30'),
    'BAA': ('2025-11-01', '2025-11-30'),
    'Trade Dependency': ('2025-1-01', '2025-11-30'),
    'Alliance cohesion': ('2025-1-01', '2025-11-30'),
    'DefenceBurden': ('2025-1-01', '2025-11-30'),
    'StructuralTradeOpenness': ('2025-1-01', '2025-11-30'),
    'PoliticalPolarization': ('2025-1-01', '2025-11-30'),
    'InstitutionalQuality': ('2025-1-01', '2025-11-30'),
    'Inequality': ('2025-1-01', '2025-11-30'),
    'Real Wage': ('2025-10-01', '2025-11-30'),
    'Migration': ('2025-1-01', '2025-11-30'),
    'GovernmentCons': ('2025-1-01', '2025-11-30'),
    'CPUPX': ('2025-1-01', '2025-11-30'),
}
np.random.seed(42)  # reproducibility

for col, (fill_start, fill_end) in fill_windows.items():
    if col not in df.columns:
        print(f"⚠️ Column {col} not in dataframe, skipping.")
        continue

    hist_data = df[col].dropna()
    if hist_data.empty:
        print(f"⚠️ No historical data for {col}, skipping.")
        continue

    fill_start_dt = pd.to_datetime(fill_start)
    fill_end_dt   = pd.to_datetime(fill_end)

    fill_mask = (df.index >= fill_start_dt) & (df.index <= fill_end_dt)
    col_in_window = df.loc[fill_mask, col]

    missing_idx = col_in_window[col_in_window.isna()].index
    n_missing = len(missing_idx)

    if n_missing == 0:
        print(f"✅ No missing data for {col} between {fill_start} and {fill_end}.")
        continue

    print(f"Filling {n_missing} missing values for {col} in {fill_start}–{fill_end} using univariate Monte Carlo.")

    samples = np.random.choice(hist_data.values, size=n_missing, replace=True)

    df.loc[missing_idx, col] = samples
merged_new = df.reset_index()  

file_path = r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\Bloomberg data.xlsx"

# 👉 Change these sheet names to your actual 3 sheets
vol_sheets  = ['S&P', 'USGGT10Y']      # 21-day rolling volatility
mean_sheets = ['GRP']         # monthly mean

file_path = r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\Bloomberg data.xlsx"

vol_sheets  = ['S&P', 'USGGT10Y']   
mean_sheets = ['GRP']               

# Make sure Date is datetime in merged_new
merged_new['Date'] = pd.to_datetime(merged_new['Date'], errors='coerce')

# === 1) Two sheets: 21-day realized volatility (NOT annualized) ===
for sheet in vol_sheets:
    daily = pd.read_excel(file_path, sheet_name=sheet)
    daily.columns = ['Date', 'value']
    daily['Date'] = pd.to_datetime(daily['Date'], errors='coerce')
    daily = daily.dropna(subset=['Date']).sort_values('Date').set_index('Date')


    # 21-day rolling realized volatility (no annualization)
    daily['vol_21d'] = daily['value'].rolling(21).std()

    # monthly series (month-end vol)
    monthly_vol = (
        daily['vol_21d']
        .resample('ME').last()
        .to_frame(name=f'{sheet}_vol_21d')
        .reset_index())

    merged_new = merged_new.merge(monthly_vol, on='Date', how='left')

# === 2) One sheet: 24-day rolling mean ===
for sheet in mean_sheets:
    dailyy = pd.read_excel(file_path, sheet_name=sheet)
    dailyy.columns = ['Date', 'value']
    dailyy['Date'] = pd.to_datetime(dailyy['Date'], errors='coerce')
    dailyy = dailyy.dropna(subset=['Date']).sort_values('Date').set_index('Date')

    # 24-day rolling mean
    dailyy['rollmean_24d'] = dailyy['value'].rolling(24).mean()

    # monthly series (month-end rolling mean)
    monthly_roll = (
        dailyy['rollmean_24d']
        .resample('ME').last()
        .to_frame(name=f'{sheet}_rollmean_24d')
        .reset_index())

    merged_new = merged_new.merge(monthly_roll, on='Date', how='left')
merged_new['S&P_vol_21d'] = merged_new['S&P_vol_21d'].fillna(merged_new['S&P_vol_21d'].rolling(5, min_periods=1).mean().shift(1))

window=11
Labor = merged_new ['Unemployment Rate'] - merged_new ['NROU']
Real_Policy_Rate = merged_new ["FDTR Index"] - merged_new ['CPUPX']
Real_Policy_Rate_Inverted = merged_new ["FDTR Index"] - merged_new ['CPI']
Long_History_Proxy = merged_new ['BAA'] - merged_new ['10y Treasury spread']


merged_new["NAPMPMI_Z"]=(merged_new["NAPMPMI"]-merged_new["NAPMPMI"].shift(1).rolling(window).mean())/merged_new["NAPMPMI"].shift(1).rolling(window).std()
merged_new["IP Index_Z"]=(merged_new["IP Index"]-merged_new["IP Index"].shift(1).rolling(window).mean())/merged_new["IP Index"].shift(1).rolling(window).std()
merged_new["Labor_Z"]=(Labor-Labor.shift(1).rolling(window).mean())/Labor.shift(1).rolling(window).std()
merged_new["CPI_Z"]=(merged_new["CPI"]-merged_new["CPI"].shift(1).rolling(window).mean())/merged_new["CPI"].shift(1).rolling(window).std()
merged_new["CPUPX_Z"]=(merged_new["CPUPX"]-merged_new["CPUPX"].shift(1).rolling(window).mean())/merged_new["CPUPX"].shift(1).rolling(window).std()
merged_new["Real_Policy_Rate_Z"]=(Real_Policy_Rate-Real_Policy_Rate.shift(1).rolling(window).mean())/Real_Policy_Rate.shift(1).rolling(window).std()
merged_new["Longterm_Real_Rate_Z"]=(merged_new["USGGT10Y"]-merged_new["USGGT10Y"].shift(1).rolling(window).mean())/merged_new["USGGT10Y"].shift(1).rolling(window).std()
merged_new["Dollar_Strength_Z"]=-1*(merged_new["DXY Currency"]-merged_new["DXY Currency"].shift(1).rolling(window).mean())/merged_new["DXY Currency"].shift(1).rolling(window).std()
merged_new["Real_Policy_Rat_Inverted_Z"]=-1*(Real_Policy_Rate_Inverted-Real_Policy_Rate_Inverted.shift(1).rolling(window).mean())/Real_Policy_Rate_Inverted.shift(1).rolling(window).std()
merged_new["Financial_Condition_Z"]=(merged_new["BFCIUS"]-merged_new["BFCIUS"].shift(1).rolling(window).mean())/merged_new["BFCIUS"].shift(1).rolling(window).std()
merged_new["IG_Spread_Z"]=(merged_new["IG OAS"]-merged_new["IG OAS"].shift(1).rolling(window).mean())/merged_new["IG OAS"].shift(1).rolling(window).std()
merged_new["HY_Spread_Z"]=(merged_new["HY OAS"]-merged_new["HY OAS"].shift(1).rolling(window).mean())/merged_new["HY OAS"].shift(1).rolling(window).std()
merged_new["Long_History_Proxy_Z"]=(Long_History_Proxy-Long_History_Proxy.shift(1).rolling(window).mean())/Long_History_Proxy.shift(1).rolling(window).std()
merged_new["VIX_Z"]=(merged_new["VIX Index"]-merged_new["VIX Index"].shift(1).rolling(window).mean())/merged_new["VIX Index"].shift(1).rolling(window).std()
merged_new["MOVE_Z"]=(merged_new["MOVE Index"]-merged_new["MOVE Index"].shift(1).rolling(window).mean())/merged_new["MOVE Index"].shift(1).rolling(window).std()
merged_new["S&P_vol_Z"]=(merged_new["S&P_vol_21d"]-merged_new["S&P_vol_21d"].shift(1).rolling(window).mean())/merged_new["S&P_vol_21d"].shift(1).rolling(window).std()
merged_new["10y_yield_Z"]=(merged_new["USGGT10Y_vol_21d"]-merged_new["USGGT10Y_vol_21d"].shift(1).rolling(window).mean())/merged_new["USGGT10Y_vol_21d"].shift(1).rolling(window).std()
merged_new["GRP_Z"]=(merged_new["GRP_rollmean_24d"]-merged_new["GRP_rollmean_24d"].shift(1).rolling(window).mean())/merged_new["GRP_rollmean_24d"].shift(1).rolling(window).std()
merged_new["Trade_Dependency_Z"]=(merged_new["Trade Dependency"]-merged_new["Trade Dependency"].shift(1).rolling(window).mean())/merged_new["Trade Dependency"].shift(1).rolling(window).std()
merged_new["Alliance_cohesion_Z"]=-1*(merged_new["Alliance cohesion"]-merged_new["Alliance cohesion"].shift(1).rolling(window).mean())/merged_new["Alliance cohesion"].shift(1).rolling(window).std()
merged_new["Defense_Burden_Z"]=(merged_new["DefenceBurden"]-merged_new["DefenceBurden"].shift(1).rolling(window).mean())/merged_new["DefenceBurden"].shift(1).rolling(window).std()
merged_new["Structural_Trade_Openness_Z"]=-1*(merged_new["StructuralTradeOpenness"]-merged_new["StructuralTradeOpenness"].shift(1).rolling(window).mean())/merged_new["StructuralTradeOpenness"].shift(1).rolling(window).std()
merged_new["RealWage_Pressure_Z"]=-1*(merged_new["Real Wage"]-merged_new["Real Wage"].shift(1).rolling(window).mean())/merged_new["Real Wage"].shift(1).rolling(window).std()
merged_new["Pol_Polarization_Z"]=(merged_new["PoliticalPolarization"]-merged_new["PoliticalPolarization"].shift(1).rolling(window).mean())/merged_new["PoliticalPolarization"].shift(1).rolling(window).std()
merged_new["InstitutionalQuality_Z"]=-1*(merged_new["InstitutionalQuality"]-merged_new["InstitutionalQuality"].shift(1).rolling(window).mean())/merged_new["InstitutionalQuality"].shift(1).rolling(window).std()
merged_new["Inequality_Z"]=(merged_new["Inequality"]-merged_new["Inequality"].shift(1).rolling(window).mean())/merged_new["Inequality"].shift(1).rolling(window).std()
merged_new["Fiscal_impulse_Z"]=-1*(merged_new["Fiscal impulse"]-merged_new["Fiscal impulse"].shift(1).rolling(24).mean())/merged_new["Fiscal impulse"].shift(1).rolling(24).std()
merged_new["GovernmentCons_Z"]=(merged_new["GovernmentCons"]-merged_new["GovernmentCons"].shift(1).rolling(window).mean())/merged_new["GovernmentCons"].shift(1).rolling(window).std()
merged_new["GovernmentCapex_Z"]=(merged_new["GovernmentCapex"]-merged_new["GovernmentCapex"].shift(1).rolling(window).mean())/merged_new["GovernmentCapex"].shift(1).rolling(window).std()
merged_new["Tariff_Z"]=-1*(merged_new["Tariff"]-merged_new["Tariff"].shift(1).rolling(window).mean())/merged_new["Tariff"].shift(1).rolling(window).std()
merged_new["FDI_Z"]=(merged_new["FDI"]-merged_new["FDI"].shift(1).rolling(window).mean())/merged_new["FDI"].shift(1).rolling(window).std()
merged_new["Migration_Z"]=(merged_new["Migration"]-merged_new["Migration"].shift(1).rolling(window).mean())/merged_new["Migration"].shift(1).rolling(window).std()
merged_new["KOFE_Z"]=(merged_new["KOFE"]-merged_new["KOFE"].shift(1).rolling(window).mean())/merged_new["KOFE"].shift(1).rolling(window).std()

zcols = [c for c in merged_new.columns if c.endswith("_Z")]
merged_new[zcols] = merged_new[zcols].replace([np.inf, -np.inf], np.nan)
merged_new[zcols] = merged_new[zcols].replace(0, np.nan)
merged_new["Growth"] = merged_new[["NAPMPMI_Z","IP Index_Z","Labor_Z"]].mean(axis=1, skipna=True)
merged_new["Inflation"] = merged_new[["CPI_Z","CPUPX_Z"]].mean(axis=1, skipna=True)
merged_new["Real_Rate"] = merged_new[["Real_Policy_Rate_Z","Longterm_Real_Rate_Z"]].mean(axis=1, skipna=True)
merged_new["USD_Liquidity"] = merged_new[["Dollar_Strength_Z","Real_Policy_Rat_Inverted_Z","Financial_Condition_Z"]].mean(axis=1, skipna=True)
merged_new["Credit_Cycle"] = merged_new[["IG_Spread_Z","HY_Spread_Z","Long_History_Proxy_Z"]].mean(axis=1, skipna=True)
merged_new["Market_Stress"] = merged_new[["VIX_Z","MOVE_Z","S&P_vol_Z","10y_yield_Z"]].mean(axis=1, skipna=True)
merged_new["Global_Order"] = merged_new[["GRP_Z","Trade_Dependency_Z","Alliance_cohesion_Z","Defense_Burden_Z","Structural_Trade_Openness_Z"]].mean(axis=1, skipna=True)
merged_new["Populism"] = merged_new[["RealWage_Pressure_Z","Pol_Polarization_Z","InstitutionalQuality_Z","Inequality_Z"]].mean(axis=1, skipna=True)
merged_new["Dirigism"] = merged_new[["Fiscal_impulse_Z","GovernmentCons_Z","GovernmentCapex_Z"]].mean(axis=1, skipna=True)
merged_new["Openness"] = merged_new[["Tariff_Z","FDI_Z","Migration_Z","KOFE_Z"]].mean(axis=1, skipna=True)

merged_new.to_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\ZScores_Final.xlsx")

Signal_columns = ["Growth", "Inflation", "Real_Rate", "USD_Liquidity", "Credit_Cycle", "Market_Stress", "Global_Order", "Populism", "Dirigism", "Openness"]
merged_new = merged_new.dropna(subset=Signal_columns, how="any")
merged_new = merged_new[["Date"] + Signal_columns]

# Importing Assets Data and Constructing Portfolio
# Calculting Return
price_file_path = r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\Investments.xlsx"
price_sheets = ["Cash", "Long Term Bond", "High Yield", "Investment Grade", "CHF","TIPS"]
def monthly_clean_mean(x):
    x = x.replace(0, np.nan)
    return x.mean()

for sheet in price_sheets:
    px = pd.read_excel(price_file_path, sheet_name=sheet)
    px.columns = ["Date", "value"]
    px["Date"] = pd.to_datetime(px["Date"], errors="coerce")
    px = px.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    if sheet == "Cash":
        daily_rate = px["value"] / 100.0          
        daily_ret  = daily_rate / 360.0           
        monthly_cash_ret = (
            (daily_ret.replace(0, np.nan))
            .resample("ME")
            .apply(lambda x: (1 + x.dropna()).prod() - 1))
        monthly_ret = monthly_cash_ret.to_frame(name="Cash_ret").reset_index()
    else:
        monthly_px = px["value"].resample("ME").apply(monthly_clean_mean)
        monthly_ret = monthly_px.pct_change().to_frame(name=f"{sheet}_ret").reset_index()
    merged_new = merged_new.merge(monthly_ret, on="Date", how="left")
merged_new = merged_new.dropna(how="any")
Signal_columns = [
    "Growth", "Inflation", "Real_Rate", "USD_Liquidity",
    "Credit_Cycle", "Market_Stress", "Global_Order",
    "Populism", "Dirigism", "Openness"]
asset_weights = {
    "Gov10Y":      [-1, -1, +1, +1, -1, +1, +1, -1, +1, -1],
    "Cash":        [ 0,  0, +1, +1,  0, +1, +1,  0,  0, -1],
    "IG_Credit":   [+1, -1, -1, -1, +1, -1, -1, -1, +1, +1],
    "HY_Credit":   [+1, -1, -1, -1, +1, -1, -1, -1, -1, +1],
    "CHF":         [-1, +1, +1, +1, -1, +1, +1, +1,  0, -1],
    "TIPS":        [-1, +1, -1, 0,   0, +1, +1, +1, +1, -1]}

W = pd.DataFrame(asset_weights, index=Signal_columns)
asset_scores = merged_new[Signal_columns].dot(W)
asset_scores.columns = [f"{c}_signal" for c in asset_scores.columns]
merged_new = pd.concat([merged_new, asset_scores], axis=1)

score_cols = ["Gov10Y_signal", "Cash_signal", "IG_Credit_signal", "HY_Credit_signal", "CHF_signal","TIPS_signal"]

# Calculating Weights
exp_scores = np.exp(merged_new[score_cols])
weights = exp_scores.div(exp_scores.sum(axis=1), axis=0)
weights.columns = [c.replace("_signal", "_w") for c in score_cols]
merged_new = pd.concat([merged_new, weights], axis=1)
w_cols = ["Gov10Y_w", "Cash_w", "IG_Credit_w", "HY_Credit_w", "CHF_w","TIPS_w"]

row_sums = merged_new[w_cols].sum(axis=1)
tol = 1e-6
bad_mask = (row_sums - 1).abs() > tol
for i in range(1, len(merged_new)):
    if bad_mask.iloc[i]:
        merged_new.loc[merged_new.index[i], w_cols] = \
            merged_new.loc[merged_new.index[i-1], w_cols].values
if bad_mask.iloc[0]:
    s0 = row_sums.iloc[0]
    if s0 != 0:
        merged_new.loc[merged_new.index[0], w_cols] = \
            merged_new.loc[merged_new.index[0], w_cols] / s0


# Portfolio Construction

merged_new = merged_new.reset_index(drop=True)
assets = ["Gov10Y", "Cash", "IG_Credit", "HY_Credit", "CHF","TIPS"]

ret_cols_map = {
    "Gov10Y":    "Long Term Bond_ret",
    "Cash":      "Cash_ret",
    "IG_Credit": "Investment Grade_ret",
    "HY_Credit": "High Yield_ret",
    "CHF":       "CHF_ret",
    "TIPS":        "TIPS_ret"
}
ret_cols = [ret_cols_map[a] for a in assets]

# With equal weights (20% each) and zero returns


equal_row = merged_new.iloc[[0]].copy()

first_date = merged_new["Date"].iloc[0]
equal_row["Date"] = first_date - pd.offsets.MonthEnd(1)

for col in w_cols:
    equal_row[col] = 0.2

for col in ret_cols:
    equal_row[col] = 0.0

merged_new = pd.concat([equal_row, merged_new], ignore_index=True)
merged_new = merged_new.sort_values("Date").reset_index(drop=True)

tc_rates = {
    "Gov10Y":    0.0005,
    "Cash":      0.0001,
    "IG_Credit": 0.0006,
    "HY_Credit": 0.0015,
    "CHF":       0.0004,
    "TIPS":      0.0005
}
tc_vec = np.array([tc_rates[a] for a in assets])

W_mat = merged_new[w_cols].values
R_mat = merged_new[ret_cols].values   

n = len(merged_new)

V = np.zeros(n + 1)
V[0] = 1000.0   # starting capital

port_rets = np.zeros(n)   
tc_paid   = np.zeros(n)   

w_prev = W_mat[0].copy()

for t in range(n):
    w_t = W_mat[t]

    if t == 0:
        tc_t = 0.0
        V_after_tc = V[t]
    else:
        delta_w = w_t - w_prev               
        dollar_traded = np.abs(delta_w) * V[t]   
        cost_vec = tc_vec * dollar_traded
        tc_t = cost_vec.sum()
        V_after_tc = V[t] - tc_t

    tc_paid[t] = tc_t

    port_ret_t = np.dot(w_t, R_mat[t])   
    V[t+1] = V_after_tc * (1 + port_ret_t)

    port_rets[t] = (V[t+1] / V[t]) - 1 if V[t] != 0 else np.nan

    w_prev = w_t

merged_new["Port_Value"]  = V[1:]
merged_new["Port_Return"] = port_rets
merged_new["TC_Paid"]     = tc_paid
merged_new["Date"] = pd.to_datetime(merged_new["Date"]).dt.to_period("M").dt.to_timestamp("M")

# Visualization & Financial Metrics Calculation
plt.figure(figsize=(12, 5))
plt.plot(merged_new["Date"], merged_new["Port_Value"], label="Portfolio Value", linewidth=2)
plt.title("Portfolio Value Over Time")
plt.xlabel("Date")
plt.ylabel("Portfolio Value")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

ret = merged_new["Port_Return"]
Risk_Free = (1 + merged_new["Cash_ret"]).prod()**(12/len(ret)) - 1
def compute_metrics_all(ret_series, rf_cash_ann, freq=12):

    ret = ret_series.dropna()
    n = len(ret)
    if n == 0:
        return {
            "Ann Return (%)": np.nan,
            "Ann Vol (%)": np.nan,
            "Max Drawdown (%)": np.nan,
            "Sharpe (RF=0)": np.nan,
            "Sharpe (RF=Cash)": np.nan,
            "Sortino (RF=0)": np.nan
        }

    # === Annualized return ===
    ann_return = (1 + ret).prod()**(freq / n) - 1

    # === Annualized volatility ===
    ann_vol = ret.std() * np.sqrt(freq)

    # === Max Drawdown ===
    cum_val = (1 + ret).cumprod()
    roll_max = cum_val.cummax()
    drawdown = 1 - cum_val / roll_max   # positive %
    max_dd = drawdown.max()

    # === Sharpe RF = 0 ===
    sharpe_rf0 = ann_return / ann_vol if ann_vol > 0 else np.nan

    # === Sharpe RF = CASH (your definition) ===
    sharpe_cash = (ann_return - rf_cash_ann) / ann_vol if ann_vol > 0 else np.nan

    # === Sortino RF = 0 ===
    downside = ret[ret < 0]
    if len(downside) > 0:
        downside_dev_monthly = np.sqrt((downside**2).mean())
        downside_dev_annual = downside_dev_monthly * np.sqrt(freq)
        sortino_rf0 = ann_return / downside_dev_annual
    else:
        sortino_rf0 = np.nan

    return {
        "Ann Return (%)": ann_return * 100,
        "Ann Vol (%)": ann_vol * 100,
        "Max Drawdown (%)": max_dd * 100,
        "Sharpe (RF=0)": sharpe_rf0,
        "Sharpe (RF=Cash)": sharpe_cash,
        "Sortino (RF=0)": sortino_rf0
    }
series_map = {
    "Portfolio": "Port_Return",
    "Cash": "Cash_ret",
    "Gov10Y": "Long Term Bond_ret",
    "IG_Credit": "Investment Grade_ret",
    "HY_Credit": "High Yield_ret",
    "CHF": "CHF_ret",
    "TIPS": "TIPS_ret"
}
rows = []
for name, col in series_map.items():
    if col not in merged_new.columns:
        print(f"⚠ {col} missing, skipping.")
        continue

    metrics = compute_metrics_all(
        merged_new[col],
        rf_cash_ann=Risk_Free    
    )
    metrics["Series"] = name
    rows.append(metrics)

metrics_df = pd.DataFrame(rows).set_index("Series")
print(metrics_df.round(3))


# Crisis Windows (you can edit or add more)
crisis_periods = {
    "Financial Crisis (2007-2009)": ("2007-01-01", "2009-12-31"),
    "COVID-19 Pandemic (2020-2021)": ("2020-01-01", "2021-12-31"),
    "Rate Shock (2022)": ("2022-01-01", "2022-12-31"),
}

# Map names to return columns
series_map = {
    "Portfolio": "Port_Return",
    "Cash": "Cash_ret",
    "Gov10Y": "Long Term Bond_ret",
    "IG_Credit": "Investment Grade_ret",
    "HY_Credit": "High Yield_ret",
    "CHF": "CHF_ret",
    "TIPS": "TIPS_ret"
}

def total_return_in_period(df, col, start, end):
    mask = (df["Date"] >= start) & (df["Date"] <= end)
    ret = df.loc[mask, col].dropna()
    if len(ret) == 0:
        return np.nan
    total = (1 + ret).prod() - 1
    return total * 100   # percent

# Calculate total returns for each crisis and each asset
crisis_results = {}

for crisis_name, (start, end) in crisis_periods.items():
    result_rows = {}
    for name, col in series_map.items():
        if col in merged_new.columns:
            result_rows[name] = total_return_in_period(merged_new, col, start, end)
    crisis_results[crisis_name] = result_rows

# Convert to a DataFrame for readability
crisis_df = pd.DataFrame(crisis_results).round(2)
print("\n=== Total Returns During Crisis Periods (%): ===\n")
print(crisis_df)

#print(merged_new)
#merged_new.to_excel(r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Company Project\Final Project\Signals_Final.xlsx")

