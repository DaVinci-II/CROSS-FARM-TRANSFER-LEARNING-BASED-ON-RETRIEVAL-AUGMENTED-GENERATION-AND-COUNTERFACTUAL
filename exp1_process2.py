import pandas as pd
import numpy as np

# ==========================================
# 1. 设置文件路径
# ==========================================
env_file_path = 'EXP1_Water_quality_measurments_Senso.csv'
portable_file_path = 'EXP1_Water_quality_parametersPortabl.csv'
output_file_path = 'Final_Water_Quality_Formatted.csv'

# ==========================================
# 2. 处理环境数据 (只取湿度，忽略 CO2 和气温)
# ==========================================
# 注意：虽然这一步提取了所有列，但后面会根据要求删除不需要的列
df_env = pd.read_csv(env_file_path, header=1)
df_env_subset = df_env[['Date .1', 'RH %']].copy() # 只保留需要的 RH%
df_env_subset.rename(columns={'Date .1': 'Date'}, inplace=True)
df_env_subset['Date'] = pd.to_datetime(df_env_subset['Date'], errors='coerce').dt.normalize()
df_env_subset = df_env_subset.dropna(subset=['Date'])
df_env_daily = df_env_subset.groupby('Date')[['RH %']].mean().reset_index()

# ==========================================
# 3. 处理便携式水质数据 (pH, TDS, 水温)
# ==========================================
df_portable_raw = pd.read_csv(portable_file_path, header=None)
df_portable = df_portable_raw.iloc[3:].copy()

# 定义列索引
ph_cols = [1, 5, 9, 13, 17, 21, 29, 33, 37, 41, 45, 49]
tds_cols = [3, 7, 11, 15, 19, 23, 31, 35, 39, 43, 47, 51]
temp_cols = [4, 8, 12, 16, 20, 24, 32, 36, 40, 44, 48, 52]

def get_row_mean(row, col_indices):
    values = row[col_indices]
    return pd.to_numeric(values, errors='coerce').mean()

df_portable['pH'] = df_portable.apply(lambda row: get_row_mean(row, ph_cols), axis=1)
df_portable['TDS'] = df_portable.apply(lambda row: get_row_mean(row, tds_cols), axis=1)
df_portable['Water temp.'] = df_portable.apply(lambda row: get_row_mean(row, temp_cols), axis=1)

# 修复日期
def fix_date(d):
    if pd.isna(d): return pd.NaT
    d = str(d).strip()
    if d.startswith('2024/10/3'): return pd.Timestamp('2024-03-10')
    if d.startswith('2024/11/3'): return pd.Timestamp('2024-03-11')
    if d.startswith('2024/12/3'): return pd.Timestamp('2024-03-12')
    return pd.to_datetime(d, dayfirst=True, errors='coerce')

df_portable['Date'] = df_portable[0].apply(fix_date)

# 清洗并计算日均值
df_portable_clean = df_portable.dropna(subset=['Date'])[['Date', 'pH', 'TDS', 'Water temp.']].copy()
df_portable_clean['Date'] = df_portable_clean['Date'].dt.normalize()
df_portable_daily = df_portable_clean.groupby('Date').mean().reset_index()

# ==========================================
# 4. 合并与整理
# ==========================================
df_combined = pd.merge(df_env_daily, df_portable_daily, on='Date', how='outer')
df_combined = df_combined.sort_values('Date')

# 重命名列
rename_map = {
    'Water temp.': 'Temperature (°C)',
    'RH %': 'Humidity (%)',
    'TDS': 'TDS Value (ppm)',
    'pH': 'pH Level'
}
df_combined.rename(columns=rename_map, inplace=True)

# 确保列存在 (处理可能因为 merge 导致的 NaN 列)
cols_needed = ['Temperature (°C)', 'Humidity (%)', 'TDS Value (ppm)', 'pH Level']
for col in cols_needed:
    if col not in df_combined.columns:
        df_combined[col] = np.nan

# 线性插值填充空值
df_combined[cols_needed] = df_combined[cols_needed].interpolate(method='linear', limit_direction='both')

# 计算 Growth Days
start_date = df_combined['Date'].min()
df_combined['Growth Days'] = (df_combined['Date'] - start_date).dt.days + 1

# ==========================================
# 5. 格式化与保存
# ==========================================
# 设置最终列顺序
final_order = ['Date', 'Temperature (°C)', 'Humidity (%)', 'TDS Value (ppm)', 'pH Level', 'Growth Days']
df_final = df_combined[final_order].copy()

# 设置小数位数
# pH 保留 1 位，其他保留 2 位
df_final['pH Level'] = df_final['pH Level'].round(1)
df_final['Temperature (°C)'] = df_final['Temperature (°C)'].round(2)
df_final['Humidity (%)'] = df_final['Humidity (%)'].round(2)
df_final['TDS Value (ppm)'] = df_final['TDS Value (ppm)'].round(2)

# 保存
df_final.to_csv(output_file_path, index=False)
print(f"处理完成！文件已保存为: {output_file_path}")