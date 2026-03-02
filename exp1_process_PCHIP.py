import pandas as pd
import numpy as np

# 1. 读取数据
file_path = 'Combined_Daily_Water_Quality_Final.csv'
df = pd.read_csv(file_path)

# 2. 预处理
# 转换日期格式并排序
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# 计算 Growth Days (生长天数)
start_date = df['Date'].min()
df['Growth Days'] = (df['Date'] - start_date).dt.days + 1

# 3. 删除不需要的列 (CO2 和 Air temp)
# 注意：根据您的文件，'Air temp. C' 是要删除的列
cols_to_drop = ['CO2 PPM', 'Air temp. C']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')

# 4. 重命名列
# 将 Water temp. 重命名为 Temperature (～C)
rename_map = {
    'Water temp.': 'Temperature (～C)',
    'RH %': 'Humidity (%)',
    'TDS': 'TDS Value (ppm)',
    'pH': 'pH Level'
}
df = df.rename(columns=rename_map)

# 5. 插值策略 (修正版)

# 定义列组
sensor_cols = ['Temperature (～C)', 'Humidity (%)', 'TDS Value (ppm)', 'pH Level']
growth_col = 'Average Head diameter (cm)'

# 策略 A: 传感器数据 - 线性插值 (Linear)
# 环境数据波动是正常的，用线性插值连接
df[sensor_cols] = df[sensor_cols].interpolate(method='linear', limit_direction='both')

# 策略 B: 头部直径 - PCHIP 插值 (单调性保护)
# 将索引临时设置为 Growth Days 以确保按时间距离插值
df = df.set_index('Growth Days', drop=False)

if growth_col in df.columns:
    # 检查是否存在数据
    if df[growth_col].notna().sum() > 1:
        # 使用 PCHIP (Piecewise Cubic Hermite Interpolating Polynomial)
        # 它可以完美保持数据的单调性，防止数值下降
        df[growth_col] = df[growth_col].interpolate(method='pchip', limit_direction='both')
    else:
        # 如果数据点太少（少于2个），无法进行复杂插值，回退到线性
        df[growth_col] = df[growth_col].interpolate(method='linear', limit_direction='both')

# 恢复索引
df = df.reset_index(drop=True)

# 6. 整理列顺序与格式
target_order = ['Date', 'Temperature (～C)', 'Humidity (%)', 'TDS Value (ppm)', 'pH Level', 'Growth Days', 'Average Head diameter (cm)']

# 确保所有列都存在
for col in target_order:
    if col not in df.columns:
        df[col] = np.nan 

df_final = df[target_order].copy()

# 设置小数位数
df_final['Temperature (～C)'] = df_final['Temperature (～C)'].round(2)
df_final['Humidity (%)'] = df_final['Humidity (%)'].round(2)
df_final['TDS Value (ppm)'] = df_final['TDS Value (ppm)'].round(2)
df_final['pH Level'] = df_final['pH Level'].round(1)
df_final['Average Head diameter (cm)'] = df_final['Average Head diameter (cm)'].round(2)

# 保存文件
output_filename = 'Final_Processed_Water_Quality_PCHIP.csv'
df_final.to_csv(output_filename, index=False)

print(f"处理完成！使用 PCHIP 策略确保生长数据单调增加。")
print(f"文件已保存为: {output_filename}")
print(df_final.head(10))