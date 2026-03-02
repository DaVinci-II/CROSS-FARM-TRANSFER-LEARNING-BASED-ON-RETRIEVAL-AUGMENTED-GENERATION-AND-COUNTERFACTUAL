import pandas as pd

# 读取文件
# 注意：根据原文件格式，表头在第2行，所以使用 header=1
# 请确保文件名与您本地的文件名一致
file_path = 'EXP1_Water_quality_measurments_Senso.csv'
df = pd.read_csv(file_path, header=1)

# 选择包含日期和需要计算均值的环境参数列
# 注意：原文件中右侧的日期列名为 'Date .1'
target_cols = ['Date .1', 'RH %', 'Air temp. C', 'CO2 PPM']
df_subset = df[target_cols].copy()

# 重命名列名以方便后续处理
df_subset.rename(columns={'Date .1': 'Date'}, inplace=True)

# 将日期列转换为 datetime 格式，并归一化（去掉时间，只保留日期）
# errors='coerce' 会将无法解析的格式设为 NaT，防止报错
df_subset['Date'] = pd.to_datetime(df_subset['Date'], errors='coerce').dt.normalize()

# 删除日期为空的行（如果有）
df_subset = df_subset.dropna(subset=['Date'])

# 按日期分组，并计算指定列的平均值
daily_means = df_subset.groupby('Date')[['RH %', 'Air temp. C', 'CO2 PPM']].mean().reset_index()

# 按日期排序
daily_means = daily_means.sort_values('Date')

# 查看前几行
print("处理后的数据前5行：")
print(daily_means.head())

# 保存为新的 CSV 文件
output_filename = 'Daily_Water_Quality_Means.csv'
daily_means.to_csv(output_filename, index=False)

print(f"\n文件已成功保存为: {output_filename}")