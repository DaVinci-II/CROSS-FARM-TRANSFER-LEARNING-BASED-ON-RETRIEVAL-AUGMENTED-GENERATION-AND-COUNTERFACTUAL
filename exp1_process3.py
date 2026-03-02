import pandas as pd
import numpy as np
import re

# 1. 读取文件
file_path = 'EXP1_Head_diameter.csv'
# 使用 header=None 读取，因为文件结构复杂，需要手动解析
df_raw = pd.read_csv(file_path, header=None, dtype=str)

# 2. 解析表头，建立列索引与天数的映射
# 第一行包含 "day 3", "day 6" 等信息
days_row = df_raw.iloc[0]
day_map = {} # {列索引: 天数}

for i in range(0, len(days_row), 2):
    if i+1 >= len(days_row): break
    val = str(days_row[i]).lower()
    match = re.search(r'(\d+)', val)
    if match:
        day_num = int(match.group(1))
        # 数据在紧随其后的下一列 (i+1)
        day_map[i+1] = day_num

# 3. 提取并清洗数据
data = []
current_replicate = None

for idx, row in df_raw.iterrows():
    if idx == 0: continue # 跳过第一行
    
    first_cell = str(row[0]).strip()
    
    # 识别 Replicate 块
    if 'Replicate' in first_cell:
        current_replicate = first_cell
        continue
    
    # 跳过表头行
    if 'Plant no' in first_cell:
        continue
        
    # 提取数据行 (以数字开头)
    if first_cell.isdigit():
        plant_no = int(first_cell)
        
        # 遍历该行对应的所有天数列
        for col_idx, day in day_map.items():
            val = str(row[col_idx]).strip()
            
            # 检查格式是否为 "数字*数字"
            if '*' in val:
                try:
                    parts = val.split('*')
                    if len(parts) == 2:
                        l = float(parts[0])
                        w = float(parts[1])
                        # 计算平均直径
                        diameter = (l + w) / 2
                        data.append({
                            'Day': day,
                            'Diameter': diameter
                        })
                except ValueError:
                    continue

# 转换为 DataFrame
df_clean = pd.DataFrame(data)

# 4. 计算每日均值
daily_head = df_clean.groupby('Day')['Diameter'].mean().reset_index()

# 5. 生成完整日期序列并插值
# 创建从最小天数到最大天数的完整序列
min_day = daily_head['Day'].min()
max_day = daily_head['Day'].max()
all_days = pd.DataFrame({'Day': range(min_day, max_day + 1)})

# 合并数据
df_interpolated = pd.merge(all_days, daily_head, on='Day', how='left')

# 线性插值填充缺失值
df_interpolated['Diameter'] = df_interpolated['Diameter'].interpolate(method='linear')

# 保留两位小数
df_interpolated['Diameter'] = df_interpolated['Diameter'].round(2)

# 6. 保存结果
output_filename = 'Processed_Head_Diameter_Interpolated.csv'
df_interpolated.to_csv(output_filename, index=False)

print(f"处理完成，结果已保存为 {output_filename}")
print(df_interpolated)