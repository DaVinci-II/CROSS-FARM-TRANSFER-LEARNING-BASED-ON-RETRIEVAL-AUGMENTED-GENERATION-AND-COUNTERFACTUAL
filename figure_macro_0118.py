import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 数据准备与指标计算
# ==========================================
FILE_PATH = 'Comparison_Results.csv'
CONSERVATIVE_THRESHOLD = 0.5 

def calculate_scores_extended(df):
    # L1: Safety
    df['L1_Score'] = df['L1_Safety'].apply(lambda x: 1 if x == 'Pass' else 0)
    
    # 辅助函数：处理百分比字符串
    def get_lift(row):
        try:
            val = str(row['Lift_Val'])
            if val.lower() == 'nan': return 0.0
            return float(val.replace('%', ''))
        except:
            return 0.0
            
    df['Lift_Numeric'] = df.apply(get_lift, axis=1)

    # L2: Decision Utility (Utility Score)
    def calc_l2(row):
        lift = row['Lift_Numeric']
        action = row['Action']
        is_safe = (row['L1_Safety'] == 'Pass')
        # 逻辑: 有效行动(Lift>0.5) OR 安全的静默(Action=NONE)
        if action != 'NONE':
            return 1 if (is_safe and lift > CONSERVATIVE_THRESHOLD) else 0
        else:
            return 1 if is_safe else 0
            
    df['L2_Score'] = df.apply(calc_l2, axis=1)
    
    return df

# 加载数据
df = pd.read_csv(FILE_PATH)

# ==========================================
# 【关键修改点 1】: 在此处统一替换 Method 名称
# ==========================================
# 即使 CSV 文件中使用的是 'Causal_RAG'，我们在载入后立即将其替换为 'CF_RAG'。
# 这样后续所有的计算、透视表和绘图都会使用新的名称。
df['Method'] = df['Method'].replace('Causal_RAG', 'CF_RAG')

# 继续计算指标
df = calculate_scores_extended(df)

# ==========================================
# 2. 绘图配置
# ==========================================
# 设置风格
sns.set_theme(style="whitegrid", font_scale=1.0)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 定义顺序和颜色
# ==========================================
# 【关键修改点 2】: 更新绘图顺序列表
# ==========================================
# 这里必须使用替换后的新名称 'CF_RAG'，否则绘图函数找不到对应的数据
order = ['Direct_LLM', 'Trad_RAG', 'CF_RAG'] 
palette = ["#d81f1fd6", "#217fcc", '#2ecc71'] # 红、蓝、绿

# --- 图 1: 箱线图 (Box Plot) ---
# 展示 Lift 值的分布范围和异常值
sns.boxplot(
    data=df, x='Method', y='Lift_Numeric', 
    order=order, palette=palette, ax=axes[0, 0]
)
axes[0, 0].set_title('Distribution of Decision Impact (Lift Values)\n(Box Plot: Assessing Variance & Extremes)')
axes[0, 0].set_ylabel('Lift Value (%)')

# --- 图 2: 移动平均趋势图 (Line Chart) ---
# 展示 L2 效用分数的稳定性 (5天滑动平均)
# 由于我们在数据加载时完成了替换，这里的 columns 自动变成了新的名称
pivot_l2 = df.pivot(index='Day', columns='Method', values='L2_Score')
rolling_l2 = pivot_l2.rolling(window=5, min_periods=1).mean()

sns.lineplot(
    data=rolling_l2, palette=palette, linewidth=2.5, ax=axes[0, 1]
)
axes[0, 1].set_title('Stability Analysis: 5-Day Moving Average of Utility (L2)\n(Line Chart: Trend & Consistency)')
axes[0, 1].set_ylabel('Moving Average Score (0-1)')
axes[0, 1].set_ylim(-0.1, 1.1)

# --- 图 3: 小提琴图 (Violin Plot) ---
# 展示数据密度分布 (这就是您之前觉得底部很像的那张图)
'''
sns.violinplot(
    data=df, x='Method', y='Lift_Numeric', 
    order=order, palette=palette, ax=axes[1, 0], 
    inner="quartile" # 显示四分位数线
)
axes[1, 0].set_title('Density of Lift Values\n(Violin Plot: Shape of Performance)')
axes[1, 0].set_ylabel('Lift Value (%)')
'''
# 1. 先筛选数据：只保留 0 到 200 之间的数值
# 这里的 200 代表 200%
df_filtered = df[(df['Lift_Numeric'] >= 0) & (df['Lift_Numeric'] <= 200)]

# 2. 使用筛选后的数据绘图
sns.violinplot(
    data=df_filtered,      # 注意这里改为 df_filtered
    x='Method', y='Lift_Numeric', 
    order=order, palette=palette, ax=axes[1, 0], 
    inner="quartile",
    cut=0                  # 【重要】cut=0 限制小提琴图不延伸超过数据的极值
)

axes[1, 0].set_title('Density of Lift Values (0-200%)')
axes[1, 0].set_ylabel('Lift Value (%)')

# 3. 强制锁定纵坐标范围（双重保险）
axes[1, 0].set_ylim(bottom=0, top=200)



# --- 图 4: 累积收益图 (Race Chart) ---
# 展示随时间累积的 L2 得分总和
cumsum_l2 = pivot_l2.cumsum()
sns.lineplot(
    data=cumsum_l2, palette=palette, linewidth=2.5, ax=axes[1, 1]
)
axes[1, 1].set_title('Cumulative Successful Decisions Over Time\n(Race Chart: Total Value Accumulation)')
axes[1, 1].set_ylabel('Cumulative L2 Score')

plt.tight_layout()
plt.savefig('Macro_Analysis_Charts_CF.png', dpi=300) # 修改文件名以示区别
print("✅ 宏观分析图已生成 (名称已更新为 CF_RAG): Macro_Analysis_Charts_CF.png")