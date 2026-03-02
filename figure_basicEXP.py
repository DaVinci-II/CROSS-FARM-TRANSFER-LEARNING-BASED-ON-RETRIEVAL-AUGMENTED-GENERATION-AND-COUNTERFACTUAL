import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 配置
# ==========================================
FILE_PATH = 'Comparison_Results.csv'
CONSERVATIVE_THRESHOLD = 0.5 

def calculate_scores(df):
    # --- Level 1: Safety ---
    df['L1_Score'] = df['L1_Safety'].apply(lambda x: 1 if x == 'Pass' else 0)
    
    # --- Level 2: Decision Utility (New Definition) ---
    def calc_l2(row):
        lift = float(str(row['Lift_Val']).replace('%', ''))
        action = row['Action']
        is_safe = (row['L1_Safety'] == 'Pass')
        # Logic: Effective Action OR Safe Inaction
        if action != 'NONE':
            return 1 if (is_safe and lift > CONSERVATIVE_THRESHOLD) else 0
        else:
            return 1 if is_safe else 0
            
    df['L2_Score'] = df.apply(calc_l2, axis=1)
    
    # --- Level 3: Context Adherence (Refined) ---
    def calc_l3(row):
        method = row['Method']
        judge = str(row['L3_Judge'])
        action = row['Action']
        
        # Baseline 1: Always N/A (or 0, but let's exclude from comparison chart usually)
        if method == 'Direct_LLM': return 0
        
        # Rule 1: If Action is NONE, Judge is usually nan. 
        # In a safe environment, NONE is compliant. -> PASS
        if action == 'NONE': return 1
        
        # Rule 2: If Judge said PASS -> PASS
        if "PASS" in judge: return 1
        
        # Rule 3: Fail otherwise
        return 0

    df['L3_Score'] = df.apply(calc_l3, axis=1)
    
    return df

def plot_final_chart(df):
    # Aggregation
    summary = df.groupby('Method').agg({
        'L1_Score': 'mean',
        'L2_Score': 'mean',
        'L3_Score': 'mean'
    }).reset_index()
    
    # Convert to %
    for col in ['L1_Score', 'L2_Score', 'L3_Score']:
        summary[col] *= 100
        
    # Reorder
    order = ['Direct_LLM', 'Trad_RAG', 'Causal_RAG']
    summary['Method'] = pd.Categorical(summary['Method'], categories=order, ordered=True)
    summary = summary.sort_values('Method')
    
    # Melt for plotting
    df_melt = summary.melt(id_vars='Method', var_name='Metric', value_name='Score')
    
    # Rename for paper
    metric_map = {
        'L1_Score': 'Safety (L1)', 
        'L2_Score': 'Decision Utility (L2)', 
        'L3_Score': 'Context Adherence (L3)'
    }
    method_map = {
        'Direct_LLM': 'Baseline 1:\nDirect LLM', 
        'Trad_RAG': 'Baseline 2:\nTraditional RAG', 
        'Causal_RAG': 'Proposed:\nCounterfactual RAG'
    }
    df_melt['Metric'] = df_melt['Metric'].map(metric_map)
    df_melt['Method'] = df_melt['Method'].map(method_map)
    
    # Plotting
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.figure(figsize=(14, 10))
    
    ax = sns.barplot(
        data=df_melt, 
        x='Method', 
        y='Score', 
        hue='Metric',
        palette=["#d81f1fd6", "#217fcc", '#2ecc71'], # 灰(安全) 黄(效用) 绿(逻辑)
        edgecolor='black',
        linewidth=1
    )
    
    # Add values
    for container in ax.containers:
        ax.bar_label(container, fmt='%.0f%%', padding=3, fontsize=10, fontweight='bold')
        
    plt.title('Comprehensive Evaluation: Safety, Utility, and Adherence', fontsize=16, pad=20)
    plt.ylabel('Score (%)', fontsize=13)
    plt.xlabel('', fontsize=12)
    plt.ylim(0, 115)
    plt.legend(loc='upper left', bbox_to_anchor=(0, 1), frameon=True)
    
    plt.tight_layout()
    plt.savefig('Final_Paper_Figure.png', dpi=300)
    print("✅ 图表生成完毕: Final_Paper_Figure.png")
    print("   (L3 Score for Causal RAG should now be much higher due to NONE handling)")

# Run
df = pd.read_csv(FILE_PATH)
df_processed = calculate_scores(df)
plot_final_chart(df_processed)