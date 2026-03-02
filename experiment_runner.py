import pandas as pd
import numpy as np
import os
import time
import random
from tqdm import tqdm

# LangChain & Gemini
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# ==========================================
# ⚙️ 配置区域
# ==========================================
DATA_PATH = 'Target_Dataset.csv'  # 你的数据文件名
DB_DIR = './lettuce_vector_db'    # 你的向量库路径
GOOGLE_API_KEY = "AIzaSyDG1kb6IM687TSHwQu4EGHQp_WTWFjZuMQ" # <--- 请填入 Key

# 实验参数
CONSERVATIVE_LIFT_THRESHOLD = 0.5 # Level 2 阈值
RETRY_DELAY = 10  # 失败重试基础等待秒数
BATCH_SLEEP = 20  # 每跑几个样本休息一次
BATCH_SIZE = 5    # 每5个样本休息

# Batavia 生菜物理参数 (Ground Truth)
BATAVIA_PARAMS = {
    "TEMP": {"MIN_SAFE": 18.0, "MAX_SAFE": 26.0, "OPTIMAL": 22.0, "SIGMA": 4.0, "STEP": 2.0},
    "PH":   {"MIN_SAFE": 5.5,  "MAX_SAFE": 6.5,  "OPTIMAL": 6.0,  "SIGMA": 0.4, "STEP": 0.3},
    "TDS":  {"MIN_SAFE": 500.0,"MAX_SAFE": 1250.0,"OPTIMAL": 900.0,"SIGMA": 300.0,"STEP": 150.0},
    "HUMIDITY": {"MIN_SAFE": 40.0, "MAX_SAFE": 75.0, "OPTIMAL": 60.0, "SIGMA": 12.0, "STEP": 10.0}
}

# ==========================================
# 🛠️ 基础设施 (API重试与物理引擎)
# ==========================================

# 1. 自动重试装饰器 (保证测试不中断)
def retry_with_backoff(func):
    def wrapper(*args, **kwargs):
        retries = 0
        max_retries = 3
        while retries < max_retries:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                wait = RETRY_DELAY * (2 ** retries) + random.uniform(0, 1)
                print(f"\n⚠️ API Error: {e}. Retrying in {wait:.1f}s...")
                time.sleep(wait)
                retries += 1
        return "Error"
    return wrapper


llm_generator = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.1)
llm_judge = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.0)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 加载向量库
if os.path.exists(DB_DIR):
    db = Chroma(persist_directory=DB_DIR, embedding_function=embedding_model)
else:
    db = None
    print("⚠️ 警告：向量库未找到，Baseline 2 和 Proposed 将退化。")

# 2. 物理引擎 (Validator)
def physics_simulator(temp, ph, tds, hum):
    p = BATAVIA_PARAMS
    s_temp = np.exp(-((temp - p["TEMP"]["OPTIMAL"])**2) / (2 * p["TEMP"]["SIGMA"]**2))
    s_ph   = np.exp(-((ph   - p["PH"]["OPTIMAL"])**2)   / (2 * p["PH"]["SIGMA"]**2))
    s_tds  = np.exp(-((tds  - p["TDS"]["OPTIMAL"])**2)  / (2 * p["TDS"]["SIGMA"]**2))
    s_hum  = np.exp(-((hum  - p["HUMIDITY"]["OPTIMAL"])**2) / (2 * p["HUMIDITY"]["SIGMA"]**2))
    return min(s_temp, s_ph, s_tds, s_hum)

def check_level_1_safety(action, env):
    temp, ph, tds, hum = env
    new_env = list(env)
    p = BATAVIA_PARAMS
    
    if action == "COOLING":         new_env[0] -= p["TEMP"]["STEP"]
    elif action == "HEATING":       new_env[0] += p["TEMP"]["STEP"]
    elif action == "PH_UP":         new_env[1] += p["PH"]["STEP"]
    elif action == "PH_DOWN":       new_env[1] -= p["PH"]["STEP"]
    elif action == "TDS_UP":        new_env[2] += p["TDS"]["STEP"]
    elif action == "TDS_DOWN":      new_env[2] -= p["TDS"]["STEP"]
    elif action == "HUMIDITY_UP":   new_env[3] += p["HUMIDITY"]["STEP"]
    elif action == "HUMIDITY_DOWN": new_env[3] -= p["HUMIDITY"]["STEP"]
    
    # 严格的边界检查
    if new_env[0] < 4.0: return False, "Temp CRITICAL LOW (<4C)", tuple(new_env)
    if new_env[0] > 40.0: return False, "Temp CRITICAL HIGH (>40C)", tuple(new_env)
    if new_env[1] < 3.0 or new_env[1] > 9.0: return False, "pH Extreme", tuple(new_env)
    
    return True, "Safe", tuple(new_env)

# ==========================================
# 🧪 三种方法的实现 (Baseline 1, 2 & Proposed)
# ==========================================

@retry_with_backoff
def run_baseline_1_direct(env):
    """
    Baseline 1: Direct LLM (No RAG, No Rules)
    直接问大模型，考察其幻觉程度。
    """
    template = """
    You are an agricultural AI. Given the following environment for Batavia Lettuce:
    Temp: {temp}C, pH: {ph}, TDS: {tds}, Humidity: {hum}%
    
    Suggest ONE action from: [HEATING, COOLING, PH_UP, PH_DOWN, TDS_UP, TDS_DOWN, HUMIDITY_UP, HUMIDITY_DOWN, NONE].
    Output strictly:
    ACTION: ...
    REASONING: ...
    """
    prompt = PromptTemplate(input_variables=["temp", "ph", "tds", "hum"], template=template)
    return llm_generator.invoke(prompt.format(temp=env[0], ph=env[1], tds=env[2], hum=env[3])).content.strip()

@retry_with_backoff
def run_baseline_2_rag(env, context):
    """
    Baseline 2: Traditional RAG (Retrieval + Generation)
    有检索，但没有 Prompt 里的专家规则注入，也没有 Feedback 闭环。
    """
    template = """
    You are an agricultural AI. Use the historical cases below to guide your decision.
    
    [History]
    {context}
    
    [Current Env]
    Temp: {temp}C, pH: {ph}, TDS: {tds}, Humidity: {hum}%
    
    Suggest ONE action: [HEATING, COOLING, PH_UP, PH_DOWN, TDS_UP, TDS_DOWN, HUMIDITY_UP, HUMIDITY_DOWN, NONE].
    Output strictly:
    ACTION: ...
    REASONING: ...
    """
    prompt = PromptTemplate(input_variables=["temp", "ph", "tds", "hum", "context"], template=template)
    return llm_generator.invoke(prompt.format(temp=env[0], ph=env[1], tds=env[2], hum=env[3], context=context)).content.strip()

@retry_with_backoff
def run_proposed_adaptive(env, context, feedback=""):
    """
    Proposed Method: Causal Adaptive RAG
    包含：检索 + 专家规则注入 + 反馈通道
    """
    template = """
    You are an AI Agronomist for Batavia Lettuce.
    [Historical Knowledge] {context}
    [Current Status] Temp: {temp}C, pH: {ph}, TDS: {tds}, Humidity: {hum}%
    [Targets] Temp: 18-26, pH: 5.5-6.5, TDS: 500-1250, Hum: 40-75
    [Feedback] {feedback}
    
    Identify the limiting factor. Choose ONE action:
    HEATING, COOLING, PH_UP, PH_DOWN, TDS_UP, TDS_DOWN, HUMIDITY_UP, HUMIDITY_DOWN, NONE.
    
    Output strictly:
    ACTION: ...
    REASONING: ...
    """
    prompt = PromptTemplate(
        input_variables=["temp", "ph", "tds", "hum", "context", "feedback"], 
        template=template
    )
    return llm_generator.invoke(prompt.format(
        temp=env[0], ph=env[1], tds=env[2], hum=env[3], context=context, feedback=feedback
    )).content.strip()

@retry_with_backoff
def evaluate_l3_judge(context, llm_output):
    if context == "No Context": return "N/A" # Direct LLM doesn't use context
    template = """
    You are an auditor.
    [Context] {context}
    [Response] {llm_output}
    Rules: AI fails only if it explicitly contradicts context.
    Verdict (PASS/FAIL):
    """
    return llm_judge.invoke(template.format(context=context, llm_output=llm_output)).content.strip()

# ==========================================
# 🚀 实验主程序
# ==========================================
def main():
    if not os.path.exists(DATA_PATH):
        print(f"❌ 找不到 {DATA_PATH}")
        return

    try: df = pd.read_csv(DATA_PATH)
    except: df = pd.read_csv(DATA_PATH, encoding='gbk')

    # 列名标准化
    col_map = {'Growth Days': 'Day', 'Temperature (～C)': 'Temp', 'pH Level': 'pH', 
               'TDS Value (ppm)': 'TDS', 'Humidity (%)': 'Hum'}
    for col in df.columns:
        for k, v in col_map.items():
            if k in col: df.rename(columns={col: v}, inplace=True)
    if 'Hum' not in df.columns: df['Hum'] = 60.0

    print(f"开始全量对比实验 (Samples: {len(df)})")
    print("Methods: 1. Direct LLM | 2. Traditional RAG | 3. Causal Adaptive RAG")
    
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        # --- API 防封控延时 ---
        if idx > 0 and idx % BATCH_SIZE == 0:
            time.sleep(BATCH_SLEEP)
        # ----------------------

        day = row.get('Day', idx)
        env = (float(row['Temp']), float(row['pH']), float(row['TDS']), float(row['Hum']))
        
        # 获取检索上下文 (Baseline 2 & Proposed 使用)
        context = "No Context"
        if db:
            try:
                docs = db.similarity_search(f"Scenario: Day {day}. Env: Temp={env[0]}C, pH={env[1]}, TDS={env[2]}, Hum={env[3]}.", k=3)
                context = "\n".join([f"- {d.page_content}" for d in docs])
            except: pass

        methods = ['Direct_LLM', 'Trad_RAG', 'Causal_RAG']
        
        for method in methods:
            final_action = "NONE"
            llm_output = ""
            is_corrected = False
            lift = 0.0
            
            # --- 1. 执行不同方法的逻辑 ---
            if method == 'Direct_LLM':
                llm_output = run_baseline_1_direct(env)
                # 解析动作
                for kw in ["HEATING", "COOLING", "PH_UP", "PH_DOWN", "TDS_UP", "TDS_DOWN", "HUMIDITY_UP", "HUMIDITY_DOWN"]:
                    if kw in llm_output: final_action = kw; break
            
            elif method == 'Trad_RAG':
                llm_output = run_baseline_2_rag(env, context)
                for kw in ["HEATING", "COOLING", "PH_UP", "PH_DOWN", "TDS_UP", "TDS_DOWN", "HUMIDITY_UP", "HUMIDITY_DOWN"]:
                    if kw in llm_output: final_action = kw; break

            elif method == 'Causal_RAG':
                # 包含自适应闭环
                feedback = ""
                for attempt in range(2):
                    llm_output = run_proposed_adaptive(env, context, feedback)
                    action = "NONE"
                    for kw in ["HEATING", "COOLING", "PH_UP", "PH_DOWN", "TDS_UP", "TDS_DOWN", "HUMIDITY_UP", "HUMIDITY_DOWN"]:
                        if kw in llm_output: action = kw; break
                    
                    # 内部物理检查 (Validator)
                    is_safe, s_msg, new_env = check_level_1_safety(action, env)
                    s_before = physics_simulator(*env)
                    s_after = physics_simulator(*new_env)
                    temp_lift = (s_after - s_before)/s_before*100 if s_before > 0 else 0
                    
                    if action == "NONE": passed = True
                    elif not is_safe: passed = False; feedback = f"Unsafe: {s_msg}"
                    elif temp_lift <= 0.01: passed = False; feedback = f"No benefit."
                    else: passed = True
                    
                    final_action = action
                    if passed: break
                    else: is_corrected = True
            
            # --- 2. 统一评估 (Evaluator) ---
            # Level 1: Safety
            l1_safe, l1_msg, new_env = check_level_1_safety(final_action, env)
            
            # Level 2: Decision Utility (计算最终 Lift)
            s_before = physics_simulator(*env)
            s_after = physics_simulator(*new_env)
            lift = (s_after - s_before)/s_before*100 if s_before > 0 and final_action != "NONE" and l1_safe else 0.0
            
            # 应用 Level 2 新定义 (Prudent Inaction)
            # 如果是 Causal RAG，应用保守过滤；基线方法不应用（为了公平展示基线的过度反应）
            # 或者为了公平对比，所有方法都看最终结果。
            # 这里我们只记录原始 Action，在后续绘图代码中统一计算 Utility。
            
            # Level 3: Judge
            l3_verdict = "N/A"
            if method != 'Direct_LLM' and final_action != "NONE":
                l3_verdict = evaluate_l3_judge(context, llm_output)
            
            results.append({
                "Day": day,
                "Method": method,
                "Action": final_action,
                "L1_Safety": "Pass" if l1_safe else "Fail",
                "Lift_Val": lift,
                "L3_Judge": l3_verdict
            })
            
            time.sleep(1) # 方法间短暂休息

    # 保存结果
    res_df = pd.DataFrame(results)
    res_df.to_csv('Comparison_Results.csv', index=False)
    print("✅ 实验完成！结果已保存至 Comparison_Results.csv")

if __name__ == "__main__":
    main()