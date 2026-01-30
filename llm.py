import pandas as pd
import numpy as np
import json
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# ---------------------------------------------------------
# 1. 沿用之前的特征工程逻辑 (确保特征一致性)
# ---------------------------------------------------------
# (此处省略你已有的 feature_engineering 和 behavioral_features 函数定义)
# 假设 df 已经按你之前的代码处理完毕，得到了 X_oot 和 y_oot
df = pd.read_feather('sample_transaction.feather')
df['txn_dte'] = pd.to_datetime(df['txn_dte'])
df['billing_date'] = pd.to_datetime(df['billing_date'])

# ---------------------------------------------------------
# 2. 核心特征工程函数 (竭尽所能版)
# ---------------------------------------------------------
def feature_engineering(df):
    # a. 首先按月聚合流水（每个月一行的基础金融状态）
    monthly_agg = df.groupby(['act_idn_sky', 'billing_cycle']).agg({
        'txn_amt': ['sum', 'mean', 'max', 'std', 'count'],
        'balance': 'first',
        'bank_delinquency_label': 'first'
    }).reset_index()
    
    # 扁平化列名
    monthly_agg.columns = ['act_idn_sky', 'billing_cycle', 'amt_sum', 'amt_mean', 'amt_max', 'amt_std', 'txn_cnt', 'balance', 'label']

    # b. 定义回溯窗口聚合 (1m, 3m, 6m)
    res_list = []
    for user_id, group in monthly_agg.groupby('act_idn_sky'):
        group = group.sort_values('billing_cycle')
        
        # 基础统计量滑动窗口
        for w in [3, 6]:
            group[f'avg_amt_{w}m'] = group['amt_sum'].rolling(window=w, min_periods=1).mean()
            group[f'avg_cnt_{w}m'] = group['txn_cnt'].rolling(window=w, min_periods=1).mean()
            group[f'max_balance_{w}m'] = group['balance'].rolling(window=w, min_periods=1).max()
        
        # 趋势类特征 (Velocity)
        group['amt_growth_1m_3m'] = group['amt_sum'] / (group['avg_amt_3m'] + 1e-6)
        group['cnt_growth_1m_3m'] = group['txn_cnt'] / (group['avg_cnt_3m'] + 1e-6)
        
        # 负债压力 (当前余额 vs 历史最高余额)
        group['balance_stress'] = group['balance'] / (group['max_balance_6m'] + 1e-6)
        
        # 稳定性特征 (变异系数)
        group['amt_stability_6m'] = group['amt_std'].rolling(window=6, min_periods=1).mean() / (group['avg_amt_6m'] + 1e-6)
        
        res_list.append(group)
    
    return pd.concat(res_list)

# ---------------------------------------------------------
# 3. 构造场景特征 (针对 MCC 和异常行为)
# ---------------------------------------------------------
def behavioral_features(df, df_agg):
    # 识别整数消费（套现常见特征）
    df['is_round_amt'] = df['txn_amt'].apply(lambda x: 1 if x % 100 == 0 else 0)
    round_feat = df.groupby(['act_idn_sky', 'billing_cycle'])['is_round_amt'].sum().reset_index()
    
    # 识别深夜消费 (23点-05点)
    df['hour'] = df['hour'] = df['txn_tme'].apply(lambda x: x.hour if pd.notnull(x) else np.nan)
    df['is_night'] = df['hour'].apply(lambda x: 1 if x < 5 or x >= 23 else 0)
    night_feat = df.groupby(['act_idn_sky', 'billing_cycle'])['is_night'].sum().reset_index()

    # 合并到主特征表
    df_agg = df_agg.merge(round_feat, on=['act_idn_sky', 'billing_cycle'], how='left')
    df_agg = df_agg.merge(night_feat, on=['act_idn_sky', 'billing_cycle'], how='left')
    return df_agg

# ---------------------------------------------------------
# 4. 执行流程
# ---------------------------------------------------------
df_agg = feature_engineering(df)
df_agg = behavioral_features(df, df_agg)

# 划分 Train 和 OOT
train_df = df_agg[df_agg['billing_cycle'] <= 201206]
oot_df = df_agg[df_agg['billing_cycle'] >= 201207]

# 准备特征
# 剔除 ID, 标签, 周期等非预测列
drop_cols = ['act_idn_sky', 'billing_cycle', 'label']
X_train = train_df.drop(columns=drop_cols)
y_train = train_df['label'].astype(int)
X_oot = oot_df.drop(columns=drop_cols)
y_oot = oot_df['label'].astype(int)

# ---------------------------------------------------------
# 2. AI 代理配置
# ---------------------------------------------------------
API_KEY = "sk-95af06c7-1905-4bfa-8153-e835371a6622"
BASE_URL = "https://2c2ch1u11-share-api.hf.space/v1"
MODEL = "deepseek-chat"
TIMEOUT = 30
MAX_RETRIES = 1

# ---------------------------------------------------------
# 训练数据统计（用于提供上下文）
# ---------------------------------------------------------
TRAIN_STATS = None

def compute_train_stats(X_train, y_train):
    """计算训练集的统计信息，用于给LLM提供分布上下文"""
    global TRAIN_STATS
    TRAIN_STATS = {}

    # 计算每个特征的全局统计
    for col in X_train.columns:
        TRAIN_STATS[col] = {
            'mean': float(X_train[col].mean()),
            'median': float(X_train[col].median()),
            'p75': float(X_train[col].quantile(0.75)),
            'p90': float(X_train[col].quantile(0.90)),
            'p95': float(X_train[col].quantile(0.95)),
            'max': float(X_train[col].max()),
        }

    # 计算违约用户的特征均值（高风险基准）
    fraud_df = X_train[y_train == 1]
    if len(fraud_df) > 0:
        TRAIN_STATS['fraud_mean'] = {col: float(fraud_df[col].mean()) for col in X_train.columns}

    # 计算正常用户的特征均值（低风险基准）
    normal_df = X_train[y_train == 0]
    if len(normal_df) > 0:
        TRAIN_STATS['normal_mean'] = {col: float(normal_df[col].mean()) for col in X_train.columns}

    return TRAIN_STATS


def get_percentile_label(value, col):
    """获取数值在训练集中的相对位置标签"""
    if TRAIN_STATS is None:
        return "unknown"
    stats = TRAIN_STATS.get(col, {})
    if not stats:
        return "unknown"

    if value > stats.get('p95', float('inf')):
        return "极高(>95%)"
    elif value > stats.get('p90', float('inf')):
        return "很高(90-95%)"
    elif value > stats.get('p75', float('inf')):
        return "较高(75-90%)"
    elif value > stats.get('median', float('inf')):
        return "中等偏高(50-75%)"
    elif value > stats.get('mean', float('-inf')):
        return "接近平均"
    else:
        return "较低(<50%)"


# ---------------------------------------------------------
# 优化后的提示词模板（含Few-shot示例和决策规则）
# ---------------------------------------------------------
RISK_ASSESSMENT_PROMPT = """你是一位资深信用卡风控专家。请基于以下用户数据，结合分布统计和决策规则，给出违约风险评估。

## 重要背景（评分前必读）
- 历史数据显示：约90%的用户能正常还款，仅约10%的用户会发生违约
- 因此，**默认情况下用户应被视为低风险**，除非有明确证据支持风险信号
- 评分标准应反映这一先验概率：大多数用户分数应在20-40分之间，只有明确异常才应>60分

## 一、训练集分布参考（用于判断相对风险水平）
- 违约用户平均负债压力指数: {fraud_balance_stress:.4f}
- 正常用户平均负债压力指数: {normal_balance_stress:.4f}
- 违约用户平均消费增长率: {fraud_amt_growth:.4f}
- 正常用户平均消费增长率: {normal_amt_growth:.4f}

## 二、当前用户数据
【核心财务指标】
- 当月消费总额: {amt_sum:.2f} (分布位置: {amt_sum_label})
- 当月交易笔数: {txn_cnt:.0f}
- 当前账户余额: {balance:.2f} (分布位置: {balance_label})
- 负债压力指数: {balance_stress:.4f} (分布位置: {balance_stress_label})
  * 该指数 = 当前余额 / 6个月最高余额，越接近1说明负债压力越大
- 消费增长率: {amt_growth_1m_3m:.4f} (分布位置: {amt_growth_label})
  * 该比率 = 当月消费 / 近3月平均消费，>1.5说明消费突增
- 消费稳定性: {amt_stability_6m:.4f} (分布位置: {stability_label})
  * 变异系数，越大说明消费波动越大

【行为风险特征】
- 整数消费笔数: {is_round_amt:.0f} (疑似套现行为计数)
- 深夜交易笔数: {is_night:.0f} (23点-5点异常交易)

【历史均值对比】
- 3个月平均消费: {avg_amt_3m:.2f}
- 6个月最高余额: {max_balance_6m:.2f}

## 三、风险决策规则（请严格遵循）
【高危信号】满足任意一条则风险分应在 60-85之间：
1. 负债压力指数 > 0.8 且处于90%分位以上
2. 消费增长率 > 2.0 (消费突然翻倍以上)
3. 整数消费笔数 >= 3 且 深夜交易笔数 >= 2
4. 当前余额极低(<100)但消费金额极高(>5000)

【中危信号】满足任意一条则风险分应在 40-60：
1. 负债压力指数在 0.6-0.8 之间
2. 消费增长率在 1.5-2.0 之间
3. 消费稳定性 > 1.0 (波动极大)
4. 整数消费笔数 >= 2

【低危/正常特征】满足以下多数条件则风险分应 < 35：
1. 负债压力指数 < 0.4
2. 消费增长率 0.8-1.3 之间（稳定消费）
3. 整数消费笔数 <= 1 且 深夜交易笔数 <= 1
4. 无多项指标同时异常

【基准分规则】
- 如果用户数据正常，无明显异常，**默认给25-35分**
- 只有在有明确风险证据时才应突破50分
- 85分以上应极少使用（仅极端异常情况）

## 四、输出要求
1. 先考虑：该用户是否属于90%的正常还款人群？
2. 检查是否有明确的高危或中危信号
3. 根据规则给出0-100的风险评分

请严格以JSON格式返回：
{{"risk_score": 整数(0-100), "reasoning": "先说明用户是否像正常还款人群，再说明触发了哪些规则"}}

## 五、Few-shot示例

示例1（低风险-正常用户）：
输入：负债压力指数=0.25，消费增长率=1.05，整数消费=0，深夜交易=0
分析：该用户属于90%正常人群，负债压力低(<0.4)，消费稳定(增长率接近1.0)，无异常行为
输出：{{"risk_score": 22, "reasoning": "用户表现正常，属于大多数正常还款人群。负债压力0.25<0.4、消费稳定1.05在0.8-1.3区间、无套现和深夜交易，无明显风险信号，按基准分规则给低分"}}

示例2（低风险-正常用户）：
输入：负债压力指数=0.35，消费增长率=1.2，整数消费=1，深夜交易=0
分析：该用户属于90%正常人群，虽有1笔整数消费但单一指标不构成风险
输出：{{"risk_score": 28, "reasoning": "用户整体表现正常。负债压力0.35<0.4、消费增长1.2稳定，虽有1笔整数消费但无其他异常，属于正常波动范围，给基准偏低分"}}

示例3（高风险-需关注）：
输入：负债压力指数=0.92，消费增长率=2.5，整数消费=5，深夜交易=3
分析：该用户明显不属于正常人群，多项高危信号同时触发
输出：{{"risk_score": 78, "reasoning": "用户明显异常，不属于90%正常还款人群。触发多条高危信号：负债压力0.92>0.8且分位极高、消费增长率2.5>2.0、整数消费5笔>=3且深夜交易3笔>=2，强烈违约信号"}}

示例4（中风险-需观察）：
输入：负债压力指数=0.65，消费增长率=1.6，整数消费=2，深夜交易=0
分析：该用户部分指标异常，但未达到高危程度
输出：{{"risk_score": 48, "reasoning": "用户部分指标偏离正常范围。负债压力0.65在0.6-0.8区间、消费增长率1.6在1.5-2.0区间触发中危信号，但无深夜交易，风险可控，给中等分数"}}

示例5（低风险-正常波动）：
输入：负债压力指数=0.42，消费增长率=0.9，整数消费=0，深夜交易=1
分析：该用户基本正常，仅1笔深夜交易可能是偶然
输出：{{"risk_score": 32, "reasoning": "用户整体正常。负债压力0.42略高但<0.6、消费稳定0.9，深夜交易仅1笔可能是偶然事件，不构成分险，给基准分"}}
"""


def build_client():
    if OpenAI is None:
        raise RuntimeError("openai 库未安装: pip install openai")
    if not API_KEY:
        raise RuntimeError("请填写 API_KEY")
    client_kwargs = {
        "api_key": API_KEY,
        "timeout": TIMEOUT,
        "max_retries": MAX_RETRIES,
    }
    if BASE_URL:
        client_kwargs["base_url"] = BASE_URL
    return OpenAI(**client_kwargs)

def get_ai_risk_score(feature_row):
    """
    将单行特征发送给 AI 并获取 0-100 的评分
    使用优化后的提示词，包含统计分布和决策规则
    """
    # 获取各项特征的分布位置标签
    amt_sum_label = get_percentile_label(feature_row['amt_sum'], 'amt_sum')
    balance_label = get_percentile_label(feature_row['balance'], 'balance')
    balance_stress_label = get_percentile_label(feature_row['balance_stress'], 'balance_stress')
    amt_growth_label = get_percentile_label(feature_row['amt_growth_1m_3m'], 'amt_growth_1m_3m')
    stability_label = get_percentile_label(feature_row['amt_stability_6m'], 'amt_stability_6m')

    # 获取违约/正常用户的基准值
    fraud_balance_stress = TRAIN_STATS.get('fraud_mean', {}).get('balance_stress', 0.5) if TRAIN_STATS else 0.5
    normal_balance_stress = TRAIN_STATS.get('normal_mean', {}).get('balance_stress', 0.3) if TRAIN_STATS else 0.3
    fraud_amt_growth = TRAIN_STATS.get('fraud_mean', {}).get('amt_growth_1m_3m', 1.5) if TRAIN_STATS else 1.5
    normal_amt_growth = TRAIN_STATS.get('normal_mean', {}).get('amt_growth_1m_3m', 1.0) if TRAIN_STATS else 1.0

    # 构建优化后的提示词
    prompt = RISK_ASSESSMENT_PROMPT.format(
        amt_sum=feature_row['amt_sum'],
        amt_sum_label=amt_sum_label,
        txn_cnt=feature_row['txn_cnt'],
        balance=feature_row['balance'],
        balance_label=balance_label,
        balance_stress=feature_row['balance_stress'],
        balance_stress_label=balance_stress_label,
        amt_growth_1m_3m=feature_row['amt_growth_1m_3m'],
        amt_growth_label=amt_growth_label,
        amt_stability_6m=feature_row['amt_stability_6m'],
        stability_label=stability_label,
        is_round_amt=feature_row['is_round_amt'],
        is_night=feature_row['is_night'],
        avg_amt_3m=feature_row['avg_amt_3m'],
        max_balance_6m=feature_row['max_balance_6m'],
        fraud_balance_stress=fraud_balance_stress,
        normal_balance_stress=normal_balance_stress,
        fraud_amt_growth=fraud_amt_growth,
        normal_amt_growth=normal_amt_growth,
    )

    client = build_client()
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=800,
        )
        content = json.loads(response.choices[0].message.content)
        score = float(content.get('risk_score', 50))
        # 确保分数在有效范围内
        return max(0, min(100, score))
    except Exception as e:
        print(f"请求失败: {e}")
        return 50.0  # 失败时给个中性分

# ---------------------------------------------------------
# 3. 计算训练集统计信息（给LLM提供分布上下文）
# ---------------------------------------------------------
print("计算训练集统计信息...")
compute_train_stats(X_train, y_train)
print("统计信息计算完成，开始 AI 风险评估...")

# ---------------------------------------------------------
# 4. 执行 AI 违约检测
# ---------------------------------------------------------
# 为了节省 Token 和时间，先取 OOT 集的前 50-100 条进行测试
test_samples = X_oot.head(200).copy()
true_labels = y_oot.head(200).tolist()

ai_scores = []
print("开始 AI 风险评估...")

for _, row in tqdm(test_samples.iterrows(), total=len(test_samples)):
    score = get_ai_risk_score(row)
    ai_scores.append(score)

# ---------------------------------------------------------
# 4. 性能评估与对比
# ---------------------------------------------------------
# 将 0-100 转换成 0-1 的概率分布
ai_probs = np.array(ai_scores) / 100.0

ai_auc = roc_auc_score(true_labels, ai_probs)

print("\n" + "="*30)
print(f"AI Baseline AUC: {ai_auc:.4f}")
print(f"XGBoost Baseline AUC (参考): 0.7128") # 你之前的分值
print("="*30)

# 输出部分预测对比
results_df = pd.DataFrame({
    'True_Label': true_labels,
    'AI_Score': ai_scores,
    'AI_Prob': ai_probs
})
print("\n前10条预测样本结果:")
print(results_df.head(10))