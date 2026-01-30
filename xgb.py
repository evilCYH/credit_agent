import pandas as pd
pd.options.display.max_columns = None
pd.options.display.max_rows = None
pd.set_option('display.max_info_columns', 200)
import numpy as np
import os
import datetime

import xgboost as xgb
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------
# 1. 数据预处理
# ---------------------------------------------------------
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
# 5. XGBoost 模型训练
# ---------------------------------------------------------
# 处理样本不平衡：计算正负样本比
pos_weight = (len(y_train) - sum(y_train)) / (sum(y_train) + 1e-6)

model = xgb.XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=pos_weight,
    eval_metric='auc'
)

model.fit(X_train, y_train)

# ---------------------------------------------------------
# 6. 结果输出
# ---------------------------------------------------------
train_pred = model.predict_proba(X_train)[:, 1]
oot_pred = model.predict_proba(X_oot)[:, 1]

print(f"Train AUC: {roc_auc_score(y_train, train_pred):.4f}")
print(f"OOT AUC Score: {roc_auc_score(y_oot, oot_pred):.4f}")

# 输出最重要的前5个特征
importance = model.get_booster().get_score(importance_type='gain')
sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
print("\nTop 5 Important Features:")
for feat, score in sorted_importance[:5]:
    print(f"{feat}: {score:.2f}")