import pandas as pd
import numpy as np
import os

# 读取 Feather 文件
print("正在读取数据...")
df = pd.read_feather('sample_transaction.feather')
print(f"✓ 数据读取完成，形状: {df.shape}")

# 创建输出目录
os.makedirs('output', exist_ok=True)

# 1. 基本信息概览
print("\n" + "=" * 60)
print("📊 数据基本信息")
print("=" * 60)
print(f"数据形状: {df.shape}")
print(f"\n列名:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print(f"\n数据类型:")
print(df.dtypes.to_string())

print(f"\n数据统计摘要:")
print(df.describe().to_string())

print(f"\n前5行数据:")
print(df.head().to_string())

# 2. 检查缺失值
print("\n" + "=" * 60)
print("❓ 缺失值统计")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'缺失数量': missing, '缺失比例(%)': missing_pct})
print(missing_df.to_string())

# 3. 数值型列分析
print("\n" + "=" * 60)
print("🔢 数值列分析")
print("=" * 60)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"数值列: {numeric_cols}")
print(f"共 {len(numeric_cols)} 个数值列")

for col in numeric_cols:
    print(f"\n【{col}】")
    print(f"  均值: {df[col].mean():.2f}")
    print(f"  中位数: {df[col].median():.2f}")
    print(f"  标准差: {df[col].std():.2f}")
    print(f"  最小值: {df[col].min()}")
    print(f"  最大值: {df[col].max()}")
    print(f"  缺失值: {df[col].isnull().sum()}")

# 4. 分类/字符串列分析
print("\n" + "=" * 60)
print("📝 分类列分析")
print("=" * 60)
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print(f"分类列: {categorical_cols}")
print(f"共 {len(categorical_cols)} 个分类列")

for col in categorical_cols:
    print(f"\n【{col}】")
    print(f"  唯一值数量: {df[col].nunique()}")
    print(f"  缺失值: {df[col].isnull().sum()}")
    print(f"  前10个最常见值:")
    top_values = df[col].value_counts().head(10)
    for val, count in top_values.items():
        print(f"    - {val}: {count}")

# 5. 检查重复值
print("\n" + "=" * 60)
print("🔄 重复值检查")
print("=" * 60)
duplicate_count = df.duplicated().sum()
print(f"重复行数量: {duplicate_count}")
print(f"重复比例: {(duplicate_count / len(df)) * 100:.2f}%")

# 6. 相关性分析
if len(numeric_cols) > 1:
    print("\n" + "=" * 60)
    print("🔗 相关性矩阵")
    print("=" * 60)
    correlation = df[numeric_cols].corr()
    print(correlation.to_string())
    correlation.to_csv('output/correlation_matrix.csv')
    print(f"\n✓ 相关性矩阵已保存到: output/correlation_matrix.csv")

# 7. 保存详细分析报告
report_path = 'output/data_analysis_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("交易数据分析报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"数据形状: {df.shape}\n")
    f.write(f"行数: {df.shape[0]}\n")
    f.write(f"列数: {df.shape[1]}\n\n")
    f.write(f"列名: {list(df.columns)}\n\n")

    f.write("=" * 60 + "\n")
    f.write("数据类型\n")
    f.write("=" * 60 + "\n")
    f.write(df.dtypes.to_string() + "\n\n")

    f.write("=" * 60 + "\n")
    f.write("缺失值统计\n")
    f.write("=" * 60 + "\n")
    f.write(missing_df.to_string() + "\n\n")

    f.write("=" * 60 + "\n")
    f.write("数值列统计\n")
    f.write("=" * 60 + "\n")
    f.write(df[numeric_cols].describe().to_string() + "\n\n")

    if len(numeric_cols) > 1:
        f.write("=" * 60 + "\n")
        f.write("相关性矩阵\n")
        f.write("=" * 60 + "\n")
        f.write(correlation.to_string() + "\n")

print(f"\n{'='*60}")
print("✅ 分析完成！")
print(f"{'='*60}")
print(f"📄 报告已保存到: {report_path}")

print(f"\n💾 导出数据样本...")
df.head(1000).to_csv('output/data_sample.csv', index=False)
print(f"✓ 数据样本(1000行)已保存到: output/data_sample.csv")

print("\n所有任务完成！")
