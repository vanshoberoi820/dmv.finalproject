import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import shapiro

sns.set_style("whitegrid")

# data set loading 
df = pd.read_csv(r"ecommerce_customer_behavior_dataset_v2.csv")

print(df.head())

# basic info

print("Rows, Columns :", df.shape)

df.info()

print(df.isnull().sum())
print(df.describe(include='all'))

# numerical columns

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

print("Numerical Columns:")
for col in numeric_cols:
   # print("-", col)


# summary

    summary = pd.DataFrame({
    "Mean": df[numeric_cols].mean(),
    "Median": df[numeric_cols].median(),
    "Mode": df[numeric_cols].mode().iloc[0],
    "Standard Deviation": df[numeric_cols].std()
})

# print(summary)


# Quartile Analysis
quartiles = df[numeric_cols].quantile([0.25,0.50,0.75])

print(quartiles)

# IQR Analysis
Q1 = df[numeric_cols].quantile(0.25)

Q3 = df[numeric_cols].quantile(0.75)

IQR = Q3-Q1

iqr_table = pd.DataFrame({
    "Q1":Q1,
    "Q3":Q3,
    "IQR":IQR
})

# print(iqr_table)

#Percentile Analysis
percentiles = [10,25,50,75,90]

for col in numeric_cols:

    print(f"\n{col}")

    print(np.percentile(df[col],percentiles))

    # Shapiro-Wilk Normality Test

    results=[]

for col in numeric_cols:

    sample=df[col].sample(min(5000,len(df)),random_state=42)

    stat,p=shapiro(sample)

    results.append([col,stat,p,
                   "Normal" if p>0.05 else "Not Normal"])

normality=pd.DataFrame(results,
                       columns=["Column",
                                "Statistic",
                                "P-value",
                                "Conclusion"])

# print(normality)

#Outlier Detection



outlier_summary=[]

for col in numeric_cols:

    Q1=df[col].quantile(.25)
    Q3=df[col].quantile(.75)

    IQR=Q3-Q1

    lower=Q1-1.5*IQR
    upper=Q3+1.5*IQR

    outliers=df[(df[col]<lower)|(df[col]>upper)]

    outlier_summary.append([col,len(outliers)])

outlier_df=pd.DataFrame(outlier_summary,
                        columns=["Column","No. of Outliers"])

# print(outlier_df)


# Boxplot Visualization

for col in numeric_cols:
    plt.figure(figsize=(7,3))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.savefig(f"{col}_box.png")
    plt.close()


# Histogram Visualization

for col in numeric_cols:
    plt.figure(figsize=(7,4))
    sns.histplot(df[col], kde=True)
    plt.title(f"Histogram of {col}")
    plt.savefig(f"{col}_hist.png")
    plt.close()



pearson_corr = df[numeric_cols].corr(method='pearson')


#Pearson Correlation


print("Pearson Correlation Matrix")
print(pearson_corr)

# Spearman Correlation
spearman_corr = df[numeric_cols].corr(method='spearman')

print("Spearman Correlation Matrix")

print(spearman_corr)

# Correlation Heatmap
plt.figure(figsize=(10,8))

sns.heatmap(
    pearson_corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Pearson Correlation Heatmap")
plt.show()

# Distribution Charts (KDE)
for col in numeric_cols:
    plt.figure(figsize=(7,4))
    sns.kdeplot(df[col], fill=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# Significant Correlations (> 0.5)
corr = pearson_corr

print("Significant Correlations:")

for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        value = corr.iloc[i, j]

        if abs(value) >= 0.5:
            print(f"{corr.columns[i]} <-> {corr.columns[j]} : {value:.2f}")


print(summary)
print(iqr_table)
print(outlier_df)
print(normality)




        