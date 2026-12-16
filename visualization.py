
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set chart style and custom colors
sns.set_theme(style="whitegrid", palette="Set2")

# Load the Iris dataset
df = sns.load_dataset("iris")

print("First five rows:")
print(df.head())

print("\nDataset information:")
df.info()

# 1. Bar chart
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="species",
    y="petal_length",
    hue="species",
    legend=False,
    palette="Set2"
)
plt.title("Average Petal Length by Iris Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.tight_layout()
plt.savefig("bar_chart.png", dpi=300)
plt.show()

# 2. Scatter plot
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="sepal_length",
    y="petal_length",
    hue="species",
    palette="Set2",
    s=70
)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.tight_layout()
plt.savefig("scatter_plot.png", dpi=300)
plt.show()

# 3. Correlation heatmap
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Iris Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()

print("\nAll three visualizations completed!")
