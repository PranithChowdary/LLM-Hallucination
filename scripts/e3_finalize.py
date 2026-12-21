
import os
import pandas as pd
import matplotlib.pyplot as plt

# Create output directory
os.makedirs("results/E3", exist_ok=True)

# Load detector comparison data
df = pd.read_csv("results/tables/detector_comparison.csv")

# Keep B3, B4, B5 and B6
df = df[df["block"].isin(["B3", "B4", "B5", "B6"])].copy()

# Keep only the three primary domains
domains = ["dialogue", "qa", "summarization"]
df = df[df["subset"].isin(domains)].copy()

# Save detailed long-format results
df[["block", "detector", "subset", "n", "auroc"]].to_csv(
    "results/E3/e3_domain_auroc.csv", index=False
)

# Convert long format into wide format for visualization
pivot = df.pivot_table(
    index=["block", "detector"],
    columns="subset",
    values="auroc"
)

# Ensure consistent domain order
pivot = pivot.reindex(columns=domains)

# Save wide-format comparison
pivot.to_csv("results/E3/e3_domain_auroc_wide.csv")

# Create heatmap
fig, ax = plt.subplots(
    figsize=(10, max(8, len(pivot) * 0.4))
)

im = ax.imshow(
    pivot.values,
    aspect="auto",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(len(domains)))
ax.set_xticklabels(["Dialogue", "QA", "Summarization"])

labels = [f"{block} - {detector}" for block, detector in pivot.index]
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=8)

# Add AUROC values
for i in range(len(pivot)):
    for j in range(len(domains)):
        value = pivot.iloc[i, j]
        if pd.notna(value):
            ax.text(
                j, i, f"{value:.3f}",
                ha="center", va="center", fontsize=8
            )

ax.set_title("E3: Domain-wise AUROC Comparison (B3-B6)")
ax.set_xlabel("Task Domain")
ax.set_ylabel("Detector")

fig.colorbar(im, ax=ax, label="AUROC")
plt.tight_layout()

plt.savefig(
    "results/E3/e3_domain_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nE3 outputs generated successfully!")
print("Detailed CSV: results/E3/e3_domain_auroc.csv")
print("Wide CSV: results/E3/e3_domain_auroc_wide.csv")
print("Heatmap: results/E3/e3_domain_comparison.png")
print("Total detector rows:", len(df))
print("\nDomain-wise AUROC preview:")
print(pivot.round(3).to_string())
