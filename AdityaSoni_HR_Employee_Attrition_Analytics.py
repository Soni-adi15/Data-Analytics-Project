# =============================================================================
# HR Employee Attrition Analytics
# Student    : Aditya Prajapati
# Project    : Exploratory Data Analysis (EDA) / Data Analytics
# Dataset    : WA_Fn-UseC_-HR-Employee-Attrition.csv
# Objective  : Analyze historical employee attrition patterns and identify
#              factors associated with attrition.
#              THIS IS NOT A MACHINE LEARNING / PREDICTION PROJECT.
# =============================================================================

# -----------------------------------------------------------------------------
# SECTION 1 — IMPORT LIBRARIES
# -----------------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Non-interactive backend for plain-script execution; Jupyter overrides this.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Charts folder (plain-script mode only)
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# SECTION 2 — GLOBAL STYLING
# -----------------------------------------------------------------------------

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
})

PALETTE = {"Yes": "#E74C3C", "No": "#3498DB"}
C_YES   = "#E74C3C"   # red  — attrition
C_NO    = "#3498DB"   # blue — retention

# -----------------------------------------------------------------------------
# SECTION 3 — HELPER FUNCTIONS
# -----------------------------------------------------------------------------

def require_col(df, col):
    """Raise a clear KeyError if a column is missing."""
    if col not in df.columns:
        raise KeyError(
            f"Column '{col}' not found in dataset. "
            f"Available: {list(df.columns)}"
        )


def attrition_summary(df, group_col):
    """
    Return a tidy summary table:
        group_col | Total | Attrition Count | Retention Count | Attrition Rate (%)
    Sorted by Attrition Rate descending.
    Groups with zero employees are excluded to avoid division-by-zero.
    """
    require_col(df, group_col)
    require_col(df, "Attrition")
    grp = (df.groupby(group_col)["Attrition"]
             .value_counts()
             .unstack(fill_value=0))
    if "Yes" not in grp.columns:
        grp["Yes"] = 0
    if "No" not in grp.columns:
        grp["No"]  = 0
    grp["Total"] = grp["Yes"] + grp["No"]
    # Guard: skip rows with zero total (empty bins)
    grp = grp[grp["Total"] > 0].copy()
    grp["Attrition Rate (%)"] = (grp["Yes"] / grp["Total"] * 100).round(2)
    grp = grp.rename(columns={"Yes": "Attrition Count", "No": "Retention Count"})
    grp = grp[["Total", "Attrition Count", "Retention Count", "Attrition Rate (%)"]]
    return grp.sort_values("Attrition Rate (%)", ascending=False).reset_index()


def note_small_group(df_summary, col, threshold=50):
    """Print an advisory note for groups with fewer than threshold employees."""
    small = df_summary[df_summary["Total"] < threshold]
    if not small.empty:
        for _, row in small.iterrows():
            print(f"  [Note] '{row[col]}' has only {int(row['Total'])} employees — "
                  f"rate ({row['Attrition Rate (%)']:.1f}%) should be interpreted cautiously.")


_chart_n = [0]

def savefig(fig, name=None):
    """
    Script mode  → save PNG to CHARTS_DIR.
    Jupyter mode → plt.show() inline.
    """
    plt.tight_layout()
    _chart_n[0] += 1
    if "ipykernel" not in sys.modules:
        fname = name if name else f"chart_{_chart_n[0]:02d}.png"
        path  = os.path.join(CHARTS_DIR, os.path.basename(fname))
        fig.savefig(path, bbox_inches="tight", dpi=120)
        print(f"  [Chart saved] {path}")
    else:
        plt.show()
    plt.close(fig)


def bar_labels(ax, values, fmt="{:.1f}%", offset=0.3, fontsize=9):
    """Add value labels above each bar patch."""
    for bar, val in zip(ax.patches, values):
        if pd.notna(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                fmt.format(val),
                ha="center", va="bottom", fontsize=fontsize,
            )


# -----------------------------------------------------------------------------
# SECTION 4 — LOAD DATASET
# -----------------------------------------------------------------------------

DATASET_FILE = "WA_Fn-UseC_-HR-Employee-Attrition.csv"

if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(
        f"Dataset '{DATASET_FILE}' not found. "
        "Place it in the same directory as this script/notebook."
    )

df_raw = pd.read_csv(DATASET_FILE)

if df_raw.empty:
    raise ValueError("Dataset is empty — please verify the CSV file.")

print(f"Dataset loaded: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")

# Work on a copy; never modify the original
df = df_raw.copy()

# -----------------------------------------------------------------------------
# SECTION 5 — DATASET OVERVIEW
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 5: DATASET OVERVIEW")
print("=" * 70)

print(f"\nShape  : {df.shape[0]} rows  x  {df.shape[1]} columns")
print(f"\nColumns ({df.shape[1]}):")
for i, c in enumerate(df.columns, 1):
    print(f"  {i:>2}. {c}")

print("\nSample rows (first 3):")
# Transpose so columns → rows, easier to read in a terminal
print(df.head(3).T.to_string())

print("\nColumn data types:")
dtype_df = pd.DataFrame({
    "Column": df.dtypes.index,
    "DType":  df.dtypes.values
})
print(dtype_df.to_string(index=False))

# -----------------------------------------------------------------------------
# SECTION 6 — DATA QUALITY CHECK
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 6: DATA QUALITY CHECK")
print("=" * 70)

# 6a. Missing values
print("\n--- Missing Values ---")
miss = df.isnull().sum()
miss_pct = (miss / len(df) * 100).round(2)
miss_df = pd.DataFrame({"Missing Count": miss, "Missing %": miss_pct})
miss_issues = miss_df[miss_df["Missing Count"] > 0]
if miss_issues.empty:
    print("[OK] No missing values found in any column.")
else:
    print("[WARN] Missing values detected:")
    print(miss_issues.to_string())

# 6b. Duplicate rows
print("\n--- Duplicate Rows ---")
dup_n = df.duplicated().sum()
if dup_n == 0:
    print("[OK] No duplicate rows found.")
else:
    print(f"[WARN] {dup_n} duplicate row(s) found — removing...")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Shape after deduplication: {df.shape}")

# 6c. Constant / zero-variance columns (carry no analytical value)
print("\n--- Constant Columns ---")
const_cols = [c for c in df.columns if df[c].nunique() == 1]
if const_cols:
    print(f"  Constant columns dropped: {const_cols}")
    df = df.drop(columns=const_cols)
    print(f"  Shape after dropping constants: {df.shape}")
else:
    print("[OK] No constant columns found.")

# 6d. Categorical value inventory
print("\n--- Categorical Columns ---")
cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
for c in cat_cols:
    vals = sorted(df[c].dropna().unique().tolist())
    print(f"  {c:30s}  {df[c].nunique()} unique: {vals}")

# 6e. Verification checkpoint
print("\n--- Verification Checkpoint ---")
print(f"  Rows           : {len(df)}")
print(f"  Columns        : {len(df.columns)}")
print(f"  Attrition Yes  : {(df['Attrition'] == 'Yes').sum()}")
print(f"  Attrition No   : {(df['Attrition'] == 'No').sum()}")
print(f"  Missing values : {df.isnull().sum().sum()}")
print(f"  Duplicates     : {df.duplicated().sum()}")

# -----------------------------------------------------------------------------
# SECTION 7 — DESCRIPTIVE STATISTICS
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 7: DESCRIPTIVE STATISTICS (NUMERICAL COLUMNS)")
print("=" * 70)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
stats_df = df[num_cols].describe().round(2).T
stats_df.index.name = "Column"
print(stats_df.to_string())

# -----------------------------------------------------------------------------
# SECTION 8 — DATA PREPARATION
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 8: DATA PREPARATION")
print("=" * 70)

# Ensure Attrition is clean string
df["Attrition"] = df["Attrition"].astype(str).str.strip()
assert set(df["Attrition"].unique()).issubset({"Yes", "No"}), \
    "Unexpected values in Attrition column."

# Binary flag for correlation analysis
df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)

# Age groups
age_bins   = [17, 25, 35, 45, 55, 100]
age_labels = ["18-25", "26-35", "36-45", "46-55", "56+"]
df["AgeGroup"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels)

# Monthly income groups
income_bins   = [0, 2000, 4000, 6000, 10000, 20000]
income_labels = ["<=2K", "2K-4K", "4K-6K", "6K-10K", ">10K"]
df["IncomeGroup"] = pd.cut(df["MonthlyIncome"],
                            bins=income_bins, labels=income_labels)

# Tenure groups (YearsAtCompany)
tenure_bins   = [-1, 2, 5, 10, 20, 50]
tenure_labels = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "20+ yrs"]
df["TenureGroup"] = pd.cut(df["YearsAtCompany"],
                            bins=tenure_bins, labels=tenure_labels)

# Distance from home groups
dist_bins   = [0, 5, 10, 20, 30]
dist_labels = ["1-5 km", "6-10 km", "11-20 km", "21+ km"]
df["DistanceGroup"] = pd.cut(df["DistanceFromHome"],
                              bins=dist_bins, labels=dist_labels)

# Satisfaction / WLB readable labels (used for charts)
sat_map  = {1: "1-Low", 2: "2-Medium", 3: "3-High", 4: "4-Very High"}
wlb_map  = {1: "1-Bad", 2: "2-Good",   3: "3-Better", 4: "4-Best"}
df["JobSat_Label"] = df["JobSatisfaction"].map(sat_map)
df["EnvSat_Label"] = df["EnvironmentSatisfaction"].map(sat_map)
df["WLB_Label"]    = df["WorkLifeBalance"].map(wlb_map)

print(f"[OK] Derived columns created. Working dataset shape: {df.shape}")

# Constant order lists used in multiple sections
sat_order = ["1-Low", "2-Medium", "3-High", "4-Very High"]
wlb_order = ["1-Bad", "2-Good",  "3-Better", "4-Best"]

# -----------------------------------------------------------------------------
# SECTION 9 — OVERALL ATTRITION DISTRIBUTION
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 9: OVERALL ATTRITION DISTRIBUTION")
print("=" * 70)

total_emp   = len(df)
attr_yes    = (df["Attrition"] == "Yes").sum()
attr_no     = (df["Attrition"] == "No").sum()
attr_rate   = attr_yes / total_emp * 100
retain_rate = 100.0 - attr_rate

print(f"\n  Total Employees  : {total_emp}")
print(f"  Left (Yes)       : {attr_yes}  ({attr_rate:.2f}%)")
print(f"  Stayed (No)      : {attr_no}  ({retain_rate:.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Overall Employee Attrition Distribution")

counts = df["Attrition"].value_counts()
bars = axes[0].bar(
    counts.index, counts.values,
    color=[PALETTE.get(k, "#888") for k in counts.index],
    edgecolor="white", width=0.5,
)
axes[0].set_title("Attrition Count")
axes[0].set_xlabel("Attrition Status")
axes[0].set_ylabel("Number of Employees")
for bar, val in zip(bars, counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2, bar.get_height() + 12,
        str(val), ha="center", va="bottom", fontsize=11, fontweight="bold",
    )

pie_labels = [f"{k}\n{v/total_emp*100:.1f}%" for k, v in counts.items()]
axes[1].pie(
    counts.values,
    labels=pie_labels,
    colors=[PALETTE.get(k, "#888") for k in counts.index],
    startangle=90,
    explode=[0.05, 0],
    wedgeprops=dict(edgecolor="white", linewidth=2),
)
axes[1].set_title("Attrition Percentage")

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 10 — ATTRITION BY DEPARTMENT
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 10: ATTRITION BY DEPARTMENT")
print("=" * 70)

dept_summary = attrition_summary(df, "Department")
print(dept_summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Attrition by Department")

dept_pivot = (df.groupby(["Department", "Attrition"])
                .size().unstack(fill_value=0))
dept_pivot[["No", "Yes"]].plot(
    kind="bar", stacked=True,
    color=[C_NO, C_YES], ax=axes[0], edgecolor="white",
)
axes[0].set_title("Employee Count by Department")
axes[0].set_xlabel("Department")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=15)
axes[0].legend(title="Attrition")

rate_dept = dept_summary.set_index("Department")["Attrition Rate (%)"]
bars = axes[1].bar(
    rate_dept.index, rate_dept.values,
    color=C_YES, edgecolor="white", width=0.5,
)
axes[1].set_title("Attrition Rate (%) by Department")
axes[1].set_xlabel("Department")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].tick_params(axis="x", rotation=15)
bar_labels(axes[1], rate_dept.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 11 — ATTRITION BY JOB ROLE
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 11: ATTRITION BY JOB ROLE")
print("=" * 70)

role_summary = attrition_summary(df, "JobRole")
print(role_summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Attrition by Job Role")

role_pivot = (df.groupby(["JobRole", "Attrition"])
                .size().unstack(fill_value=0))
role_pivot[["No", "Yes"]].plot(
    kind="bar", stacked=True,
    color=[C_NO, C_YES], ax=axes[0], edgecolor="white",
)
axes[0].set_title("Employee Count by Job Role")
axes[0].set_xlabel("Job Role")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=40)
axes[0].legend(title="Attrition")

rate_role = (role_summary.set_index("JobRole")["Attrition Rate (%)"]
                         .sort_values(ascending=True))
axes[1].barh(rate_role.index, rate_role.values, color=C_YES, edgecolor="white")
axes[1].set_title("Attrition Rate (%) by Job Role")
axes[1].set_xlabel("Attrition Rate (%)")
axes[1].set_ylabel("Job Role")
for i, val in enumerate(rate_role.values):
    axes[1].text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=9)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 12 — ATTRITION BY GENDER
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 12: ATTRITION BY GENDER")
print("=" * 70)

gender_summary = attrition_summary(df, "Gender")
print(gender_summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Attrition by Gender")

gender_pivot = (df.groupby(["Gender", "Attrition"])
                  .size().unstack(fill_value=0))
gender_pivot[["No", "Yes"]].plot(
    kind="bar", color=[C_NO, C_YES],
    ax=axes[0], edgecolor="white", width=0.5,
)
axes[0].set_title("Employee Count by Gender")
axes[0].set_xlabel("Gender")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Attrition")

rate_g = gender_summary.set_index("Gender")["Attrition Rate (%)"]
bars = axes[1].bar(
    rate_g.index, rate_g.values,
    color=["#E91E8C", "#1E90E9"], edgecolor="white", width=0.4,
)
axes[1].set_title("Attrition Rate (%) by Gender")
axes[1].set_xlabel("Gender")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].tick_params(axis="x", rotation=0)
bar_labels(axes[1], rate_g.values, offset=0.2)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 13 — ATTRITION BY AGE GROUP
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 13: ATTRITION BY AGE GROUP")
print("=" * 70)

age_summary = attrition_summary(df, "AgeGroup")
print(age_summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Attrition by Age Group")

age_pivot = (df.groupby(["AgeGroup", "Attrition"])
               .size().unstack(fill_value=0)).reindex(age_labels)
age_pivot[["No", "Yes"]].plot(
    kind="bar", stacked=True,
    color=[C_NO, C_YES], ax=axes[0], edgecolor="white",
)
axes[0].set_title("Employee Count by Age Group")
axes[0].set_xlabel("Age Group")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Attrition")

rate_age = (age_summary.set_index("AgeGroup")["Attrition Rate (%)"]
                       .reindex(age_labels))
bars = axes[1].bar(
    rate_age.index, rate_age.values,
    color=C_YES, edgecolor="white", width=0.5,
)
axes[1].set_title("Attrition Rate (%) by Age Group")
axes[1].set_xlabel("Age Group")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].tick_params(axis="x", rotation=0)
bar_labels(axes[1], rate_age.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 14 — ATTRITION BY OVERTIME
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 14: ATTRITION BY OVERTIME")
print("=" * 70)
print("Note: OverTime is one of the strongest observed associations with attrition.")

ot_summary = attrition_summary(df, "OverTime")
print(ot_summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Attrition by OverTime Status")

ot_pivot = (df.groupby(["OverTime", "Attrition"])
              .size().unstack(fill_value=0))
ot_pivot[["No", "Yes"]].plot(
    kind="bar", color=[C_NO, C_YES],
    ax=axes[0], edgecolor="white", width=0.5,
)
axes[0].set_title("Employee Count by OverTime")
axes[0].set_xlabel("OverTime Status")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Attrition")

rate_ot = ot_summary.set_index("OverTime")["Attrition Rate (%)"]
bar_colors = [C_YES if v > 20 else C_NO for v in rate_ot.values]
bars = axes[1].bar(
    rate_ot.index, rate_ot.values,
    color=bar_colors, edgecolor="white", width=0.4,
)
axes[1].set_title("Attrition Rate (%) by OverTime Status")
axes[1].set_xlabel("OverTime Status")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].tick_params(axis="x", rotation=0)
for bar, val in zip(bars, rate_ot.values):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
        f"{val:.1f}%", ha="center", va="bottom",
        fontsize=12, fontweight="bold",
    )

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 15 — ATTRITION BY BUSINESS TRAVEL
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 15: ATTRITION BY BUSINESS TRAVEL")
print("=" * 70)

travel_summary = attrition_summary(df, "BusinessTravel")
print(travel_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Business Travel Frequency")

rate_t = travel_summary.set_index("BusinessTravel")["Attrition Rate (%)"]
bars = ax.bar(rate_t.index, rate_t.values, color=C_YES, edgecolor="white", width=0.5)
ax.set_title("Attrition Rate by Travel Frequency")
ax.set_xlabel("Business Travel Category")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_t.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 16 — ATTRITION BY JOB SATISFACTION
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 16: ATTRITION BY JOB SATISFACTION")
print("=" * 70)

jsat_summary = attrition_summary(df, "JobSat_Label")
print(jsat_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Job Satisfaction Level")

rate_js = (jsat_summary.set_index("JobSat_Label")["Attrition Rate (%)"]
                       .reindex([o for o in sat_order if o in jsat_summary["JobSat_Label"].values]))
bars = ax.bar(rate_js.index, rate_js.values, color=C_YES, edgecolor="white", width=0.5)
ax.set_title("Attrition Rate by Job Satisfaction Level (1=Low, 4=Very High)")
ax.set_xlabel("Job Satisfaction Level")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_js.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 17 — ATTRITION BY ENVIRONMENT SATISFACTION
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 17: ATTRITION BY ENVIRONMENT SATISFACTION")
print("=" * 70)

envsat_summary = attrition_summary(df, "EnvSat_Label")
print(envsat_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Environment Satisfaction Level")

rate_env = (envsat_summary.set_index("EnvSat_Label")["Attrition Rate (%)"]
                          .reindex([o for o in sat_order if o in envsat_summary["EnvSat_Label"].values]))
bars = ax.bar(rate_env.index, rate_env.values, color="#8E44AD", edgecolor="white", width=0.5)
ax.set_title("Attrition Rate by Environment Satisfaction (1=Low, 4=Very High)")
ax.set_xlabel("Environment Satisfaction Level")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_env.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 18 — ATTRITION BY WORK-LIFE BALANCE
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 18: ATTRITION BY WORK-LIFE BALANCE")
print("=" * 70)

wlb_summary = attrition_summary(df, "WLB_Label")
print(wlb_summary.to_string(index=False))
note_small_group(wlb_summary, "WLB_Label")

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Work-Life Balance Rating")

rate_wlb = (wlb_summary.set_index("WLB_Label")["Attrition Rate (%)"]
                       .reindex([o for o in wlb_order if o in wlb_summary["WLB_Label"].values]))
bars = ax.bar(rate_wlb.index, rate_wlb.values, color="#27AE60", edgecolor="white", width=0.5)
ax.set_title("Attrition Rate by Work-Life Balance (1=Bad, 4=Best)")
ax.set_xlabel("Work-Life Balance Rating")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_wlb.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 19 — ATTRITION BY MONTHLY INCOME
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 19: ATTRITION BY MONTHLY INCOME")
print("=" * 70)

income_summary = attrition_summary(df, "IncomeGroup")
print(income_summary.to_string(index=False))
note_small_group(income_summary, "IncomeGroup")

# Mean income comparison
mean_income = df.groupby("Attrition")["MonthlyIncome"].mean().round(0)
print("\nMean Monthly Income by Attrition Status:")
print(mean_income.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Attrition by Monthly Income")

sns.boxplot(
    data=df, x="Attrition", y="MonthlyIncome",
    hue="Attrition", palette=PALETTE, legend=False, ax=axes[0],
)
axes[0].set_title("Monthly Income Distribution by Attrition Status")
axes[0].set_xlabel("Attrition Status")
axes[0].set_ylabel("Monthly Income ($)")

rate_inc = (income_summary.set_index("IncomeGroup")["Attrition Rate (%)"]
                          .reindex([l for l in income_labels if l in income_summary["IncomeGroup"].values]))
bars = axes[1].bar(
    rate_inc.index, rate_inc.values,
    color=C_YES, edgecolor="white", width=0.5,
)
axes[1].set_title("Attrition Rate (%) by Monthly Income Group")
axes[1].set_xlabel("Monthly Income Group")
axes[1].set_ylabel("Attrition Rate (%)")
bar_labels(axes[1], rate_inc.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 20 — ATTRITION BY TENURE
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 20: ATTRITION BY TENURE (YEARS AT COMPANY)")
print("=" * 70)

tenure_summary = attrition_summary(df, "TenureGroup")
print(tenure_summary.to_string(index=False))

print("\nMean tenure-related values by Attrition status:")
tenure_cols = ["YearsAtCompany", "YearsInCurrentRole",
               "YearsSinceLastPromotion", "YearsWithCurrManager"]
tenure_means = df.groupby("Attrition")[tenure_cols].mean().round(2)
print(tenure_means.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Attrition by Tenure (Years at Company)")

tenure_pivot = (df.groupby(["TenureGroup", "Attrition"])
                  .size().unstack(fill_value=0)).reindex(tenure_labels)
tenure_pivot[["No", "Yes"]].plot(
    kind="bar", stacked=True,
    color=[C_NO, C_YES], ax=axes[0], edgecolor="white",
)
axes[0].set_title("Employee Count by Tenure Group")
axes[0].set_xlabel("Years at Company (Grouped)")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=15)
axes[0].legend(title="Attrition")

rate_ten = (tenure_summary.set_index("TenureGroup")["Attrition Rate (%)"]
                          .reindex([l for l in tenure_labels if l in tenure_summary["TenureGroup"].values]))
bars = axes[1].bar(
    rate_ten.index, rate_ten.values,
    color=C_YES, edgecolor="white", width=0.5,
)
axes[1].set_title("Attrition Rate (%) by Tenure Group")
axes[1].set_xlabel("Years at Company (Grouped)")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].tick_params(axis="x", rotation=15)
bar_labels(axes[1], rate_ten.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 21 — ATTRITION BY JOB LEVEL
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 21: ATTRITION BY JOB LEVEL")
print("=" * 70)

level_summary = attrition_summary(df, "JobLevel")
print(level_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Job Level")

rate_lv = (level_summary.set_index("JobLevel")["Attrition Rate (%)"]
                        .sort_index())
bars = ax.bar(
    rate_lv.index.astype(str), rate_lv.values,
    color=C_YES, edgecolor="white", width=0.5,
)
ax.set_title("Attrition Rate by Job Level (1 = Entry,  5 = Senior Executive)")
ax.set_xlabel("Job Level")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_lv.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 22 — ATTRITION BY MARITAL STATUS
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 22: ATTRITION BY MARITAL STATUS")
print("=" * 70)

marital_summary = attrition_summary(df, "MaritalStatus")
print(marital_summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Attrition by Marital Status")

marital_pivot = (df.groupby(["MaritalStatus", "Attrition"])
                   .size().unstack(fill_value=0))
marital_pivot[["No", "Yes"]].plot(
    kind="bar", color=[C_NO, C_YES],
    ax=axes[0], edgecolor="white", width=0.5,
)
axes[0].set_title("Employee Count by Marital Status")
axes[0].set_xlabel("Marital Status")
axes[0].set_ylabel("Number of Employees")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Attrition")

rate_ms = marital_summary.set_index("MaritalStatus")["Attrition Rate (%)"]
bars = axes[1].bar(
    rate_ms.index, rate_ms.values,
    color="#F39C12", edgecolor="white", width=0.5,
)
axes[1].set_title("Attrition Rate (%) by Marital Status")
axes[1].set_xlabel("Marital Status")
axes[1].set_ylabel("Attrition Rate (%)")
axes[1].tick_params(axis="x", rotation=0)
bar_labels(axes[1], rate_ms.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 23 — ATTRITION BY DISTANCE FROM HOME
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 23: ATTRITION BY DISTANCE FROM HOME")
print("=" * 70)

dist_summary = attrition_summary(df, "DistanceGroup")
print(dist_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Distance from Home")

rate_d = (dist_summary.set_index("DistanceGroup")["Attrition Rate (%)"]
                      .reindex([l for l in dist_labels if l in dist_summary["DistanceGroup"].values]))
bars = ax.bar(rate_d.index, rate_d.values, color="#16A085", edgecolor="white", width=0.5)
ax.set_title("Attrition Rate by Commute Distance Group")
ax.set_xlabel("Distance from Home")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_d.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 24 — ATTRITION BY STOCK OPTION LEVEL
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 24: ATTRITION BY STOCK OPTION LEVEL")
print("=" * 70)

stock_summary = attrition_summary(df, "StockOptionLevel")
print(stock_summary.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle("Attrition Rate (%) by Stock Option Level")

rate_so = (stock_summary.set_index("StockOptionLevel")["Attrition Rate (%)"]
                        .sort_index())
bars = ax.bar(
    rate_so.index.astype(str), rate_so.values,
    color="#8E44AD", edgecolor="white", width=0.5,
)
ax.set_title("Attrition Rate by Stock Option Level (0 = None,  3 = High)")
ax.set_xlabel("Stock Option Level")
ax.set_ylabel("Attrition Rate (%)")
bar_labels(ax, rate_so.values)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 25 — CORRELATION ANALYSIS
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 25: CORRELATION ANALYSIS (NUMERICAL VARIABLES)")
print("=" * 70)

corr_cols = [
    "Age", "MonthlyIncome", "DistanceFromHome", "JobLevel",
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager", "NumCompaniesWorked", "TotalWorkingYears",
    "StockOptionLevel", "Attrition_Flag",
]
corr_cols = [c for c in corr_cols if c in df.columns]
corr_matrix = df[corr_cols].corr()

print("Top 10 numerical correlations with Attrition (absolute value):")
corr_attr = (corr_matrix["Attrition_Flag"]
             .drop("Attrition_Flag")
             .abs()
             .sort_values(ascending=False))
print(corr_attr.head(10).round(3).to_string())
print("\nNote: These are Pearson correlations — not measures of causation.")

fig, ax = plt.subplots(figsize=(13, 10))
fig.suptitle("Correlation Heatmap — Numerical Variables (Pearson)")

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0, ax=ax,
    linewidths=0.5, annot_kws={"size": 8},
)
ax.set_title("Lower-triangle Pearson Correlation Matrix\n"
             "(Attrition_Flag: 1=Left, 0=Stayed)")
ax.tick_params(axis="x", rotation=45)
ax.tick_params(axis="y", rotation=0)

savefig(fig)

# -----------------------------------------------------------------------------
# SECTION 26 — MULTIVARIATE ANALYSIS
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 26: MULTIVARIATE ANALYSIS")
print("=" * 70)

# 26a. Department × OverTime
print("\nObserved Attrition Rate (%) — Department x OverTime:")
ot_dept = (df.groupby(["Department", "OverTime"])["Attrition_Flag"]
             .mean().mul(100).round(2).unstack())
print(ot_dept.to_string())

fig, ax = plt.subplots(figsize=(12, 5))
fig.suptitle("Attrition Rate (%) by Department and OverTime Status")
ot_dept.plot(kind="bar", ax=ax, color=[C_NO, C_YES], edgecolor="white", width=0.6)
ax.set_title("Attrition Rate by Department  x  OverTime Status")
ax.set_xlabel("Department")
ax.set_ylabel("Attrition Rate (%)")
ax.tick_params(axis="x", rotation=15)
ax.legend(title="OverTime")
savefig(fig)

# 26b. Age vs Monthly Income scatter
fig, ax = plt.subplots(figsize=(12, 6))
fig.suptitle("Age vs Monthly Income — Colored by Attrition Status")
for status, grp in df.groupby("Attrition"):
    ax.scatter(
        grp["Age"], grp["MonthlyIncome"],
        c=PALETTE[status], label=f"Attrition = {status}",
        alpha=0.45, s=18,
    )
ax.set_title("Age vs Monthly Income by Attrition Status")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Monthly Income ($)")
ax.legend(title="Attrition Status")
savefig(fig)

# 26c. Job Satisfaction × OverTime table
print("\nObserved Attrition Rate (%) — JobSatisfaction x OverTime:")
jsat_ot = (df.groupby(["JobSatisfaction", "OverTime"])["Attrition_Flag"]
             .mean().mul(100).round(2).unstack())
print(jsat_ot.to_string())

# -----------------------------------------------------------------------------
# SECTION 27 — KEY FINDINGS SUMMARY
# -----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("SECTION 27: KEY FINDINGS SUMMARY")
print("=" * 70)

overall_rate = df["Attrition_Flag"].mean() * 100
ot_rates     = ot_summary.set_index("OverTime")["Attrition Rate (%)"]
top_dept     = dept_summary.iloc[0]
top_role     = role_summary.iloc[0]
top_age      = age_summary.sort_values("Attrition Rate (%)", ascending=False).iloc[0]
top_marital  = marital_summary.iloc[0]
top_income   = income_summary.iloc[0]

print(f"""
All figures below are calculated directly from the dataset.
All patterns are observational; no causal relationships are claimed.

  Overall attrition rate : {overall_rate:.2f}%  ({attr_yes} of {total_emp} employees)

  Department (highest)   : {top_dept['Department']}  ({top_dept['Attrition Rate (%)']:.1f}%)
  Job Role   (highest)   : {top_role['JobRole']}  ({top_role['Attrition Rate (%)']:.1f}%)
  Age Group  (highest)   : {top_age['AgeGroup']}  ({top_age['Attrition Rate (%)']:.1f}%)
  Marital    (highest)   : {top_marital['MaritalStatus']}  ({top_marital['Attrition Rate (%)']:.1f}%)

  OverTime = Yes          : {ot_rates.get('Yes', 0):.1f}%
  OverTime = No           : {ot_rates.get('No', 0):.1f}%
  (Difference            :  {ot_rates.get('Yes', 0) - ot_rates.get('No', 0):.1f} percentage points)

  Income group (highest) : {top_income['IncomeGroup']}  ({top_income['Attrition Rate (%)']:.1f}%)
    Note: This group has only {int(top_income['Total'])} employees — rate is indicative only.

  Job Satisfaction 1-Low : {jsat_summary.set_index('JobSat_Label').loc['1-Low','Attrition Rate (%)'] if '1-Low' in jsat_summary['JobSat_Label'].values else 'N/A'}%
  Environment Sat. 1-Low : {envsat_summary.set_index('EnvSat_Label').loc['1-Low','Attrition Rate (%)'] if '1-Low' in envsat_summary['EnvSat_Label'].values else 'N/A'}%
  Work-Life Bal.  1-Bad  : {wlb_summary.set_index('WLB_Label').loc['1-Bad','Attrition Rate (%)'] if '1-Bad' in wlb_summary['WLB_Label'].values else 'N/A'}%
  0–2 yrs tenure          : {tenure_summary.set_index('TenureGroup').loc['0-2 yrs','Attrition Rate (%)'] if '0-2 yrs' in tenure_summary['TenureGroup'].values else 'N/A'}%
  Stock Option Lvl 0      : {stock_summary.set_index('StockOptionLevel').loc[0,'Attrition Rate (%)'] if 0 in stock_summary['StockOptionLevel'].values else 'N/A'}%
""")

# -----------------------------------------------------------------------------
# SECTION 28 — HR OBSERVATIONS AND POSSIBLE ACTIONS
# -----------------------------------------------------------------------------

print("=" * 70)
print("SECTION 28: HR OBSERVATIONS AND POSSIBLE ACTIONS")
print("=" * 70)
print("""
IMPORTANT DISCLAIMER
The following observations and possible actions are derived solely from
patterns observed in this dataset. This analysis is associational, not
causal. Each observation warrants further qualitative investigation
before any HR intervention is designed or implemented.

OBSERVATION 1 — OVERTIME
  Employees working overtime show a notably higher observed attrition rate
  than those who do not. HR may consider investigating workload distribution,
  staffing levels, and overtime policies in affected teams.

OBSERVATION 2 — EARLY TENURE
  Employees in their first two years show the highest attrition rate among
  tenure groups. This may suggest a need to examine onboarding quality,
  early career development opportunities, and role clarity for new hires.

OBSERVATION 3 — INCOME LEVELS
  Lower income groups show higher observed attrition rates. HR may consider
  reviewing salary competitiveness for entry and junior roles, keeping in mind
  that income is correlated with other factors (job level, seniority) and
  cannot be treated in isolation.

OBSERVATION 4 — JOB SATISFACTION
  Lower job satisfaction scores are associated with higher attrition rates.
  Regular employee surveys and action planning for low-satisfaction teams
  may help HR identify issues earlier.

OBSERVATION 5 — WORKPLACE ENVIRONMENT
  Lower environment satisfaction is associated with higher attrition.
  HR may consider investigating physical workspace, team dynamics, and
  management relationships in teams with low environment satisfaction scores.

OBSERVATION 6 — SALES DEPARTMENT AND ROLE
  The Sales department and Sales Representative role show the highest
  observed attrition rates. HR may consider a focused review of Sales-
  specific factors such as quota structure, career paths, and manager support.

OBSERVATION 7 — STOCK OPTIONS
  Employees without stock options show higher attrition rates than those
  with any level of equity. HR may wish to investigate whether expanding
  equity access aligns with retention goals and business strategy.

OBSERVATION 8 — SINGLE EMPLOYEES
  Single employees show higher observed attrition rates. HR may consider
  whether workplace social programs or benefits are inclusive of all
  employee life situations.

IMPORTANT: All of the above are suggested areas for further investigation.
They are not proven causes of attrition and should not be acted upon
without additional qualitative research and organisational context.
""")

# -----------------------------------------------------------------------------
# SECTION 29 — FINAL CONCLUSION
# -----------------------------------------------------------------------------

print("=" * 70)
print("SECTION 29: FINAL CONCLUSION")
print("=" * 70)
print(f"""
This analysis of the IBM HR Analytics Employee Attrition dataset
({total_emp} employees, 35 attributes) identifies several observable
patterns associated with employee attrition.

DATASET VERIFICATION:
  - Total rows         : {len(df)}
  - Original columns   : {len(df_raw.columns)}
  - Missing values     : {df.isnull().sum().sum()}
  - Duplicate rows     : {df_raw.duplicated().sum()}
  - Overall attrition  : {attr_yes} employees / {overall_rate:.2f}%

KEY PATTERNS OBSERVED (all are associations, not causes):
  - OverTime shows the strongest single association with attrition
  - Entry-level employees (Job Level 1) and new hires (0-2 yrs) show
    the highest attrition rates in their respective categories
  - Lower income, job satisfaction, environment satisfaction, and
    work-life balance are each associated with higher attrition rates
  - The Sales department and Sales Representative role show the
    highest departmental and role-level attrition rates
  - Single employees and those without stock options show higher rates

LIMITATIONS:
  - Observational data only; causation cannot be established
  - Cross-sectional snapshot; trends over time cannot be assessed
  - No adjustment for confounders or correlations between variables
  - Findings may not generalise to other organisations or industries

This project demonstrates a complete, reproducible EDA workflow
for HR analytics that can support evidence-based HR decision-making.
""")

print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
