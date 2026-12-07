"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Sagiv Perera
Date:   December 2026

Business Questions:
  1. Which industries default the most, and which ones actually lose the bank money?
  2. Does a borrower's credit score predict default, and how much did the
     lowest-score loans cost the bank?
  3. Do the higher interest rates on risky loans make up for the extra defaults?

AI Disclosure: [Write what you used AI for here, for example: "I used Claude
to help write and debug the cleaning and chart code and to help draft the report."]
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
os.makedirs("charts", exist_ok=True)

BLUE = "#3b6ea8"   # bars that made money
RED = "#c0504d"    # bars that lost money

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Data quality issues I found when I first looked at the data (Module 13):
#   - Column names have spaces and capitals ("Loan ID", "Application Date")
#   - Application Date: 30 blanks, some typed as 03/14/2025 or "March 29 2025",
#     and junk like "TBD", "pending", "unknown", "00/00/0000"
#   - Loan Amount and Profit are stored as text like "$56,500.00"
#   - Profit has negative values like "-$84,596.43"
#   - Industry has typos: wrong capitals, extra spaces, and two misspellings
#     ("Resturants" and "constrction")
#   - Region has 128 blanks (text column), Credit Score has 91 blanks (number column)
#   - 40 exact duplicate rows (the same loan entered twice)
#   - Employees has 9999 in 3 rows, which describe() shows is impossible

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names so they are easy to type: "Loan ID" -> "loan_id"
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: a duplicate is the same loan entered twice. Keeping it would count
# its profit or loss two times.
before = len(df)
df = df.drop_duplicates()
print("Duplicate rows removed:", before - len(df))

# Parse application_date. format="mixed" reads 2025-03-14, 03/14/2025 and
# "March 29 2025". Junk like "TBD" or "00/00/0000" becomes NaT (missing).
# Reason: I keep these rows instead of dropping them, because none of my
# questions use the date, and dropping them would throw away real loan results.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
print("Loans with no usable date:", df["application_date"].isna().sum())

# Fix money columns: take out "$" and "," and turn them into numbers
for col in ["loan_amount", "profit"]:
    df[col] = (
        df[col].str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

# Negative profit: KEEP these rows.
# Reason: a negative profit is the money the bank lost on a loan that defaulted.
# Every negative row is a "Default" loan, so these losses are the main thing
# my questions are about. Removing them would make the portfolio look fake-good.
print("Negative profit rows by status:")
print(df.loc[df["profit"] < 0, "loan_status"].value_counts())

# Fix industry typos: clean capitals and spaces first, then fix the two
# misspellings that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print("Industries after cleaning:", df["industry"].nunique())

# Missing region (text column): fill with "Unknown"
# Reason: region is not part of my questions, and the loan's result is still
# real, so I keep the row and just label the region as unknown.
df["region"] = df["region"].fillna("Unknown")

# Missing credit score (number column): leave it blank, do NOT fill with the median
# Reason: Question 2 is about credit score. Making up a median score would put
# these loans into a credit band they might not belong to. They are left out
# of Question 2 only and still count everywhere else.
print("Loans with no credit score:", df["credit_score"].isna().sum())

# Impossible values: 9999 employees
# Reason: describe() shows a max of 9999 while the next biggest company has 415.
# 9999 is a placeholder someone typed, not a real headcount. I set it to blank
# instead of deleting the row, because the loan itself is real.
# (0 employees is kept: a one-person business with no staff is possible.)
df.loc[df["employees"] == 9999, "employees"] = pd.NA
print("Credit score range:", df["credit_score"].min(), "-", df["credit_score"].max())
print("Interest rate range:", df["interest_rate"].min(), "-", df["interest_rate"].max())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["defaulted"] = df["loan_status"].eq("Default")
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 619, 659, 699, 739, 850],
    labels=["Under 620", "620-659", "660-699", "700-739", "740+"],
)
df["rate_band"] = pd.cut(
    df["interest_rate"],
    bins=[0, 8, 10, 12, 20],
    labels=["8% or less", "8-10%", "10-12%", "Over 12%"],
)
df["month"] = df["application_date"].dt.month

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoans by status:")
print(df["loan_status"].value_counts())
total_profit = df["profit"].sum()
print(f"\nTotal portfolio profit: ${total_profit:,.0f}")
print(f"Overall default rate: {df['defaulted'].mean():.1%}")
print(f"Money lost on defaults: ${df.loc[df['defaulted'], 'profit'].sum():,.0f}")


def summarize(group_col):
    """Loans, default rate, total profit and return on money lent for each group."""
    out = df.groupby(group_col, observed=True).agg(
        loans=("loan_id", "size"),
        default_rate=("defaulted", "mean"),
        total_profit=("profit", "sum"),
        amount_lent=("loan_amount", "sum"),
    )
    out["return_on_lent"] = out["total_profit"] / out["amount_lent"]
    return out


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industries default the most, and which ones actually lose the bank money?
q1 = summarize("industry").sort_values("default_rate", ascending=False)
print("\nQ1 - By industry:")
print(q1)

fig, ax = plt.subplots(figsize=(9, 5))
colors = [RED if p < 0 else BLUE for p in q1["total_profit"]]
bars = ax.barh(q1.index, q1["default_rate"] * 100, color=colors)
ax.invert_yaxis()
for bar, rate in zip(bars, q1["default_rate"]):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{rate:.1%}", va="center", fontsize=9)
ax.set_xlim(0, q1["default_rate"].max() * 100 + 4)
plt.title("Default Rate by Industry (red = industry lost money overall)")
plt.xlabel("Share of loans that defaulted (%)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q1_default_rate_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

worst, best = q1.index[0], q1.index[-1]
print(f"Finding: {worst} loans defaulted {q1.loc[worst, 'default_rate']:.1%} of the time, "
      f"vs {q1.loc[best, 'default_rate']:.1%} for {best}, and {worst} lost "
      f"${-q1.loc[worst, 'total_profit']:,.0f} overall.")
# Finding: Restaurants default about 4x as often as Healthcare (19.8% vs 5.0%)
# and are the biggest money loser. Only Healthcare, Professional Services,
# Technology and (barely) Transportation made money.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Does a borrower's credit score predict default, and how much did the
# lowest-score loans cost the bank?
scored = df.dropna(subset=["credit_score"])   # 91 loans with no score left out here only
q2 = scored.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "size"),
    default_rate=("defaulted", "mean"),
    total_profit=("profit", "sum"),
)
print("\nQ2 - By credit score band:")
print(q2)

fig, ax = plt.subplots(figsize=(9, 5))
colors = [RED if p < 0 else BLUE for p in q2["total_profit"]]
bars = ax.bar(q2.index.astype(str), q2["total_profit"] / 1_000_000, color=colors)
for bar, rate in zip(bars, q2["default_rate"]):
    y = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2,
            y + (0.08 if y >= 0 else -0.08),
            f"{rate:.0%} defaulted", ha="center",
            va="bottom" if y >= 0 else "top", fontsize=9)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylim(q2["total_profit"].min() / 1e6 - 0.6, q2["total_profit"].max() / 1e6 + 0.6)
plt.title("Total Profit by Credit Score Band")
plt.xlabel("Borrower credit score")
plt.ylabel("Total profit ($ millions)")
plt.tight_layout()
plt.savefig("charts/q2_profit_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()

low = q2.loc["Under 620"]
print(f"Finding: loans under 620 defaulted {low['default_rate']:.1%} of the time vs "
      f"{q2.loc['740+', 'default_rate']:.1%} for 740+, and lost ${-low['total_profit']:,.0f}, "
      f"which is more than the whole portfolio's net loss of ${-total_profit:,.0f}.")
# Finding: the lower the score, the more defaults. The under-620 group is only
# about 10% of loans but lost about $3.3 million, more than the bank's entire
# net loss. Without them the portfolio would have made money.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do the higher interest rates on risky loans make up for the extra defaults?
q3 = summarize("rate_band")
print("\nQ3 - By interest rate band:")
print(q3)

fig, ax = plt.subplots(figsize=(9, 5))
colors = [RED if p < 0 else BLUE for p in q3["total_profit"]]
bars = ax.bar(q3.index.astype(str), q3["total_profit"] / 1_000_000, color=colors)
for bar, rate in zip(bars, q3["default_rate"]):
    y = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2,
            y + (0.1 if y >= 0 else -0.1),
            f"{rate:.0%} defaulted", ha="center",
            va="bottom" if y >= 0 else "top", fontsize=9)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylim(q3["total_profit"].min() / 1e6 - 0.7, q3["total_profit"].max() / 1e6 + 0.7)
plt.title("Total Profit by Interest Rate Charged")
plt.xlabel("Interest rate on the loan")
plt.ylabel("Total profit ($ millions)")
plt.tight_layout()
plt.savefig("charts/q3_profit_by_interest_rate.png", dpi=150, bbox_inches="tight")
plt.show()

high = q3.loc["Over 12%"]
print(f"Finding: loans over 12% defaulted {high['default_rate']:.1%} of the time and lost "
      f"${-high['total_profit']:,.0f}, while loans at 8% or less made "
      f"${q3.loc['8% or less', 'total_profit']:,.0f}.")
# Finding: the extra interest does NOT cover the risk. The highest-rate loans
# pay the most interest but default so often that they lose the most money.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
