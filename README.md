# FinWise Survey Analytics Dashboard

A multi-page Streamlit dashboard for descriptive analytics, cross-tabulation, and diagnostic analysis of the FinWise customer survey dataset.

## Pages

| Page | Contents |
|------|----------|
| 🏠 Overview | KPI cards, persona pie, income distribution, age/gender mix |
| 📊 Descriptive Analytics | Univariate frequency tables, Likert distributions, severity heatmaps |
| 📐 Cross-Tabulation | Interactive crosstab builder + Chi-Square tests + Cramér's V matrix |
| 🔬 Diagnostic Analysis | OLS regression, ANOVA/Kruskal-Wallis, correlation matrix, outlier & skewness diagnostics |
| 💡 Findings & Insights | Synthesised findings with statistical backing and GTM recommendations |

## Deployment on Streamlit Cloud

1. Fork / push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy**

The app auto-detects `requirements.txt` — no further config needed.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload `FinWise_Synthetic_Survey_Data.csv` via the sidebar file uploader, or place it in the same folder as `app.py` for auto-load.

## Dataset

- **500 respondents × 80 columns**
- 4 latent personas: Aspiring Uninformed, Debt Stressed Passive, Confident DIY Investor, HNI Adjacent Informed
- Income: right-skewed (skew ≈ 5.59), log-normal distribution
- ~4% deliberate missing values (MAR)
- Outliers injected in income field

## ML Readiness

| Technique | Column(s) |
|-----------|-----------|
| Classification | Q25_Would_Use_FinWise (target) |
| Regression | Q5_Annual_Income_INR (continuous) |
| K-Means Clustering | Q2–Q10, Q13–Q14, Q17–Q22 |
| Association Mining | Q11, Q12, Q15, Q16, Q19 (binary multi-select) |
