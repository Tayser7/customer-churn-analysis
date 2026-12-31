"""Render README.md from output/summary.json so no figure is typed by hand."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = json.loads((ROOT / "output" / "summary.json").read_text())

k = S["kpis"]
m = S["model"]
c = S["campaign"]
a = c["assumptions"]
t, r = c["targeted"], c["random"]


def n(x):
    return f"{x:,.0f}"


def d(x, places=1):
    return f"{x:,.{places}f}"


def money_sd(coefs, feature, sds):
    key = {"total_charges": "total_charges", "monthly_charges": "monthly_charges"}[feature]
    return f"${sds[key]:,.0f}"


def word_sign(x):
    return f"loses ${abs(x):,.0f}" if x < 0 else f"earns ${x:,.0f}"


def row(*cells):
    return "| " + " | ".join(str(x) for x in cells) + " |"


contract = {row_["Contract"]: row_ for row_ in S["by_contract"]}
tenure = {row_["tenure_band"]: row_ for row_ in S["by_tenure"]}
internet = {row_["InternetService"]: row_ for row_ in S["by_internet"]}
payment = {row_["PaymentMethod"]: row_ for row_ in S["by_payment"]}
worst = S["segments"][0]
mm = contract["Month-to-month"]
mtm_loss_share = mm["churners"] / k["churners"] * 100
other_methods = [v for kk, v in payment.items() if kk != "Electronic check"]
top_decile = S["deciles"][0]
coef = {row_["feature"]: row_ for row_ in S["coefficients"]}
names = {
    "Contract_Two year": "a two-year contract",
    "Contract_One year": "a one-year contract",
    "tenure_months": "tenure in months",
    "InternetService_No": "no internet service",
    "InternetService_Fiber optic": "fiber optic internet",
    "total_charges": "total charges to date",
    "monthly_charges": "monthly charge",
    "PaperlessBilling_Yes": "paperless billing",
    "OnlineSecurity_Yes": "online security",
    "StreamingTV_Yes": "streaming TV",
    "PaymentMethod_Electronic check": "electronic check",
    "TechSupport_Yes": "tech support",
    "MultipleLines_Yes": "multiple lines",
    "Partner_Yes": "has a partner",
    "Dependents_Yes": "has dependents",
    "senior": "senior citizen",
}

readme = f"""# Telco customer churn

Which customers leave a telecom operator, why they leave, and what a retention
campaign on the at-risk group is worth. The data is the IBM Telco Customer
Churn sample: {n(k['customers'])} customers, one row each, with contract,
services, billing and a churn flag.

Churn rate in the file is **{d(k['churn_rate_pct'])}%** ({n(k['churners'])} of
{n(k['customers'])} customers left). At an average bill of
${d(k['average_monthly_charge'], 2)} that is **${n(k['revenue_lost_per_month'])}
of revenue lost every month**, on a book of ${n(k['monthly_revenue'])}.

## Questions this answers

| Question | Answer |
| --- | --- |
| How much churn is there? | {d(k['churn_rate_pct'])}% of customers, ${n(k['revenue_lost_per_month'])} a month |
| Which contract type leaves? | Month-to-month {d(contract['Month-to-month']['churn_rate_pct'])}%, one year {d(contract['One year']['churn_rate_pct'])}%, two year {d(contract['Two year']['churn_rate_pct'])}% |
| Does time on the books help? | Yes. Customers in their first 6 months churn at {d(tenure['0-6']['churn_rate_pct'])}%, those past 4 years at {d(tenure['49-72']['churn_rate_pct'])}% |
| Which service group leaves? | Fiber optic {d(internet['Fiber optic']['churn_rate_pct'])}% against DSL {d(internet['DSL']['churn_rate_pct'])}% and no internet {d(internet['No']['churn_rate_pct'])}% |
| Does how they pay matter? | Electronic check {d(payment['Electronic check']['churn_rate_pct'])}%, the other methods {d(min(x['churn_rate_pct'] for x in other_methods))}-{d(max(x['churn_rate_pct'] for x in other_methods))}% |
| Can churn be predicted? | Yes, at AUC {d(m['auc_holdout'], 3)} on held-out customers |
| Which customers should be called? | The top 20% by predicted risk hold {d(m['top_two_deciles_capture_pct'])}% of all churners |
| What is retention worth? | ${n(t['net_value'])} net on {n(t['customers'])} contacted, ${n(c['net_gain_vs_random'])} more than calling the same number at random |

## Who is at risk

![Churn by contract type](charts/chart_01_contract.png)

Contract type is the single strongest split in the file. Two-year customers are
the stable core.

![Churn by time on the books](charts/chart_02_tenure.png)

Risk is front-loaded. The first half year is the danger zone, and every later
band is lower than the one before it.

Month-to-month customers are {d(mm['share_of_base_pct'])}% of the base but
{d(mtm_loss_share)}% of everyone who left.

Churn by internet service and by payment method is in
`charts/chart_03_internet.png` and `charts/chart_04_payment.png`. Fiber optic
customers churn at {d(internet['Fiber optic']['churn_rate_pct'])}% and
electronic-check payers at {d(payment['Electronic check']['churn_rate_pct'])}%.

The worst combination that still has enough customers to trust
({n(S['segment_min_customers'])}+) is
{worst['Contract'].lower()} / {worst['InternetService'].lower()} /
{worst['PaymentMethod'].lower()}: **{n(worst['customers'])} customers,
{d(worst['churn_rate_pct'])}% churn, ${n(worst['monthly_revenue_lost'])} of
monthly revenue lost.** That single group is {d(worst['customers'] / k['customers'] * 100)}%
of the file. All ten segments are in `output/segments.csv`.

## The model

Logistic regression on {len(m['features'])} features: tenure in months, monthly
charge, total charge, contract, internet service, payment method, paperless
billing, online security, tech support, streaming TV, multiple lines, partner,
dependents and senior citizen. Total
charges has {S['cleaning_log']['total_charges_blank']} missing values (customers
with zero tenure) that the pipeline fills with the training median. Features are
scaled and categoricals one-hot encoded inside the pipeline, so nothing leaks
from the test set.

{n(m['train_rows'])} customers train, {n(m['test_rows'])} are held out.
Holdout AUC is **{d(m['auc_holdout'], 3)}**, and 5-fold cross-validation on the
training set gives {d(m['auc_cv_mean'], 3)}, so the score is not a lucky split.

| Cut-off | Contacted | Real churners caught | Precision | Recall |
| --- | --- | --- | --- | --- |
| Every customer above 0.5 | {n(m['at_half']['targeted'])} ({d(m['at_half']['share_targeted_pct'])}% of the sample) | {n(m['at_half']['true_positives'])} | {d(m['at_half']['precision'] * 100)}% | {d(m['at_half']['recall'] * 100)}% |
| Top 20% by risk | {n(m['at_top20']['targeted'])} | {n(m['at_top20']['true_positives'])} | {d(m['at_top20']['precision'] * 100)}% | {d(m['at_top20']['recall'] * 100)}% |

The top decile churns at {d(m['top_decile_churn_rate_pct'])}% against a base rate
of {d(k['churn_rate_pct'])}%. The top two deciles hold
{d(m['top_two_deciles_capture_pct'])}% of all churners, which is the reason a
targeted campaign beats a blanket one.

What drives the score is in `charts/chart_06_coefficients.png`. The largest
moves are {names[S['coefficients'][0]['feature']]} (odds ratio
{d(S['coefficients'][0]['odds_ratio'], 2)}) and
{names[S['coefficients'][1]['feature']]} ({d(S['coefficients'][1]['odds_ratio'], 2)}),
then {names[S['coefficients'][2]['feature']]} ({d(S['coefficients'][2]['odds_ratio'], 2)})
and {names[S['coefficients'][3]['feature']]} ({d(S['coefficients'][3]['odds_ratio'], 2)}).
The numeric columns are standardised before the fit, so each numeric odds ratio is
per one standard deviation, not per unit: {names['tenure_months']} at
{d(S['coefficients'][1]['odds_ratio'], 2)} is per {d(m['numeric_sd']['tenure_months'])} months,
and {names['total_charges']} is per {money_sd(S['coefficients'], 'total_charges', m['numeric_sd'])}.

Odds ratios are not causal: fiber optic customers churn more partly because fiber is
sold with month-to-month terms, and the model cannot separate the two.

## The money

![Value of targeting against calling at random](charts/chart_08_money.png)

A retention offer of **{a['offer_months']:g} month free** costs the monthly charge of
every customer contacted. Only the customers who would have left can be saved, so the
kept revenue is counted on those rows alone: a saved customer stays
**{a['horizon_months']:g} months** and **{a['success_rate'] * 100:.0f}%** of the at-risk
ones contacted accept. Revenue is counted as margin, which flatters the result; a real
gross margin would cut it.

| | Model list | Same-size random list |
| --- | --- | --- |
| Customers contacted | {n(t['customers'])} | {n(r['customers'])} |
| Monthly revenue at risk | ${n(t['monthly_revenue_at_risk'])} | ${n(r['monthly_revenue_at_risk'])} |
| Churners in the list | {n(t['churners'])} | {n(r['churners'])} |
| Monthly revenue they would take | ${n(t['churner_monthly_revenue'])} | ${n(r['churner_monthly_revenue'])} |
| Campaign cost | ${n(t['campaign_cost'])} | ${n(r['campaign_cost'])} |
| Revenue kept over {a['horizon_months']:g} months | ${n(t['expected_revenue_kept'])} | ${n(r['expected_revenue_kept'])} |
| Net value | **${n(t['net_value'])}** | ${n(r['net_value'])} |
| Return per dollar spent | {d(t['return_per_dollar'], 2)}x | {d(r['return_per_dollar'], 2)}x |

The model list keeps **${n(c['net_gain_vs_random'])}** more than the random list
of the same size, because it catches {d(c['capture_targeted_pct'])}% of the
churners instead of {d(c['capture_random_pct'])}%.

The break-even line is the number to argue about. The model's list pays for itself
at **{d(t['break_even_success_rate_pct'])}% acceptance** and the random list needs
**{d(r['break_even_success_rate_pct'])}%**; the assumption used here is
{a['success_rate'] * 100:.0f}%, and at that rate the model's list {word_sign(t['net_value'])}
while the random list {word_sign(r['net_value'])}.

## What this does not tell you

- The data is a public sample with no dates, so there is no seasonality, no
  trend and no way to check the model on a later period. A real churn model
  needs a time split, not a random one.
- Churn here is "left in the last month". Customers who left earlier are not in
  the file, so tenure and revenue understate the full history.
- The {a['success_rate'] * 100:.0f}% success rate, the
  {a['horizon_months']:g}-month horizon and the
  {a['offer_months']:g}-month offer are assumptions, not measurements. They are
  set in `value.py` and every figure above moves with them. The saved revenue is
  counted only on the customers who actually left, and the offer is paid for every
  customer contacted.
- Odds ratios describe association inside this file. They are not the effect of
  changing a customer's contract.

## Files

| File | What it does |
| --- | --- |
| `download_data.py` | Fetches the CSV from the IBM repository into `data/` |
| `cleaning.py` | Types, missing values, bands, churn flag, quality table |
| `model.py` | Pipeline, split, cross-validation, thresholds, deciles, coefficients |
| `value.py` | Campaign cost, value per customer, break-even, model vs random |
| `analysis.py` | Runs everything, writes `output/summary.json`, CSVs and charts |
| `build_report.py` | Renders the PDF report from `output/summary.json` |
| `build_readme.py` | Renders this file from `output/summary.json` |
| `tests/` | Tests over the cleaning, the model and the money arithmetic |

`output/summary.json` is the single source of every number in this README and in
`report/churn_report.pdf`. Both are generated from it.

## Run it

```
pip install -r requirements.txt
python download_data.py
python analysis.py
python build_report.py
python build_readme.py
pytest -q
```

The PDF needs a local Chrome or Chromium; `build_report.py` looks for one and
says so if it cannot find it.

## Data

IBM Telco Customer Churn sample, {n(S['source']['rows'])} rows and
{S['source']['columns_raw']} columns:
{S['source']['url']}

The file is not committed; `download_data.py` pulls it.
"""

SKIP = ("|", "#", "![", "- ", "```", ">")


def reflow(text):
    """Join the hard-wrapped source lines of each paragraph into one line."""
    blocks = text.split("\n\n")
    out = []
    for block in blocks:
        lines = block.split("\n")
        if any(line.startswith(SKIP) for line in lines) or block.startswith("    "):
            out.append(block)
        else:
            out.append(" ".join(line.strip() for line in lines if line.strip()))
    return "\n\n".join(out)


readme = reflow(readme)
(ROOT / "README.md").write_text(readme)
print(f"README.md written, {len(readme.splitlines())} lines")
