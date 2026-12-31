# Telco customer churn

Which customers leave a telecom operator, why they leave, and what a retention campaign on the at-risk group is worth. The data is the IBM Telco Customer Churn sample: 7,043 customers, one row each, with contract, services, billing and a churn flag.

Churn rate in the file is **26.5%** (1,869 of 7,043 customers left). At an average bill of $64.76 that is **$139,131 of revenue lost every month**, on a book of $456,117.

## Questions this answers

| Question | Answer |
| --- | --- |
| How much churn is there? | 26.5% of customers, $139,131 a month |
| Which contract type leaves? | Month-to-month 42.7%, one year 11.3%, two year 2.8% |
| Does time on the books help? | Yes. Customers in their first 6 months churn at 52.9%, those past 4 years at 9.5% |
| Which service group leaves? | Fiber optic 41.9% against DSL 19.0% and no internet 7.4% |
| Does how they pay matter? | Electronic check 45.3%, the other methods 15.2-19.1% |
| Can churn be predicted? | Yes, at AUC 0.845 on held-out customers |
| Which customers should be called? | The top 20% by predicted risk hold 50.3% of all churners |
| What is retention worth? | $39,920 net on 353 contacted, $37,866 more than calling the same number at random |

## Who is at risk

![Churn by contract type](charts/chart_01_contract.png)

Contract type is the single strongest split in the file. Two-year customers are the stable core.

![Churn by time on the books](charts/chart_02_tenure.png)

Risk is front-loaded. The first half year is the danger zone, and every later band is lower than the one before it.

Month-to-month customers are 55.0% of the base but 88.6% of everyone who left.

Churn by internet service and by payment method is in `charts/chart_03_internet.png` and `charts/chart_04_payment.png`. Fiber optic customers churn at 41.9% and electronic-check payers at 45.3%.

The worst combination that still has enough customers to trust (200+) is month-to-month / fiber optic / electronic check: **1,307 customers, 60.4% churn, $68,282 of monthly revenue lost.** That single group is 18.6% of the file. All ten segments are in `output/segments.csv`.

## The model

Logistic regression on 14 features: tenure in months, monthly charge, total charge, contract, internet service, payment method, paperless billing, online security, tech support, streaming TV, multiple lines, partner, dependents and senior citizen. Total charges has 11 missing values (customers with zero tenure) that the pipeline fills with the training median. Features are scaled and categoricals one-hot encoded inside the pipeline, so nothing leaks from the test set.

5,282 customers train, 1,761 are held out. Holdout AUC is **0.845**, and 5-fold cross-validation on the training set gives 0.844, so the score is not a lucky split.

| Cut-off | Contacted | Real churners caught | Precision | Recall |
| --- | --- | --- | --- | --- |
| Every customer above 0.5 | 387 (22.0% of the sample) | 250 | 64.6% | 53.5% |
| Top 20% by risk | 353 | 235 | 66.6% | 50.3% |

The top decile churns at 72.9% against a base rate of 26.5%. The top two deciles hold 50.3% of all churners, which is the reason a targeted campaign beats a blanket one.

What drives the score is in `charts/chart_06_coefficients.png`. The largest moves are a two-year contract (odds ratio 0.28) and tenure in months (0.29), then no internet service (0.32) and fiber optic internet (2.40). The numeric columns are standardised before the fit, so each numeric odds ratio is per one standard deviation, not per unit: tenure in months at 0.29 is per 24.6 months, and total charges to date is per $2,285.

Odds ratios are not causal: fiber optic customers churn more partly because fiber is sold with month-to-month terms, and the model cannot separate the two.

## The money

![Value of targeting against calling at random](charts/chart_08_money.png)

A retention offer of **1 month free** costs the monthly charge of every customer contacted. Only the customers who would have left can be saved, so the kept revenue is counted on those rows alone: a saved customer stays **12 months** and **30%** of the at-risk ones contacted accept. Revenue is counted as margin, which flatters the result; a real gross margin would cut it.

| | Model list | Same-size random list |
| --- | --- | --- |
| Customers contacted | 353 | 353 |
| Monthly revenue at risk | $28,892 | $21,838 |
| Churners in the list | 235 | 94 |
| Monthly revenue they would take | $19,114 | $6,637 |
| Campaign cost | $28,892 | $21,838 |
| Revenue kept over 12 months | $68,812 | $23,892 |
| Net value | **$39,920** | $2,054 |
| Return per dollar spent | 1.38x | 0.09x |

The model list keeps **$37,866** more than the random list of the same size, because it catches 50.3% of the churners instead of 20.1%.

The break-even line is the number to argue about. The model's list pays for itself at **12.6% acceptance** and the random list needs **27.4%**; the assumption used here is 30%, and at that rate the model's list earns $39,920 while the random list earns $2,054.

## What this does not tell you

- The data is a public sample with no dates, so there is no seasonality, no
  trend and no way to check the model on a later period. A real churn model
  needs a time split, not a random one.
- Churn here is "left in the last month". Customers who left earlier are not in
  the file, so tenure and revenue understate the full history.
- The 30% success rate, the
  12-month horizon and the
  1-month offer are assumptions, not measurements. They are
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

`output/summary.json` is the single source of every number in this README and in `report/churn_report.pdf`. Both are generated from it.

## Run it

```
pip install -r requirements.txt
python download_data.py
python analysis.py
python build_report.py
python build_readme.py
pytest -q
```

The PDF needs a local Chrome or Chromium; `build_report.py` looks for one and says so if it cannot find it.

## Data

IBM Telco Customer Churn sample, 7,043 rows and 21 columns: https://github.com/IBM/telco-customer-churn-on-icp4d

The file is not committed; `download_data.py` pulls it.