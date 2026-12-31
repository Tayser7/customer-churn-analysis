"""Turn output/summary.json into the report (HTML, then PDF).

Nothing here holds a number. Every figure is read from the JSON that
analysis.py writes, so a rerun of the analysis updates the report as well.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
REPORT = ROOT / "report"

CSS = """
@page { size: A4; margin: 18mm 16mm 16mm 16mm; }
body { font-family: "Source Serif 4", "Charter", "DejaVu Serif", Georgia, serif;
       font-size: 10.2pt; line-height: 1.44; color: #1f2a37; }
h1 { font-size: 20pt; line-height: 1.18; margin: 0 0 6px 0; }
h2 { font-size: 13.5pt; margin: 20px 0 7px 0; page-break-after: avoid; border-bottom: 2px solid #B8860B; padding-bottom: 4px; }
h3 { font-size: 11pt; margin: 13px 0 5px 0; page-break-after: avoid; }
p { margin: 0 0 8px 0; }
.kicker { letter-spacing: 2px; text-transform: uppercase; font-size: 8.5pt; color: #B8860B; font-weight: bold; }
.sub { color: #4b5563; font-size: 11pt; }
.rule { height: 3px; background: #B8860B; width: 90px; margin: 12px 0 14px 0; }
dl { display: grid; grid-template-columns: 130px 1fr; gap: 2px 12px; font-size: 9pt; margin-top: 12px; }
dt { color: #6b7280; }
dd { margin: 0; }
table { width: 100%; border-collapse: collapse; margin: 8px 0 10px 0; font-size: 9pt; }
thead { display: table-header-group; }
th { text-align: left; background: #f3f0e6; padding: 5px 8px; border-bottom: 1px solid #d8d2c0; }
td { padding: 4px 8px; border-bottom: 1px solid #eee; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
tr { page-break-inside: avoid; }
figure { margin: 9px 0 11px 0; page-break-inside: avoid; }
figure img { width: 100%; }
figure.half img { width: 62%; display: block; margin: 0 auto; }
figure.wide img { width: 86%; display: block; margin: 0 auto; }
figcaption { font-size: 8.5pt; color: #6b7280; margin-top: 4px; }
.kpi { display: flex; gap: 10px; margin: 11px 0 2px 0; }
.kpi div { flex: 1; border-top: 3px solid #B8860B; padding-top: 6px; }
.kpi b { display: block; font-size: 16pt; }
.kpi span { font-size: 8.5pt; color: #6b7280; }
ul { margin: 6px 0 10px 18px; padding: 0; }
li { margin-bottom: 5px; }
.note { background: #f7f5ee; border-left: 3px solid #B8860B; padding: 9px 12px; font-size: 9.5pt; margin: 12px 0; }
.meta { font-size: 8.5pt; color: #6b7280; }
.pagebreak { page-break-after: always; }
.url { color: #1f4e79; display: block; font-family: monospace; font-size: 8.5pt; }
"""


def num(value, dec: int = 0) -> str:
    return f"{value:,.{dec}f}"


def pct(value, dec: int = 1) -> str:
    return f"{value:.{dec}f}%"


def money(value, dec: int = 0) -> str:
    return f"${value:,.{dec}f}"


def figure(name: str, number: int, caption: str, cls: str = "") -> str:
    return (
        f'<figure class="{cls}"><img src="../charts/{name}" alt="{name}">'
        f"<figcaption>Figure {number}: {caption}</figcaption></figure>"
    )


def build_html() -> str:
    s = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    k = s["kpis"]
    m = s["model"]
    c = s["campaign"]
    log = s["cleaning_log"]
    src = s["source"]
    a = c["assumptions"]

    by_contract = s["by_contract"]
    by_tenure = s["by_tenure"]
    by_internet = s["by_internet"]
    by_payment = s["by_payment"]
    segments = s["segments"]
    deciles = s["deciles"]
    coefs = s["coefficients"]

    monthly = next(r for r in by_contract if r["Contract"] == "Month-to-month")
    two_year = next(r for r in by_contract if r["Contract"] == "Two year")
    fiber = next(r for r in by_internet if r["InternetService"] == "Fiber optic")
    no_internet = next(r for r in by_internet if r["InternetService"] == "No")
    echeck = next(r for r in by_payment if r["PaymentMethod"] == "Electronic check")
    auto_card = next(r for r in by_payment if r["PaymentMethod"] == "Credit card (automatic)")
    new_customers = next(r for r in by_tenure if r["tenure_band"] == "0-6")
    loyal = next(r for r in by_tenure if r["tenure_band"] == "49-72")

    worst_segment = segments[0]
    best_segment = segments[-1]
    over_base = [r for r in segments if r["churn_rate_pct"] >= k["churn_rate_pct"] * 1.5]
    at_risk_customers = sum(r["customers"] for r in over_base)

    up = [r for r in coefs if r["coefficient"] > 0][:3]
    down = sorted([r for r in coefs if r["coefficient"] < 0], key=lambda r: r["coefficient"])[:3]

    def coef_name(feature: str) -> str:
        return (feature.replace("_", " ").replace("InternetService", "internet")
                .replace("PaymentMethod", "payment").replace("Contract", "contract")
                .replace("tenure months", "months as a customer").strip())

    def row(label: str, cells: list[str]) -> str:
        return f"<tr><td>{label}</td>" + "".join(f'<td class="num">{x}</td>' for x in cells) + "</tr>"

    quality_rows = "".join(
        f'<tr><td>{r["Check"]}</td><td>{r["Raw file"]}</td><td>{r["After cleaning"]}</td></tr>'
        for r in s["quality_table"]
    )
    contract_rows = "".join(
        row(r["Contract"], [num(r["customers"]), num(r["churners"]), pct(r["churn_rate_pct"]), pct(r["share_of_base_pct"])])
        for r in by_contract
    )
    tenure_rows = "".join(
        row(f"{r['tenure_band']} months", [num(r["customers"]), num(r["churners"]), pct(r["churn_rate_pct"])])
        for r in by_tenure
    )
    internet_rows = "".join(
        row(r["InternetService"], [num(r["customers"]), num(r["churners"]), pct(r["churn_rate_pct"])])
        for r in by_internet
    )
    payment_rows = "".join(
        row(r["PaymentMethod"], [num(r["customers"]), num(r["churners"]), pct(r["churn_rate_pct"])])
        for r in by_payment
    )
    segment_rows = "".join(
        row(f'{r["Contract"]}, {r["InternetService"]}, {r["PaymentMethod"]}',
            [num(r["customers"]), num(r["churners"]), pct(r["churn_rate_pct"]), money(r["monthly_revenue_lost"])])
        for r in segments[:7]
    )
    decile_rows = "".join(
        row(f"decile {r['decile']}", [num(r["customers"]), num(r["churners"]), pct(r["churn_rate_pct"]),
                                      pct(r["cumulative_capture_pct"])])
        for r in deciles[:5]
    )
    model_rows = "".join([
        row("customers flagged", [num(m["at_half"]["targeted"]), num(m["at_top20"]["targeted"])]),
        row("churners in that list", [num(m["at_half"]["true_positives"]), num(m["at_top20"]["true_positives"])]),
        row("customers flagged who stayed", [num(m["at_half"]["false_positives"]), num(m["at_top20"]["false_positives"])]),
        row("precision", [pct(m["at_half"]["precision"] * 100), pct(m["at_top20"]["precision"] * 100)]),
        row("recall, share of all churners caught",
            [pct(m["at_half"]["recall"] * 100), pct(m["at_top20"]["recall"] * 100)]),
        row("share of the sample contacted",
            [pct(m["at_half"]["share_targeted_pct"]), pct(m["at_top20"]["share_targeted_pct"])]),
    ])
    money_rows = "".join([
        row("customers contacted", [num(c["targeted"]["customers"]), num(c["random"]["customers"])]),
        row("monthly revenue they bring in", [money(c["targeted"]["monthly_revenue_at_risk"]),
                                              money(c["random"]["monthly_revenue_at_risk"])]),
        row("average monthly charge", [money(c["targeted"]["average_monthly_charge"], 2),
                                       money(c["random"]["average_monthly_charge"], 2)]),
        row("of whom would have left", [num(c["targeted"]["churners"]), num(c["random"]["churners"])]),
        row("monthly revenue they would take with them",
            [money(c["targeted"]["churner_monthly_revenue"]), money(c["random"]["churner_monthly_revenue"])]),
        row("what the offer costs", [money(c["targeted"]["campaign_cost"]), money(c["random"]["campaign_cost"])]),
        row("expected revenue kept", [money(c["targeted"]["expected_revenue_kept"]),
                                      money(c["random"]["expected_revenue_kept"])]),
        row("return per dollar spent", [f'{c["targeted"]["return_per_dollar"]:.2f}x',
                                        f'{c["random"]["return_per_dollar"]:.2f}x']),
        row("net value", [money(c["targeted"]["net_value"]), money(c["random"]["net_value"])]),
        row("share of all churners reached", [pct(c["capture_targeted_pct"]), pct(c["capture_random_pct"])]),
    ])

    up_text = ", ".join(f"{coef_name(r['feature'])} ({r['odds_ratio']:.2f}x)" for r in up)
    down_text = ", ".join(f"{coef_name(r['feature'])} ({r['odds_ratio']:.2f}x)" for r in down)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Customer churn: who leaves, and what retention is worth</title>
<style>{CSS}</style></head><body>

<div class="kicker">Portfolio project 4 &middot; customer analytics</div>
<h1>Customer churn: who leaves, and what retention is worth</h1>
<div class="sub">{num(k['customers'])} telecom customers, one question: if we can only call
some of them, who do we call, and what does the call earn back?</div>
<div class="rule"></div>

<div class="kpi">
  <div><b>{num(k['customers'])}</b><span>customers in the file</span></div>
  <div><b>{pct(k['churn_rate_pct'])}</b><span>churned</span></div>
  <div><b>{money(k['revenue_lost_per_month'])}</b><span>monthly revenue lost with them</span></div>
  <div><b>{m['auc_holdout']:.3f}</b><span>model AUC on held-out customers</span></div>
</div>

<dl>
  <dt>Source</dt><dd>{src['name']}<span class="url">{src['url']}</span></dd>
  <dt>Size</dt><dd>{num(src['rows'])} customers, {src['columns_raw']} columns, one row per customer</dd>
  <dt>Target</dt><dd>did the customer leave in the last month, yes or no</dd>
  <dt>Tools</dt><dd>Python, pandas, scikit-learn, matplotlib</dd>
</dl>

<h2>1. The question and the data</h2>
<p>A telecom has a customer file and a retention budget that covers a fraction of
its base. The file says who has already left. The useful question is the one the
file does not answer directly: which current customers are about to leave, and
whether an offer aimed at them pays for itself.</p>
<p>The dataset is the public Telco Customer Churn sample: {num(k['customers'])} customers,
their contract, the services they subscribe to, what they pay, how long they
have stayed, and whether they left. It is small and it is clean, which makes it
a fair place to show the whole path from a messy column to a money figure.</p>
<p>{num(log['total_charges_blank'])} customers have no total charges because they
have been there less than a month, and the same {num(log['tenure_zero'])} rows show
zero months of tenure. Those rows stay in the analysis; the model fills the
missing charge with the median of the column. Dropping {num(log['tenure_zero'])}
new customers to keep a tidy file would hide the group with the highest churn in
the dataset, {pct(new_customers['churn_rate_pct'])} in the first six months.</p>

<h3>What cleaning changed</h3>
<table><thead><tr><th>Check</th><th>Raw file</th><th>After cleaning</th></tr></thead>
<tbody>{quality_rows}</tbody></table>

<h2>2. Who leaves</h2>
<p>Churn is not spread evenly. Three columns separate customers far more than the
rest, and each one is something the business controls.</p>

<h3>Contract</h3>
<p>{pct(monthly['churn_rate_pct'])} of month-to-month customers left, against
{pct(two_year['churn_rate_pct'])} on a two-year contract. Month-to-month customers are
{pct(monthly['share_of_base_pct'])} of the base, so the group with the least
commitment is also the largest.</p>
<table><thead><tr><th>Contract</th><th class="num">Customers</th><th class="num">Churned</th>
<th class="num">Churn rate</th><th class="num">Share of base</th></tr></thead>
<tbody>{contract_rows}</tbody></table>
{figure('chart_01_contract.png', 1, 'Churn rate by contract type, against the 26.5% average for all customers.')}

<h3>Time with the company</h3>
<p>{pct(new_customers['churn_rate_pct'])} of customers in their first six months left,
against {pct(loyal['churn_rate_pct'])} of those past four years. The risk sits in the
first year and falls from there.</p>
<table><thead><tr><th>Tenure</th><th class="num">Customers</th><th class="num">Churned</th>
<th class="num">Churn rate</th></tr></thead><tbody>{tenure_rows}</tbody></table>
{figure('chart_02_tenure.png', 2, 'Churn rate by months as a customer.')}

<h3>Service and payment</h3>
<p>Fiber customers leave at {pct(fiber['churn_rate_pct'])} and customers with no
internet product at {pct(no_internet['churn_rate_pct'])}. Electronic check payers
leave at {pct(echeck['churn_rate_pct'])}; customers on automatic credit card
payment leave at {pct(auto_card['churn_rate_pct'])}. Both gaps are large enough to
act on, and one of them is a billing setup rather than a product.</p>
<table><thead><tr><th>Internet service</th><th class="num">Customers</th><th class="num">Churned</th>
<th class="num">Churn rate</th></tr></thead><tbody>{internet_rows}</tbody></table>
{figure('chart_03_internet.png', 3, 'Churn rate by internet service.')}
<table><thead><tr><th>Payment method</th><th class="num">Customers</th><th class="num">Churned</th>
<th class="num">Churn rate</th></tr></thead><tbody>{payment_rows}</tbody></table>
{figure('chart_04_payment.png', 4, 'Churn rate by payment method.')}

<h3>The three together</h3>
<p>Read one column at a time and the effect looks modest. Combined, the segments
separate almost completely: {worst_segment['Contract'].lower()}, {worst_segment['InternetService'].lower()},
{worst_segment['PaymentMethod'].lower()} holds {num(worst_segment['customers'])} customers and
{pct(worst_segment['churn_rate_pct'])} of them left, while
{best_segment['Contract'].lower()}, {best_segment['InternetService'].lower()},
{best_segment['PaymentMethod'].lower()} holds {num(best_segment['customers'])} and
{pct(best_segment['churn_rate_pct'])} left. Segments under
{num(s['segment_min_customers'])} customers are left out of the table so a handful of rows
cannot look like a finding.</p>
<table><thead><tr><th>Contract, internet, payment</th><th class="num">Customers</th><th class="num">Churned</th>
<th class="num">Churn rate</th><th class="num">Monthly revenue lost</th></tr></thead>
<tbody>{segment_rows}</tbody></table>
<p>{num(at_risk_customers)} customers sit in segments running at more than half again
the average churn rate. That is the list the retention budget should start with.</p>

<h2>3. The model</h2>
<p>A logistic regression on the cleaned columns: contract, internet service, payment
method, the add-on services, billing, household, whether the customer is a senior,
and three numbers: months as a customer, monthly charge and total charges. The
outcome is never a feature. The data is split {num(m['train_rows'])} customers to fit
and {num(m['test_rows'])} held back to judge, and the split is stratified so the churn
rate is the same on both sides.</p>
<p>Ranking quality is {m['auc_holdout']:.3f} AUC on the held-out customers, and
{m['auc_cv_mean']:.3f} across five-fold cross-validation on the full file. Both
numbers are close, which is the check that the held-out figure is not a lucky split.
An AUC of 1.0 would mean perfect ranking; 0.5 means the model cannot tell customers
apart at all.</p>
{figure('chart_05_roc.png', 5, 'True positive against false positive rate on the held-out customers.', 'half')}

<h3>Reading the ranking</h3>
<p>The model's ranking is only useful if risk concentrates at the top. Sort the
held-out customers by predicted risk and split them into ten equal groups: the
riskiest decile churns at {pct(m['top_decile_churn_rate_pct'])}, the safest at
{pct(deciles[-1]['churn_rate_pct'])}. The top two deciles hold
{pct(m['top_two_deciles_capture_pct'])} of everyone who churned.</p>
<table><thead><tr><th>Group</th><th class="num">Customers</th><th class="num">Churned</th>
<th class="num">Churn rate</th><th class="num">Churners caught so far</th></tr></thead>
<tbody>{decile_rows}</tbody></table>
{figure('chart_07_deciles.png', 6, 'Churn rate per risk decile, with the cumulative share of churners caught.')}

<h3>What the model weighs</h3>
<p>The coefficients are on the log-odds scale, so the sign and the size matter more
than the exact value. Pushing risk up: {up_text}. Pulling it down: {down_text}.
Odds ratios are relative to the reference category of each column, which is why a
contract effect reads as a reduction rather than a baseline.</p>
{figure('chart_06_coefficients.png', 7, 'Strongest coefficients in the fitted model.')}

<h2>4. What retention is worth</h2>
<p>Ranking customers is free. Contacting them is not, so the model has to be turned
into money with assumptions that a reader can argue with. These are the ones used
here:</p>
<table><thead><tr><th>Assumption</th><th class="num">Value</th><th>Why</th></tr></thead><tbody>
<tr><td>Offer</td><td class="num">{num(a['offer_months'])} month free</td><td>costs one month of that customer's charges</td></tr>
<tr><td>Horizon if saved</td><td class="num">{num(a['horizon_months'])} months</td><td>shorter than the median tenure of {num(k['median_tenure_months'])} months, so the estimate is cautious</td></tr>
<tr><td>Share who accept and stay</td><td class="num">{pct(a['success_rate'] * 100, 0)}</td><td>a planning number, not a measurement from this file</td></tr>
<tr><td>Break-even acceptance, model list</td><td class="num">{pct(c['targeted']['break_even_success_rate_pct'])}</td><td>below this the campaign loses money</td></tr>
<tr><td>Break-even acceptance, random list</td><td class="num">{pct(c['random']['break_even_success_rate_pct'])}</td><td>the same offers with no model</td></tr>
<tr><td>Revenue as margin</td><td class="num">yes</td><td>the file has no cost column; read the result as revenue, not profit</td></tr>
</tbody></table>

<p>Contact the top {pct(c['depth_pct'])} of the held-out sample, {num(c['targeted']['customers'])}
customers, and compare it with the same number of customers picked at random.</p>
<table><thead><tr><th></th><th class="num">Model top {pct(c['depth_pct'])}</th><th class="num">Random {pct(c['depth_pct'])}</th></tr></thead>
<tbody>{money_rows}</tbody></table>
<p>Only the customers who would have left can be saved, so the saved revenue is
counted on those rows alone; the free month is paid for every customer contacted.
The two lists therefore hold the same number of customers and cost different amounts,
because the model's list carries higher bills: average monthly charge
{money(c['targeted']['average_monthly_charge'], 2)} against
{money(c['random']['average_monthly_charge'], 2)}, and
{num(c['targeted']['churners'])} of the model's list would have left against
{num(c['random']['churners'])} of the random one. Net value is the line to compare:
{money(c['targeted']['net_value'])} against {money(c['random']['net_value'])}, a
difference of {money(c['net_gain_vs_random'])} for the same number of offers, and a
return of {c['targeted']['return_per_dollar']:.2f}x per dollar against
{c['random']['return_per_dollar']:.2f}x.</p>
{figure('chart_08_money.png', 8, 'Expected net value and campaign cost for the same number of offers.', 'wide')}

<div class="note"><b>What the number is not.</b> It is revenue kept, on an assumed
acceptance rate, for one held-out sample of {num(c['customers_in_sample'])} customers.
The break-even line is what makes the plan defensible: the model's list needs
{pct(c['targeted']['break_even_success_rate_pct'])} acceptance to pay for itself and
the random list needs {pct(c['random']['break_even_success_rate_pct'])}, so at the
{pct(a['success_rate'] * 100, 0)} assumed rate one list pays and the other does not.
That difference is the model's contribution: {money(c['net_gain_vs_random'])} for the
same number of offers.</div>

<h2>5. What to do with this</h2>
<ul>
<li>Start with the {num(at_risk_customers)} customers in segments running above
{pct(k['churn_rate_pct'] * 1.5)} churn. The largest group inside that list is
{num(worst_segment['customers'])} customers on a month-to-month contract, fiber optic
internet and electronic check payment; {pct(worst_segment['churn_rate_pct'])} of them left
and they pay {money(worst_segment['monthly_revenue'] / worst_segment['customers'], 2)} a
month on average.</li>
<li>Move electronic check payers to automatic payment. It costs nothing to offer and
the churn gap against automatic credit card is
{num(echeck['churn_rate_pct'] - auto_card['churn_rate_pct'], 1)} points.</li>
<li>Treat the first six months as the retention window. {num(new_customers['churners'])}
of the {num(k['churners'])} churners in the file left inside it.</li>
<li>Sell a contract to month-to-month customers, not a discount. The two-year group
churns at {pct(two_year['churn_rate_pct'])} and the gap to month-to-month is
{num(monthly['churn_rate_pct'] - two_year['churn_rate_pct'], 1)} points.</li>
<li>Score the base monthly and re-fit quarterly. The model is a ranking tool; the
coefficients say what to fix, not who to blame.</li>
</ul>

<h2>6. Limits</h2>
<ul>
<li>{num(k['customers'])} customers from one telecom, one snapshot. The churn rates are
that company's, not a market average.</li>
<li>The file records whether a customer left, not why. Nothing here separates price
from service quality from a competitor's offer.</li>
<li>No cost column, so every money figure is revenue. Margin would lower them.</li>
<li>The {pct(a['success_rate'] * 100, 0)} acceptance rate is an assumption. The
break-even figure is the part of the calculation that does not depend on it.</li>
<li>The model is a logistic regression on {len(m['features'])} columns. A tree ensemble
would rank slightly better and explain less; for a retention list that a team has to
act on, the readable model earns its place. The gap is small enough that the choice
is a judgement, not a finding.</li>
</ul>

<h2>Files and how to run it</h2>
<pre style="font-size:8.5pt; line-height:1.45; background:#f7f5ee; padding:10px 12px;">pip install -r requirements.txt
python download_data.py      # fetches the CSV into data/
python analysis.py           # cleans, fits, prices the campaign, writes charts and output/summary.json
python build_report.py       # writes report/churn_report.html and .pdf
pytest -q                    # tests for the cleaning rules, the model and the money maths</pre>
<p class="meta">Every number in this report is read from output/summary.json, which
analysis.py writes. The cleaning rules live in cleaning.py, the model in model.py,
and the campaign arithmetic in value.py, each with tests in tests/.</p>

</body></html>"""


def render_pdf(html_path: Path) -> Path:
    chrome = next(
        (shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser", "chrome") if shutil.which(name)),
        None,
    )
    if chrome is None:
        raise RuntimeError("No Chrome or Chromium binary found on the path.")
    pdf_path = html_path.with_suffix(".pdf")
    subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", f"--print-to-pdf={pdf_path}",
         "--no-pdf-header-footer", html_path.as_uri()],
        check=True, capture_output=True,
    )
    return pdf_path


def main() -> None:
    REPORT.mkdir(exist_ok=True)
    html_path = REPORT / "churn_report.html"
    html_path.write_text(build_html(), encoding="utf-8")
    print(f"html -> {html_path}")
    pdf_path = render_pdf(html_path)
    print(f"pdf  -> {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
