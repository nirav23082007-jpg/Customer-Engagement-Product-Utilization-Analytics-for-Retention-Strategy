"""
Customer Engagement & Product Utilization Analytics for Retention Strategy
Streamlit dashboard. Uses the same definitions as the analysis notebook.

Run:  streamlit run app.py
Data: European_Bank.csv in the same folder (or upload it in the sidebar).
"""
import inspect

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Retention Analytics", layout="wide")

# Full-width charts and tables: newer Streamlit uses width="stretch", older uses use_container_width.
WIDE = ({"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters
        else {"use_container_width": True})

NAVY, RED, GREY = "#1F3A5F", "#C0392B", "#8A94A6"
CHURN_COLORS = {"Active": NAVY, "Inactive": RED}

# ----------------------------------------------------------------------------
# Data loading and validation
# ----------------------------------------------------------------------------
REQUIRED = ['CustomerId', 'Surname', 'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure',
            'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited']


def validate(df):
    """Return a list of problems found in the data (empty list = clean)."""
    problems = [f"Missing column: {c}" for c in REQUIRED if c not in df.columns]
    if problems:
        return problems
    for col in ['HasCrCard', 'IsActiveMember', 'Exited']:
        if not set(df[col].unique()) <= {0, 1}:
            problems.append(f"{col} must contain only 0 and 1")
    if not df['NumOfProducts'].between(1, 4).all():
        problems.append("NumOfProducts must be between 1 and 4")
    if df.isna().any().any():
        problems.append("The data contains missing values")
    return problems


@st.cache_data
def read_csv(source):
    return pd.read_csv(source)


# ----------------------------------------------------------------------------
# Locked definitions (identical to the notebook)
# ----------------------------------------------------------------------------
RSI_FINAL = dict(active=25, products={1: 10, 2: 50, 3: -30, 4: -30}, card=5, tenure=5)
RSI_BANDS = ['Critical (<40)', 'At risk (40-60)', 'Stable (60-80)', 'Strong (80+)']


def rsi(d, w=RSI_FINAL):
    raw = (d['IsActiveMember'] * w['active']
           + d['NumOfProducts'].map(w['products']).fillna(0)
           + d['HasCrCard'] * w['card']
           + d['Tenure'] / 10 * w['tenure'])
    lo = min(0, min(w['products'].values()))
    hi = w['active'] + max(w['products'].values()) + w['card'] + w['tenure']
    return (raw - lo) / (hi - lo) * 100


def rsi_band(score):
    return pd.cut(score, [-0.1, 40, 60, 80, 100.1], labels=RSI_BANDS)


def _rate(s):
    return float(s.mean()) if len(s) else np.nan


def engagement_retention_ratio(d):
    act = _rate(d.loc[d['IsActiveMember'] == 1, 'Exited'])
    ina = _rate(d.loc[d['IsActiveMember'] == 0, 'Exited'])
    ratio = ina / act if (act and not np.isnan(act)) else np.nan
    return {'churn_active': act, 'churn_inactive': ina, 'ratio': ratio}


def product_depth_index(d):
    t = d.groupby('NumOfProducts')['Exited'].agg(customers='count', churn_rate='mean')
    t['retention_rate'] = 1 - t['churn_rate']
    base = t.loc[1, 'retention_rate'] if 1 in t.index else np.nan
    t['depth_index'] = t['retention_rate'] / base
    return t


def high_balance_disengagement(d, threshold):
    prem = d[d['Balance'] >= threshold]
    if prem.empty:
        return {'premium': 0, 'rate': np.nan, 'churn_inactive': np.nan, 'churn_active': np.nan,
                'at_risk': 0, 'balance_at_risk': 0.0}
    ina = prem[prem['IsActiveMember'] == 0]
    return {'premium': len(prem),
            'rate': len(ina) / len(prem),
            'churn_inactive': _rate(ina['Exited']),
            'churn_active': _rate(prem.loc[prem['IsActiveMember'] == 1, 'Exited']),
            'at_risk': int((ina['Exited'] == 0).sum()),
            'balance_at_risk': float(ina.loc[ina['Exited'] == 0, 'Balance'].sum())}


def credit_card_stickiness(d):
    g = d.groupby('HasCrCard')['Exited'].mean()
    with_card, no_card = g.get(1, np.nan), g.get(0, np.nan)
    m = d.pivot_table(index=['IsActiveMember', 'NumOfProducts'], columns='HasCrCard',
                      values='Exited', aggfunc='mean')
    n = d.pivot_table(index=['IsActiveMember', 'NumOfProducts'], columns='HasCrCard',
                      values='Exited', aggfunc='count')
    adj = np.nan
    if {0, 1} <= set(m.columns):
        valid = m.dropna()
        if len(valid):
            adj = np.average(valid[0] - valid[1], weights=n.loc[valid.index].sum(axis=1)) * 100
    return {'with_card': with_card, 'no_card': no_card,
            'raw_gap_pp': (no_card - with_card) * 100, 'adjusted_gap_pp': adj}


def classify_profile(d, high_bal):
    """Four engagement profiles. First matching rule wins, so each customer has one profile."""
    out = np.where((d['IsActiveMember'] == 0) & (d['Balance'] >= high_bal), 'Inactive High-Balance',
          np.where((d['IsActiveMember'] == 1) & (d['NumOfProducts'] == 1), 'Active Low-Product',
          np.where(d['IsActiveMember'] == 1, 'Active Engaged', 'Inactive Disengaged')))
    return pd.Series(out, index=d.index)


@st.cache_resource
def fit_risk_model(df):
    """Logistic churn-risk model, same specification as the notebook (used only to rank at-risk customers)."""
    X = pd.get_dummies(
        df[['CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary', 'IsActiveMember',
            'HasCrCard', 'NumOfProducts', 'Geography', 'Gender']].astype({'NumOfProducts': 'category'}),
        drop_first=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, df['Exited'])
    return model, list(X.columns)


def score_risk(df):
    model, cols = fit_risk_model(df)
    X = pd.get_dummies(
        df[['CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary', 'IsActiveMember',
            'HasCrCard', 'NumOfProducts', 'Geography', 'Gender']].astype({'NumOfProducts': 'category'}),
        drop_first=True).reindex(columns=cols, fill_value=0)
    return model.predict_proba(X)[:, 1]


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


# ----------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------
st.sidebar.title("Filters")
uploaded = st.sidebar.file_uploader("Data file (optional)", type="csv",
                                    help="Leave empty to use European_Bank.csv from the app folder.")
try:
    raw = read_csv(uploaded) if uploaded is not None else read_csv("European_Bank.csv")
except FileNotFoundError:
    st.title("Retention Analytics")
    st.error("European_Bank.csv was not found. Put it in the same folder as app.py, "
             "or upload it from the sidebar.")
    st.stop()

problems = validate(raw)
if problems:
    st.title("Retention Analytics")
    st.error("The data file did not pass validation:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()

full = raw.copy()
HIGH_BAL = float(full.loc[full['Balance'] > 0, 'Balance'].quantile(0.75))   # fixed on the full data
full['EngagementProfile'] = classify_profile(full, HIGH_BAL)
full['RSI'] = rsi(full)
full['RSI_band'] = rsi_band(full['RSI'])
full['Activity'] = full['IsActiveMember'].map({0: 'Inactive', 1: 'Active'})

# ----------------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------------
engagement = st.sidebar.radio("Engagement status", ["All customers", "Active only", "Inactive only"])
products = st.sidebar.slider("Number of products", 1, 4, (1, 4))
bal_max = float(np.ceil(full['Balance'].max()))
balance = st.sidebar.slider("Balance range", 0.0, bal_max, (0.0, bal_max), step=1000.0, format="%.0f")
sal_min, sal_max = float(np.floor(full['EstimatedSalary'].min())), float(np.ceil(full['EstimatedSalary'].max()))
salary = st.sidebar.slider("Estimated salary range", sal_min, sal_max, (sal_min, sal_max),
                           step=1000.0, format="%.0f")
geo = st.sidebar.multiselect("Geography", sorted(full['Geography'].unique()),
                             default=sorted(full['Geography'].unique()))

view = full[
    full['NumOfProducts'].between(*products)
    & full['Balance'].between(*balance)
    & full['EstimatedSalary'].between(*salary)
    & full['Geography'].isin(geo)
]
if engagement == "Active only":
    view = view[view['IsActiveMember'] == 1]
elif engagement == "Inactive only":
    view = view[view['IsActiveMember'] == 0]

st.sidebar.markdown("---")
st.sidebar.caption(f"{len(view):,} of {len(full):,} customers match the filters.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("Customer engagement and retention")
st.caption("How customer behavior, not demographics, relates to churn. "
           "Relationship Strength Index (RSI) and all KPIs follow the definitions in the analysis notebook.")

if view.empty:
    st.warning("No customers match the current filters. Widen the ranges in the sidebar.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Engagement vs churn", "Product utilization",
                                  "High-value disengaged customers", "Retention strength"])

# ----------------------------------------------------------------------------
# Tab 1: Engagement vs churn
# ----------------------------------------------------------------------------
with tab1:
    err = engagement_retention_ratio(view)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers in view", f"{len(view):,}")
    c2.metric("Churn rate", pct(view['Exited'].mean()))
    c3.metric("Churn: inactive vs active", f"{pct(err['churn_inactive'])} vs {pct(err['churn_active'])}")
    c4.metric("Engagement Retention Ratio",
              "n/a" if np.isnan(err['ratio']) else f"{err['ratio']:.2f}x",
              help="Inactive churn rate divided by active churn rate. Above 1 means inactive customers leave more often.")

    left, right = st.columns(2)
    prof = (view.groupby('EngagementProfile')
                .agg(customers=('CustomerId', 'count'), churn_rate=('Exited', 'mean'))
                .reset_index().sort_values('churn_rate', ascending=False))
    fig = px.bar(prof, x='churn_rate', y='EngagementProfile', orientation='h',
                 text=prof['churn_rate'].map(lambda v: f"{v:.1%}"),
                 title="Churn rate by engagement profile",
                 color_discrete_sequence=[NAVY])
    fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None, xaxis_title="Churn rate", yaxis_autorange="reversed")
    left.plotly_chart(fig, **WIDE)

    act = (view.groupby('Activity')
               .agg(customers=('CustomerId', 'count'), churn_rate=('Exited', 'mean')).reset_index())
    fig = px.bar(act, x='Activity', y='churn_rate', color='Activity', color_discrete_map=CHURN_COLORS,
                 text=act['churn_rate'].map(lambda v: f"{v:.1%}"), title="Churn rate: active vs inactive")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn rate", xaxis_title=None, showlegend=False)
    right.plotly_chart(fig, **WIDE)

    prof['share'] = prof['customers'] / len(view)
    st.dataframe(prof.rename(columns={'EngagementProfile': 'Profile', 'customers': 'Customers',
                                      'churn_rate': 'Churn rate', 'share': 'Share of view'})
                     .style.format({'Churn rate': '{:.1%}', 'Share of view': '{:.1%}', 'Customers': '{:,}'}),
                 hide_index=True, **WIDE)
    st.caption(f"Profile rules: Inactive High-Balance means inactive with balance of at least {HIGH_BAL:,.0f} "
               "(75th percentile of non-zero balances). Active Low-Product means active with one product. "
               "Each customer belongs to one profile; the first matching rule applies.")

# ----------------------------------------------------------------------------
# Tab 2: Product utilization
# ----------------------------------------------------------------------------
with tab2:
    pdx = product_depth_index(view)
    single = view[view['NumOfProducts'] == 1]['Exited']
    multi = view[view['NumOfProducts'] >= 2]['Exited']
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn, single-product", pct(_rate(single)))
    c2.metric("Churn, multi-product (2+)", pct(_rate(multi)))
    cc = credit_card_stickiness(view)
    c3.metric("Credit Card Stickiness (gap)",
              "n/a" if np.isnan(cc['raw_gap_pp']) else f"{cc['raw_gap_pp']:+.1f} pp",
              help="Churn without a card minus churn with a card, in percentage points. "
                   "Positive means card holders churn less. Close to zero means the card has little effect.")

    left, right = st.columns(2)
    p = pdx.reset_index()
    fig = px.bar(p, x='NumOfProducts', y='churn_rate', text=p['churn_rate'].map(lambda v: f"{v:.1%}"),
                 title="Churn rate by number of products", color_discrete_sequence=[NAVY])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn rate", xaxis_title="Number of products",
                      xaxis=dict(dtick=1))
    left.plotly_chart(fig, **WIDE)

    cross = (view.groupby(['NumOfProducts', 'Activity'])['Exited'].mean().reset_index())
    fig = px.bar(cross, x='NumOfProducts', y='Exited', color='Activity', barmode='group',
                 color_discrete_map=CHURN_COLORS, title="Churn by products, split by activity")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn rate", xaxis_title="Number of products",
                      xaxis=dict(dtick=1))
    right.plotly_chart(fig, **WIDE)

    st.subheader("Product Depth Index")
    st.dataframe(pdx.rename(columns={'customers': 'Customers', 'churn_rate': 'Churn rate',
                                     'retention_rate': 'Retention rate', 'depth_index': 'Depth index'})
                    .style.format({'Customers': '{:,}', 'Churn rate': '{:.1%}',
                                   'Retention rate': '{:.1%}', 'Depth index': '{:.2f}'}),
                 **WIDE)
    st.caption("Depth index is retention relative to single-product customers. Above 1 retains better; "
               "below 1 retains worse. Retention peaks at two products and collapses at three or more, "
               "so more products is not automatically better.")

# ----------------------------------------------------------------------------
# Tab 3: High-value disengaged customers
# ----------------------------------------------------------------------------
with tab3:
    st.write("Customers with a high balance who are inactive but have not left yet. "
             "These are the accounts to contact first.")
    thr = st.slider("High-balance threshold (premium customers)", 0.0, bal_max, float(round(HIGH_BAL, 0)),
                    step=1000.0, format="%.0f",
                    help="Default is the 75th percentile of non-zero balances used in the notebook.")
    hb = high_balance_disengagement(view, thr)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Premium customers", f"{hb['premium']:,}")
    c2.metric("High-Balance Disengagement Rate", pct(hb['rate']),
              help="Share of premium customers who are inactive.")
    c3.metric("At-risk customers", f"{hb['at_risk']:,}",
              help="Premium, inactive and not yet churned.")
    c4.metric("Balance at risk", f"{hb['balance_at_risk']:,.0f}")
    st.caption(f"Premium churn: inactive {pct(hb['churn_inactive'])} vs active {pct(hb['churn_active'])}.")

    risk_df = view.copy()
    risk_df['ChurnRisk'] = score_risk(full).take(
        full.index.get_indexer(view.index)) if len(view) else []
    at_risk = risk_df[(risk_df['Balance'] >= thr) & (risk_df['IsActiveMember'] == 0)
                      & (risk_df['Exited'] == 0)].sort_values('ChurnRisk', ascending=False)

    if at_risk.empty:
        st.info("No at-risk premium customers under the current filters and threshold. "
                "Lower the threshold or widen the sidebar filters.")
    else:
        fig = px.scatter(at_risk, x='EstimatedSalary', y='Balance', color='ChurnRisk',
                         color_continuous_scale=["#9FB3C8", RED], hover_data=['CustomerId', 'Geography', 'Age'],
                         title="At-risk premium customers: salary vs balance, shaded by churn risk")
        fig.update_layout(xaxis_title="Estimated salary", yaxis_title="Balance",
                          coloraxis_colorbar_title="Churn risk")
        st.plotly_chart(fig, **WIDE)

        if len(at_risk) > 5:
            top_n = st.slider("Rows to show", 5, min(200, len(at_risk)), min(25, len(at_risk)))
        else:
            top_n = len(at_risk)
        table = at_risk[['CustomerId', 'Surname', 'Geography', 'Age', 'Tenure', 'Balance',
                         'EstimatedSalary', 'NumOfProducts', 'HasCrCard', 'RSI', 'ChurnRisk']].head(top_n)
        st.dataframe(table.style.format({'Balance': '{:,.0f}', 'EstimatedSalary': '{:,.0f}',
                                         'RSI': '{:.0f}', 'ChurnRisk': '{:.1%}'}),
                     hide_index=True, **WIDE)
        st.download_button("Download full at-risk list (CSV)",
                           at_risk.drop(columns=['Activity', 'RSI_band']).to_csv(index=False).encode(),
                           file_name="at_risk_premium_customers.csv", mime="text/csv")
        st.caption("Churn risk comes from a logistic regression on credit score, age, tenure, balance, salary, "
                   "activity, card, products, geography and gender. It ranks customers within this list; "
                   "treat it as a priority order, not a probability guarantee.")

    st.subheader("Balance vs activity")
    nz_median = float(full.loc[full['Balance'] > 0, 'Balance'].median())

    def band(b):
        return '1. Zero' if b == 0 else '2. Low' if b < nz_median else '3. Medium' if b < HIGH_BAL else '4. High'

    bb = view.assign(BalanceBand=view['Balance'].map(band))
    heat = bb.pivot_table(index='BalanceBand', columns='Activity', values='Exited', aggfunc='mean')
    fig = px.imshow(heat, text_auto=".1%", color_continuous_scale=["#EEF2F7", RED], aspect="auto",
                    title="Churn rate by balance band and activity")
    fig.update_layout(coloraxis_colorbar_title="Churn")
    st.plotly_chart(fig, **WIDE)
    st.caption("A high balance does not protect against churn: inactive customers leave at roughly twice "
               "the rate of active ones in every non-zero balance band.")

# ----------------------------------------------------------------------------
# Tab 4: Retention strength
# ----------------------------------------------------------------------------
with tab4:
    st.write("The Relationship Strength Index combines activity, product mix, card ownership and tenure "
             "into one 0-100 score. Higher means a stronger relationship.")
    band_tbl = (view.groupby('RSI_band', observed=True)
                    .agg(customers=('CustomerId', 'count'), churn_rate=('Exited', 'mean'), avg_rsi=('RSI', 'mean'))
                    .reindex(RSI_BANDS).dropna().reset_index())
    c1, c2, c3 = st.columns(3)
    c1.metric("Average RSI", f"{view['RSI'].mean():.0f}")
    c2.metric("Share in Strong band (80+)", pct((view['RSI_band'] == RSI_BANDS[3]).mean()))
    c3.metric("Share in Critical band (<40)", pct((view['RSI_band'] == RSI_BANDS[0]).mean()))

    left, right = st.columns(2)
    fig = px.bar(band_tbl, x='RSI_band', y='churn_rate', text=band_tbl['churn_rate'].map(lambda v: f"{v:.1%}"),
                 title="Churn rate by RSI band", color_discrete_sequence=[NAVY])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn rate", xaxis_title=None)
    left.plotly_chart(fig, **WIDE)

    bucket = view.assign(Bucket=pd.cut(view['RSI'], np.arange(0, 101, 10), include_lowest=True).astype(str))
    bk = bucket.groupby('Bucket').agg(customers=('CustomerId', 'count'), churn_rate=('Exited', 'mean')).reset_index()
    bk = bk[bk['customers'] >= 30]
    order = {s: i for i, s in enumerate(pd.cut(pd.Series(np.arange(0, 101, 10)), np.arange(0, 101, 10),
                                               include_lowest=True).astype(str).unique())}
    bk['o'] = bk['Bucket'].map(order)
    bk = bk.sort_values('o')
    fig = px.line(bk, x='Bucket', y='churn_rate', markers=True, title="Churn rate by RSI score (10-point buckets)",
                  color_discrete_sequence=[RED])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn rate", xaxis_title="RSI score")
    right.plotly_chart(fig, **WIDE)
    st.caption("Buckets with fewer than 30 customers are hidden because their churn rates are unreliable.")

    st.subheader("Sticky customers")
    sticky = ((view['IsActiveMember'] == 1) & (view['NumOfProducts'] == 2) & (view['HasCrCard'] == 1))
    s1, s2, s3 = st.columns(3)
    s1.metric("Sticky customers", f"{int(sticky.sum()):,}", help="Active, exactly 2 products, holds a credit card.")
    s2.metric("Churn, sticky", pct(_rate(view.loc[sticky, 'Exited'])))
    s3.metric("Churn, everyone else", pct(_rate(view.loc[~sticky, 'Exited'])))

    st.subheader("Score a customer")
    a, b, c, d = st.columns(4)
    in_active = a.selectbox("Active member", ["Yes", "No"]) == "Yes"
    in_prod = b.selectbox("Number of products", [1, 2, 3, 4], index=1)
    in_card = c.selectbox("Has credit card", ["Yes", "No"]) == "Yes"
    in_ten = d.slider("Tenure (years)", 0, 10, 5)
    one = pd.DataFrame({'IsActiveMember': [int(in_active)], 'NumOfProducts': [in_prod],
                        'HasCrCard': [int(in_card)], 'Tenure': [in_ten]})
    score = float(rsi(one).iloc[0])
    sband = rsi_band(pd.Series([score])).iloc[0]
    hist = full.loc[full['RSI_band'] == sband, 'Exited']
    st.metric("RSI score", f"{score:.0f} ({sband})")
    st.caption(f"In the full dataset, {pct(hist.mean())} of {len(hist):,} customers in this band churned.")

    with st.expander("How the RSI is calculated"):
        defs = pd.DataFrame({
            'Component': ['Active member', 'One product', 'Two products', 'Three or more products',
                          'Has credit card', 'Tenure (per 10 years)'],
            'Points': [RSI_FINAL['active'], RSI_FINAL['products'][1], RSI_FINAL['products'][2],
                       RSI_FINAL['products'][3], RSI_FINAL['card'], RSI_FINAL['tenure']]})
        st.dataframe(defs, hide_index=True, **WIDE)
        st.write("Raw points are rescaled to 0-100 (worst case = 0, best case = 100). "
                 "Bands: Critical below 40, At risk 40-60, Stable 60-80, Strong 80 and above. "
                 "Two products outweighs activity because 2-product inactive customers retain better than "
                 "1-product active customers. Credit card and tenure carry small weights because the data shows "
                 "little effect from either.")
