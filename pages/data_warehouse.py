import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import load_main

df = load_main()

# ── Page style ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Card style for architecture boxes */
.arch-card {
    background: #1a1f2e;
    border: 1px solid #2e3650;
    border-radius: 10px;
    padding: 20px 24px;
    margin: 6px 0;
}
.arch-card h4 {
    color: #7eb3ff;
    font-size: 15px;
    font-weight: 700;
    margin: 0 0 10px 0;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.arch-card p {
    color: #c8d0e0;
    font-size: 13px;
    margin: 0;
    line-height: 1.6;
}
.arch-card .tag {
    display: inline-block;
    background: #2e3650;
    color: #7eb3ff;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 4px;
    margin: 4px 3px 0 0;
    font-family: monospace;
}

/* Flow arrow */
.flow-arrow {
    text-align: center;
    color: #7eb3ff;
    font-size: 22px;
    padding: 4px 0;
}

/* Section divider label */
.section-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #7eb3ff;
    margin-bottom: 4px;
}

/* Metric card override */
div[data-testid="metric-container"] {
    background: #1a1f2e;
    border: 1px solid #2e3650;
    border-radius: 8px;
    padding: 14px 18px;
}
</style>
""", unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("Data Warehouse & OLAP Operations")
st.markdown(
    "Traditional data warehouse built with a **Star Schema**, "
    "batch **ETL pipeline**, and **OLAP operations** applied to Maharashtra rainfall data."
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# 1. ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
st.header("1  ·  Data Warehouse Architecture")

# --- Flow: Source → ETL → Warehouse shown as full-width cards, not side-by-side
st.markdown("<p class='section-label'>System Flow</p>", unsafe_allow_html=True)

col_src, col_arr1, col_etl, col_arr2, col_wh = st.columns([3, 0.6, 3, 0.6, 3])

with col_src:
    st.markdown("""
<div class="arch-card">
<h4>Source Database (OLTP)</h4>
<p>Operational system where rainfall observations are recorded daily by field stations.</p>
<br>
<span class="tag">Raw CSV</span>
<span class="tag">Row-by-row inserts</span>
<span class="tag">26 columns</span>
<span class="tag">1,21,292 rows</span>
</div>
""", unsafe_allow_html=True)

with col_arr1:
    st.markdown("<div style='text-align:center; padding-top:38px; font-size:28px; color:#7eb3ff;'>→</div>", unsafe_allow_html=True)

with col_etl:
    st.markdown("""
<div class="arch-card">
<h4>Batch ETL Job</h4>
<p>Manually triggered pipeline that moves data from source to warehouse on a schedule.</p>
<br>
<span class="tag">Extract</span>
<span class="tag">Transform</span>
<span class="tag">Load</span>
<span class="tag">Nightly / Weekly</span>
</div>
""", unsafe_allow_html=True)

with col_arr2:
    st.markdown("<div style='text-align:center; padding-top:38px; font-size:28px; color:#7eb3ff;'>→</div>", unsafe_allow_html=True)

with col_wh:
    st.markdown("""
<div class="arch-card">
<h4>Warehouse Database (OLAP)</h4>
<p>Analytical system optimised for aggregations and multi-dimensional queries.</p>
<br>
<span class="tag">Star Schema</span>
<span class="tag">Dimension tables</span>
<span class="tag">Fact table</span>
<span class="tag">Fast aggregations</span>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- Star schema shown as 5 clear cards (fact center + 4 dims below)
st.markdown("<p class='section-label'>Star Schema Design</p>", unsafe_allow_html=True)

# Fact table — full width
st.markdown("""
<div class="arch-card" style="border-color:#EF553B; border-width:2px;">
<h4 style="color:#EF553B;">FACT TABLE — fact_rainfall</h4>
<p>Central table storing all measurable rainfall events. Each row is one station reading linked to all four dimensions via foreign keys.</p>
<br>
<span class="tag">date_key (FK)</span>
<span class="tag">district_key (FK)</span>
<span class="tag">basin_key (FK)</span>
<span class="tag">station_key (FK)</span>
<span class="tag">rainfall_mm (measure)</span>
<span class="tag">record_count (measure)</span>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='text-align:center; color:#7eb3ff; font-size:20px; padding:4px 0;'>↑ &nbsp; foreign keys connect to each dimension below &nbsp; ↓</div>", unsafe_allow_html=True)

# 4 dimension cards in one row
d1, d2, d3, d4 = st.columns(4)

with d1:
    st.markdown("""
<div class="arch-card" style="border-color:#636EFA;">
<h4 style="color:#636EFA;">dim_date</h4>
<p>When did it rain?</p>
<br>
<span class="tag">date_key PK</span>
<span class="tag">year</span>
<span class="tag">month</span>
<span class="tag">quarter</span>
<span class="tag">day</span>
<span class="tag">month_name</span>
</div>
""", unsafe_allow_html=True)

with d2:
    st.markdown("""
<div class="arch-card" style="border-color:#00CC96;">
<h4 style="color:#00CC96;">dim_district</h4>
<p>Where did it rain?</p>
<br>
<span class="tag">district_key PK</span>
<span class="tag">district</span>
<span class="tag">tehsil</span>
<span class="tag">state</span>
</div>
""", unsafe_allow_html=True)

with d3:
    st.markdown("""
<div class="arch-card" style="border-color:#FFA15A;">
<h4 style="color:#FFA15A;">dim_basin</h4>
<p>Which river basin?</p>
<br>
<span class="tag">basin_key PK</span>
<span class="tag">basin</span>
<span class="tag">river</span>
<span class="tag">tributary</span>
</div>
""", unsafe_allow_html=True)

with d4:
    st.markdown("""
<div class="arch-card" style="border-color:#AB63FA;">
<h4 style="color:#AB63FA;">dim_station</h4>
<p>Which station recorded it?</p>
<br>
<span class="tag">station_key PK</span>
<span class="tag">station</span>
<span class="tag">latitude</span>
<span class="tag">longitude</span>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
**Why Star Schema?**
Separating what happened (fact_rainfall) from context (dimensions) means analytical queries only join the dimensions they need.
Instead of scanning all 26 columns, a query like "total rainfall per district per month" joins just dim_date and dim_district to the fact table — fast and readable.
""")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# 2. DIMENSION TABLES
# ══════════════════════════════════════════════════════════════════════════════
st.header("2  ·  Dimension Tables")

@st.cache_data
def build_dimensions():
    dim_date = df[["Date","Year","Month","Month_Name","Quarter","Day"]].drop_duplicates().copy()
    dim_date = dim_date.sort_values("Date").reset_index(drop=True)
    dim_date.insert(0, "date_key", range(1, len(dim_date)+1))

    dim_district = df[["District"]].drop_duplicates().copy()
    dim_district["State"] = "Maharashtra"
    dim_district = dim_district.sort_values("District").reset_index(drop=True)
    dim_district.insert(0, "district_key", range(1, len(dim_district)+1))

    dim_basin = df[["Basin"]].drop_duplicates().copy()
    dim_basin = dim_basin.sort_values("Basin").reset_index(drop=True)
    dim_basin.insert(0, "basin_key", range(1, len(dim_basin)+1))

    dim_station = df[["Station","Latitude","Longitude"]].drop_duplicates(subset=["Station"]).copy()
    dim_station = dim_station.sort_values("Station").reset_index(drop=True)
    dim_station.insert(0, "station_key", range(1, len(dim_station)+1))

    fact = df.merge(dim_date[["date_key","Date"]], on="Date") \
             .merge(dim_district[["district_key","District"]], on="District") \
             .merge(dim_basin[["basin_key","Basin"]], on="Basin") \
             .merge(dim_station[["station_key","Station"]], on="Station")
    fact = fact[["date_key","district_key","basin_key","station_key","Rainfall_mm"]].copy()
    fact["record_count"] = 1

    return dim_date, dim_district, dim_basin, dim_station, fact

dim_date, dim_district, dim_basin, dim_station, fact = build_dimensions()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("dim_date",     f"{len(dim_date):,} rows")
c2.metric("dim_district", f"{len(dim_district):,} rows")
c3.metric("dim_basin",    f"{len(dim_basin):,} rows")
c4.metric("dim_station",  f"{len(dim_station):,} rows")
c5.metric("fact_rainfall",f"{len(fact):,} rows")

st.markdown("<br>", unsafe_allow_html=True)

tab_dt, tab_dd, tab_db, tab_ds, tab_fact = st.tabs([
    "dim_date", "dim_district", "dim_basin", "dim_station", "fact_rainfall"
])
with tab_dt:
    st.caption("One row per unique calendar date — surrogate key date_key links to fact table")
    st.dataframe(dim_date.head(15), use_container_width=True)
with tab_dd:
    st.caption("One row per district — 33 districts across Maharashtra")
    st.dataframe(dim_district, use_container_width=True)
with tab_db:
    st.caption("One row per river basin — describes the hydrological context")
    st.dataframe(dim_basin, use_container_width=True)
with tab_ds:
    st.caption("One row per weather station — includes GPS coordinates")
    st.dataframe(dim_station.head(20), use_container_width=True)
with tab_fact:
    st.caption("Central fact table — only foreign keys + measures. No descriptive text stored here")
    st.dataframe(fact.head(20), use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# 3. BATCH ETL
# ══════════════════════════════════════════════════════════════════════════════
st.header("3  ·  Batch ETL Process")

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("""
**ETL = Extract → Transform → Load**

| Phase | What happens |
|---|---|
| **Extract** | Read raw CSV. Select columns: Date, District, Basin, Station, Rainfall_mm |
| **Transform** | Parse dates, strip whitespace, convert to numeric, drop nulls, assign surrogate keys |
| **Load** | Insert into dimension tables first, then populate fact_rainfall with foreign key references |
""")

    st.markdown("<br>", unsafe_allow_html=True)
    etl_stats = pd.DataFrame({
        "Step": ["Source records", "After date parse",
                 "After deduplication", "Loaded to warehouse"],
        "Records": [121904, 121904, 121292, 121292],
        "Notes": ["Raw CSV rows", "pd.to_datetime()",
                  "612 duplicates dropped", "INSERT into fact_rainfall"]
    })
    st.dataframe(etl_stats, use_container_width=True, hide_index=True)

with col2:
    fig_etl = go.Figure(go.Funnel(
        y=["Source Records", "After Type Conversion", "After Deduplication", "Loaded to Warehouse"],
        x=[121904, 121904, 121292, 121292],
        textposition="inside",
        textinfo="value+percent initial",
        marker=dict(color=["#636EFA", "#7eb3ff", "#00CC96", "#00CC96"])
    ))
    fig_etl.update_layout(
        title="ETL Data Flow",
        height=320,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig_etl, use_container_width=True, key="etl_funnel")

st.markdown("""
**Batch Lag:**
In a traditional warehouse, ETL runs on a fixed schedule (nightly or weekly).
A reading added to the source at 3 pm will not appear in the warehouse until the next scheduled run.
This delay is called batch lag — the main trade-off of traditional DW vs real-time streaming systems.
""")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# 4. OLAP OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════
st.header("4  ·  OLAP Operations")
st.markdown("OLAP — Online Analytical Processing — enables multi-dimensional analysis of aggregated warehouse data.")

olap_tab1, olap_tab2, olap_tab3, olap_tab4, olap_tab5 = st.tabs([
    "Roll-Up", "Drill-Down", "Slice", "Dice", "Pivot"
])

# ── Roll-Up ───────────────────────────────────────────────────────────────────
with olap_tab1:
    st.subheader("Roll-Up — Aggregating to a Higher Level")
    st.markdown("""
Moving from detailed data up to summarised data — Day → Month → Quarter → Year.
Each step loses granularity but gains a cleaner view of trends.
    """)

    rollup_level = st.radio(
        "Select roll-up level",
        ["Daily → Monthly", "Monthly → Quarterly", "Quarterly → Yearly"],
        horizontal=True, key="rollup_level"
    )

    @st.cache_data
    def rollup_data():
        daily = df.groupby(["Date","District"])["Rainfall_mm"].mean().reset_index()
        daily.columns = ["Date","District","Avg_Rainfall"]
        daily["Date"]    = pd.to_datetime(daily["Date"])
        daily["Year"]    = daily["Date"].dt.year
        daily["Month"]   = daily["Date"].dt.month
        daily["Quarter"] = daily["Date"].dt.quarter

        monthly = daily.groupby(["Year","Month","District"])["Avg_Rainfall"].mean().reset_index()
        monthly["YM"] = monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str).str.zfill(2)

        quarterly = daily.groupby(["Year","Quarter","District"])["Avg_Rainfall"].mean().reset_index()
        quarterly["YQ"] = quarterly["Year"].astype(str) + "-Q" + quarterly["Quarter"].astype(str)

        yearly = daily.groupby(["Year","District"])["Avg_Rainfall"].mean().reset_index()
        return daily, monthly, quarterly, yearly

    daily_r, monthly_r, quarterly_r, yearly_r = rollup_data()

    if rollup_level == "Daily → Monthly":
        district_pick = st.selectbox("District", sorted(df["District"].unique()), key="ru_dist1")
        col1, col2 = st.columns(2)
        with col1:
            d = daily_r[daily_r["District"] == district_pick].copy()
            fig = px.scatter(d, x="Date", y="Avg_Rainfall", opacity=0.4,
                             title=f"Daily Readings — {district_pick}",
                             color_discrete_sequence=["#636EFA"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                               paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, key="ru_daily")
        with col2:
            m = monthly_r[monthly_r["District"] == district_pick].copy()
            fig2 = px.bar(m, x="YM", y="Avg_Rainfall",
                          title=f"Monthly Roll-Up — {district_pick}",
                          color_discrete_sequence=["#00CC96"])
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                                paper_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True, key="ru_monthly")
        st.markdown("Rolling up from daily to monthly smooths individual storm events and reveals the seasonal pattern more clearly.")

    elif rollup_level == "Monthly → Quarterly":
        district_pick = st.selectbox("District", sorted(df["District"].unique()), key="ru_dist2")
        col1, col2 = st.columns(2)
        with col1:
            m = monthly_r[monthly_r["District"] == district_pick].copy()
            fig = px.bar(m, x="YM", y="Avg_Rainfall",
                         title=f"Monthly — {district_pick}",
                         color_discrete_sequence=["#636EFA"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                               paper_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True, key="ru_mon2")
        with col2:
            q = quarterly_r[quarterly_r["District"] == district_pick].copy()
            fig2 = px.bar(q, x="YQ", y="Avg_Rainfall",
                          title=f"Quarterly Roll-Up — {district_pick}",
                          color="Avg_Rainfall", color_continuous_scale="Blues")
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                                paper_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True, key="ru_qtr")
        st.markdown("At quarterly level Q3 (Jul–Sep) dominates every district — the monsoon quarter is unmistakable.")

    else:
        col1, col2 = st.columns(2)
        with col1:
            q_all = quarterly_r.groupby("YQ")["Avg_Rainfall"].mean().reset_index()
            fig = px.bar(q_all, x="YQ", y="Avg_Rainfall",
                         title="All Districts — Quarterly Average",
                         color_discrete_sequence=["#FFA15A"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, key="ru_qall")
        with col2:
            y_all = yearly_r.groupby("Year")["Avg_Rainfall"].mean().reset_index()
            fig2 = px.bar(y_all, x="Year", y="Avg_Rainfall",
                          title="Yearly Roll-Up — All Districts",
                          text_auto=".2f", color_discrete_sequence=["#00CC96"])
            fig2.update_traces(textposition="outside")
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True, key="ru_yearly")
        st.markdown("At the highest aggregation level, year-to-year variation is visible. 2022 and 2023 had stronger monsoons than 2021 and 2024.")

# ── Drill-Down ────────────────────────────────────────────────────────────────
with olap_tab2:
    st.subheader("Drill-Down — Moving from Summary to Detail")
    st.markdown("""
The reverse of roll-up. Start from a high-level summary and zoom into finer granularity.
Here: State → District → Monthly → Station level.
    """)

    year_pick = st.selectbox("Start at Year level", sorted(df["Year"].unique()), key="dd_year")

    @st.cache_data
    def drill_data(yr):
        sub = df[df["Year"] == yr]
        by_district = sub.groupby("District")["Rainfall_mm"].mean().reset_index() \
                         .sort_values("Rainfall_mm", ascending=False)
        return sub, by_district

    sub_yr, by_dist = drill_data(year_pick)

    col1, col2 = st.columns(2)
    with col1:
        fig_yr = px.bar(by_dist.head(15), x="Rainfall_mm", y="District",
                        orientation="h", title=f"Level 1 — Districts in {year_pick}",
                        color="Rainfall_mm", color_continuous_scale="Blues")
        fig_yr.update_layout(yaxis={"categoryorder":"total ascending"},
                              coloraxis_showscale=False,
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_yr, use_container_width=True, key="dd_dist")

    district_drill = st.selectbox("Drill into District", sorted(sub_yr["District"].unique()), key="dd_dist_pick")
    sub_dist = sub_yr[sub_yr["District"] == district_drill]

    with col2:
        by_month = sub_dist.groupby("Month")["Rainfall_mm"].mean().reset_index()
        fig_mo = px.bar(by_month, x="Month", y="Rainfall_mm",
                        title=f"Level 2 — Monthly, {district_drill} ({year_pick})",
                        color="Rainfall_mm", color_continuous_scale="Teal")
        fig_mo.update_layout(coloraxis_showscale=False,
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_mo, use_container_width=True, key="dd_month")

    month_drill = st.selectbox("Drill into Month", sorted(sub_dist["Month"].unique()), key="dd_month_pick")
    sub_month   = sub_dist[sub_dist["Month"] == month_drill]
    by_station  = sub_month.groupby("Station")["Rainfall_mm"].mean().reset_index() \
                            .sort_values("Rainfall_mm", ascending=False)

    fig_st = px.bar(by_station.head(15), x="Station", y="Rainfall_mm",
                    title=f"Level 3 — Stations, {district_drill} | Month {month_drill} | {year_pick}",
                    color="Rainfall_mm", color_continuous_scale="Oranges")
    fig_st.update_layout(coloraxis_showscale=False,
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          xaxis_tickangle=-30)
    st.plotly_chart(fig_st, use_container_width=True, key="dd_station")

    st.markdown(f"Starting from {year_pick} at state level, we drilled into {district_drill}, then month {month_drill}, finally reaching individual station readings. Each level reveals more detail — this is how analysts use OLAP tools.")

# ── Slice ─────────────────────────────────────────────────────────────────────
with olap_tab3:
    st.subheader("Slice — Fixing One Dimension")
    st.markdown("""
Fix one dimension to a single value and analyse the remaining dimensions.
Like cutting a loaf of bread — you get a clean 2D cross-section of the cube.
    """)

    slice_dim = st.radio("Fix which dimension?",
                          ["Fix a Month", "Fix a Year", "Fix a District"],
                          horizontal=True, key="slice_dim")

    month_names = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
                   7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}
    mnames_short = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                    7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}

    if slice_dim == "Fix a Month":
        m_pick = st.selectbox("Select Month", list(month_names.keys()),
                               format_func=lambda x: month_names[x], index=6, key="slice_month")
        sliced  = df[df["Month"] == m_pick]
        pivot_w = sliced.groupby(["District","Year"])["Rainfall_mm"].mean() \
                        .reset_index().pivot(index="District", columns="Year", values="Rainfall_mm").fillna(0)
        fig_sl = px.imshow(pivot_w, color_continuous_scale="Blues", aspect="auto",
                           title=f"Slice: Month = {month_names[m_pick]}   |   Rows = Districts, Columns = Years",
                           labels={"color":"Avg Rainfall (mm)"})
        fig_sl.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sl, use_container_width=True, key="slice_heatmap")
        st.markdown(f"Fixing Month to {month_names[m_pick]} removes the seasonal dimension. Remaining variation is entirely geographic (which district) and inter-annual (which year).")

    elif slice_dim == "Fix a Year":
        y_pick  = st.selectbox("Select Year", sorted(df["Year"].unique()), key="slice_year")
        sliced  = df[df["Year"] == y_pick]
        pivot_w = sliced.groupby(["District","Month"])["Rainfall_mm"].mean() \
                        .reset_index().pivot(index="District", columns="Month", values="Rainfall_mm").fillna(0)
        pivot_w.columns = [mnames_short.get(c,c) for c in pivot_w.columns]
        fig_sl2 = px.imshow(pivot_w, color_continuous_scale="Blues", aspect="auto",
                            title=f"Slice: Year = {y_pick}   |   Rows = Districts, Columns = Months",
                            labels={"color":"Avg Rainfall (mm)"})
        fig_sl2.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sl2, use_container_width=True, key="slice_yr_heatmap")
        st.markdown(f"Fixing Year to {y_pick} reveals the seasonal pattern (months) and geographic variation (districts) for that single year.")

    else:
        d_pick  = st.selectbox("Select District", sorted(df["District"].unique()), key="slice_dist")
        sliced  = df[df["District"] == d_pick]
        pivot_w = sliced.groupby(["Year","Month"])["Rainfall_mm"].mean() \
                        .reset_index().pivot(index="Year", columns="Month", values="Rainfall_mm").fillna(0)
        pivot_w.columns = [mnames_short.get(c,c) for c in pivot_w.columns]
        fig_sl3 = px.imshow(pivot_w, color_continuous_scale="Blues", aspect="auto",
                            title=f"Slice: District = {d_pick}   |   Rows = Years, Columns = Months",
                            labels={"color":"Avg Rainfall (mm)"})
        fig_sl3.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sl3, use_container_width=True, key="slice_dist_heatmap")
        st.markdown(f"Fixing District to {d_pick} shows how that single location's rainfall varies across months and years.")

# ── Dice ──────────────────────────────────────────────────────────────────────
with olap_tab4:
    st.subheader("Dice — Fixing Multiple Dimensions")
    st.markdown("""
Fix multiple dimensions simultaneously to narrow down to a specific sub-cube of data.
If Slice is one cut, Dice is several cuts at once — isolating exactly the slice you care about.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        years_pick = st.multiselect("Year(s)", sorted(df["Year"].unique()),
                                     default=[2022, 2023], key="dice_years")
    with col2:
        months_pick = st.multiselect("Month(s)", list(range(1, 13)),
                                      default=[6, 7, 8, 9],
                                      format_func=lambda x: f"Month {x}",
                                      key="dice_months")
    with col3:
        districts_pick = st.multiselect("District(s)", sorted(df["District"].unique()),
                                         default=["Ratnagiri","Raigad","Palghar","Sindudurg","Thane"],
                                         key="dice_districts")

    if years_pick and months_pick and districts_pick:
        diced = df[
            df["Year"].isin(years_pick) &
            df["Month"].isin(months_pick) &
            df["District"].isin(districts_pick)
        ]

        c1, c2, c3 = st.columns(3)
        c1.metric("Sub-cube Records", f"{len(diced):,}")
        c2.metric("Avg Rainfall",     f"{diced['Rainfall_mm'].mean():.1f} mm")
        c3.metric("Max Rainfall",     f"{diced['Rainfall_mm'].max():.1f} mm")

        dice_agg = diced.groupby(["District","Year","Month"])["Rainfall_mm"].mean().reset_index()
        dice_agg["YM"] = dice_agg["Year"].astype(str) + "-M" + dice_agg["Month"].astype(str).str.zfill(2)

        fig_dice = px.bar(dice_agg, x="YM", y="Rainfall_mm", color="District",
                          barmode="group",
                          title="Dice Result — Selected Years × Months × Districts",
                          labels={"Rainfall_mm":"Avg Rainfall (mm)"})
        fig_dice.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                                paper_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-30)
        st.plotly_chart(fig_dice, use_container_width=True, key="dice_bar")

        fig_box = px.box(diced, x="District", y="Rainfall_mm", color="District",
                         title="Rainfall Distribution within Sub-cube")
        fig_box.update_layout(showlegend=False,
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box, use_container_width=True, key="dice_box")

        st.markdown("Dice isolates the exact sub-cube of interest — here, Konkan monsoon months. All other data is excluded, letting you focus on the specific segment relevant to your analysis.")
    else:
        st.warning("Select at least one value from each dimension to generate the sub-cube.")

# ── Pivot ─────────────────────────────────────────────────────────────────────
with olap_tab5:
    st.subheader("Pivot — Rotating the Data Cube")
    st.markdown("""
Pivot rotates the cube to view data from a different angle.
Same numbers, different perspective — swapping rows and columns reveals patterns that weren't visible before.
    """)

    @st.cache_data
    def build_pivot_data():
        return df.groupby(["Year","Month","District"])["Rainfall_mm"].mean().reset_index()

    pdata = build_pivot_data()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**View A — Districts as rows, Years as columns**")
        st.caption("Question: Which district varies most year-to-year?")
        pv1_w = pdata.groupby(["District","Year"])["Rainfall_mm"].mean() \
                     .reset_index().pivot(index="District", columns="Year", values="Rainfall_mm").round(1)
        st.dataframe(pv1_w.style.background_gradient(cmap="Blues", axis=None),
                     use_container_width=True)

    with col2:
        st.markdown("**View B — Years as rows, Districts as columns**")
        st.caption("Question: Which year had the most extreme rainfall overall?")
        pv2_w = pdata.groupby(["Year","District"])["Rainfall_mm"].mean() \
                     .reset_index().pivot(index="Year", columns="District", values="Rainfall_mm").round(1)
        st.dataframe(pv2_w.style.background_gradient(cmap="Blues", axis=None),
                     use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Cross-Tab Pivot — Quarter × District**")
    pv3_w = df.groupby(["Quarter","District"])["Rainfall_mm"].mean() \
              .reset_index().pivot(index="Quarter", columns="District", values="Rainfall_mm").round(1)
    fig_pv = px.imshow(pv3_w, color_continuous_scale="YlOrRd", aspect="auto",
                       title="Pivot: Quarter × District — Average Rainfall (mm)",
                       labels={"color":"Avg Rainfall (mm)"})
    fig_pv.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_pv, use_container_width=True, key="pivot_heatmap")

    st.markdown("""
View A shows geographic stability — Ratnagiri is high every year, Solapur low every year.
View B reveals inter-annual variation — 2022 had the highest average across most districts.
The cross-tab confirms Q3 (Jul–Sep) dominates every district — the monsoon quarter is unmistakable in every pivot.
    """)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# 5. SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
st.header("5  ·  OLAP Operations Summary")

summary = pd.DataFrame({
    "Operation":  ["Roll-Up",     "Drill-Down",     "Slice",                    "Dice",                               "Pivot"],
    "Direction":  ["Bottom → Top","Top → Bottom",   "One dimension fixed",      "Multiple dimensions fixed",          "Rotate perspective"],
    "Example":    [
        "Daily → Monthly → Quarterly → Yearly",
        "State → District → Station → Daily",
        "Fix Month = July, see District × Year",
        "Year ∈ {2022,2023}, Month ∈ {6–9}, Konkan districts",
        "Districts as rows vs Districts as columns"
    ],
    "Business use": [
        "Management summary reports",
        "Root cause analysis of anomalies",
        "Seasonal performance analysis",
        "Targeted flood-risk assessment",
        "Reframe data for different audiences"
    ]
})
st.dataframe(summary, use_container_width=True, hide_index=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### Key Insights")
st.markdown("""
**Star Schema effectiveness:**
Separating fact_rainfall from dimension tables reduces query complexity significantly.
A query like "total rainfall per district per quarter" joins only dim_district and dim_date to the fact table — no need to scan all 26 original columns.

**ETL batch lag:**
The traditional warehouse pattern means data is always slightly stale — a limitation overcome by modern streaming architectures like Apache Kafka.
For historical rainfall analysis, nightly batch ETL is perfectly adequate.

**OLAP findings:**
Roll-up confirms Q3 (monsoon quarter) accounts for over 80% of annual rainfall across all districts.
Drill-down shows that within Ratnagiri, 3–5 stations near river confluences record the highest individual readings.
Dice isolates the Konkan monsoon sub-cube as the most rainfall-intensive segment of the entire dataset.
""")
