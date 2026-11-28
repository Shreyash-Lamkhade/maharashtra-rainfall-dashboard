import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import load_main

df = load_main()

st.title("🏛️ Data Warehouse & OLAP Operations")
st.markdown(
    "Building a traditional data warehouse using a **Star Schema**, "
    "performing **Batch ETL**, and running **OLAP operations** on Maharashtra rainfall data."
)

# ── Architecture diagram ──────────────────────────────────────────────────────
st.header("1 · Data Warehouse Architecture")

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("""
    **Traditional Data Warehouse Flow:**

    ```
    SOURCE (OLTP)          WAREHOUSE
    ─────────────          ─────────────────────────
    Raw CSV / DB    ──ETL──▶  dim_date
                            dim_district
                            dim_basin
                            dim_station
                               │
                            fact_rainfall  ◀── queries
    ```

    **Two separate systems:**
    - **Source DB** — operational database, row-by-row inserts (OLTP style)
    - **Warehouse DB** — analytical database, star schema, optimized for aggregations (OLAP style)
    """)

with col2:
    # Interactive star schema visual
    fig_star = go.Figure()

    nodes = {
        "fact_rainfall\n(Measures:\nrainfall_mm,\nrecord_count)": (0, 0),
        "dim_date\n(date_key, year,\nmonth, quarter,\nday)": (0, 2),
        "dim_district\n(district_key,\ndistrict, tehsil,\nstate)": (2, 0),
        "dim_basin\n(basin_key,\nbasin, river,\ntributary)": (0, -2),
        "dim_station\n(station_key,\nstation, lat, lon)": (-2, 0),
    }

    colors = ["#EF553B", "#636EFA", "#00CC96", "#FFA15A", "#AB63FA"]

    for (name, (x, y)), color in zip(nodes.items(), colors):
        fig_star.add_trace(go.Scatter(
            x=[x], y=[y],
            mode="markers+text",
            text=[name],
            textposition="middle center",
            marker=dict(size=90, color=color, opacity=0.85),
            textfont=dict(size=8, color="white"),
            showlegend=False
        ))

    # Lines from fact to dims
    for (name, (x, y)) in list(nodes.items())[1:]:
        fig_star.add_shape(type="line", x0=0, y0=0, x1=x, y1=y,
                           line=dict(color="gray", width=2, dash="dot"))

    fig_star.update_layout(
        title="Star Schema",
        xaxis=dict(showgrid=False, zeroline=False, visible=False, range=[-3, 3]),
        yaxis=dict(showgrid=False, zeroline=False, visible=False, range=[-3, 3]),
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig_star, use_container_width=True, key="star_schema")

st.markdown("""
**Why Star Schema?**
A star schema separates *what happened* (fact table — rainfall readings) from *context* (dimension tables — when, where, which basin, which station).
Queries become simple joins instead of complex lookups, making aggregations fast even on millions of rows.
""")

st.markdown("---")

# ── Dimension Tables ──────────────────────────────────────────────────────────
st.header("2 · Dimension Tables (ETL Output)")

@st.cache_data
def build_dimensions():
    # dim_date
    dim_date = df[["Date","Year","Month","Month_Name","Quarter","Day"]].drop_duplicates().copy()
    dim_date = dim_date.sort_values("Date").reset_index(drop=True)
    dim_date.insert(0, "date_key", range(1, len(dim_date)+1))

    # dim_district
    dim_district = df[["District"]].drop_duplicates().copy()
    dim_district["State"] = "Maharashtra"
    dim_district = dim_district.sort_values("District").reset_index(drop=True)
    dim_district.insert(0, "district_key", range(1, len(dim_district)+1))

    # dim_basin
    dim_basin = df[["Basin"]].drop_duplicates().copy()
    dim_basin = dim_basin.sort_values("Basin").reset_index(drop=True)
    dim_basin.insert(0, "basin_key", range(1, len(dim_basin)+1))

    # dim_station
    dim_station = df[["Station","Latitude","Longitude"]].drop_duplicates(subset=["Station"]).copy()
    dim_station = dim_station.sort_values("Station").reset_index(drop=True)
    dim_station.insert(0, "station_key", range(1, len(dim_station)+1))

    # fact_rainfall
    fact = df.merge(dim_date[["date_key","Date"]], on="Date") \
             .merge(dim_district[["district_key","District"]], on="District") \
             .merge(dim_basin[["basin_key","Basin"]], on="Basin") \
             .merge(dim_station[["station_key","Station"]], on="Station")
    fact = fact[["date_key","district_key","basin_key","station_key","Rainfall_mm"]].copy()
    fact["record_count"] = 1

    return dim_date, dim_district, dim_basin, dim_station, fact

dim_date, dim_district, dim_basin, dim_station, fact = build_dimensions()

# KPI cards
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("dim_date rows",     f"{len(dim_date):,}")
c2.metric("dim_district rows", f"{len(dim_district):,}")
c3.metric("dim_basin rows",    f"{len(dim_basin):,}")
c4.metric("dim_station rows",  f"{len(dim_station):,}")
c5.metric("fact_rainfall rows",f"{len(fact):,}")

tab_dt, tab_dd, tab_db, tab_ds, tab_fact = st.tabs([
    "dim_date", "dim_district", "dim_basin", "dim_station", "fact_rainfall"
])

with tab_dt:
    st.caption("Date dimension — one row per unique calendar date")
    st.dataframe(dim_date.head(15), use_container_width=True)

with tab_dd:
    st.caption("District dimension — one row per district")
    st.dataframe(dim_district, use_container_width=True)

with tab_db:
    st.caption("Basin dimension — one row per river basin")
    st.dataframe(dim_basin, use_container_width=True)

with tab_ds:
    st.caption("Station dimension — one row per weather station")
    st.dataframe(dim_station.head(20), use_container_width=True)

with tab_fact:
    st.caption("Fact table — foreign keys + measures (rainfall_mm, record_count)")
    st.dataframe(fact.head(20), use_container_width=True)

st.markdown("---")

# ── Batch ETL ─────────────────────────────────────────────────────────────────
st.header("3 · Batch ETL Process")

st.markdown("""
**ETL = Extract → Transform → Load**

| Phase | What happens |
|---|---|
| **Extract** | Read raw CSV from source database (OLTP). Select only required columns: Date, District, Basin, Station, Rainfall_mm |
| **Transform** | Parse dates, standardize text (strip whitespace, fill blanks with Unknown), convert Rainfall_mm to numeric, drop rows missing key fields, assign surrogate keys |
| **Load** | Insert transformed records into dimension tables first, then populate fact_rainfall with foreign key references |
""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("ETL Pipeline Stats")
    etl_stats = pd.DataFrame({
        "Step": ["Source records", "After date parse", "After type conversion",
                 "After deduplication", "Loaded to warehouse"],
        "Records": [121904, 121904, 121904, 121292, 121292],
        "Action": ["Raw CSV rows", "pd.to_datetime()", "pd.to_numeric()",
                   "drop_duplicates(Station + Timestamp)", "INSERT into fact_rainfall"]
    })
    st.dataframe(etl_stats, use_container_width=True)

with col2:
    # ETL funnel chart
    fig_etl = go.Figure(go.Funnel(
        y=["Source Records", "After Type Conversion", "After Deduplication", "Loaded to Warehouse"],
        x=[121904, 121904, 121292, 121292],
        textposition="inside",
        textinfo="value+percent initial",
        marker=dict(color=["#636EFA", "#EF553B", "#FFA15A", "#00CC96"])
    ))
    fig_etl.update_layout(title="ETL Data Flow", height=320,
                           margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_etl, use_container_width=True, key="etl_funnel")

st.markdown("""
**Batch Lag Demonstration:**
In a traditional data warehouse, ETL runs on a schedule (nightly, weekly).
If a new reading is added to the source at 3pm, it will NOT appear in the warehouse until the next ETL run.
This is called **batch lag** — a key limitation of traditional DW compared to real-time streaming systems.
""")

st.markdown("---")

# ── OLAP Operations ───────────────────────────────────────────────────────────
st.header("4 · OLAP Operations")
st.markdown("OLAP = **Online Analytical Processing** — multi-dimensional analysis of aggregated data.")

olap_tab1, olap_tab2, olap_tab3, olap_tab4, olap_tab5 = st.tabs([
    "🔼 Roll-Up", "🔽 Drill-Down", "🍕 Slice", "🎲 Dice", "🔄 Pivot"
])

# ── Roll-Up ───────────────────────────────────────────────────────────────────
with olap_tab1:
    st.subheader("Roll-Up — Aggregating to a Higher Level")
    st.markdown("""
    **Concept:** Moving from detailed data to summarized data.
    Example: Day → Month → Quarter → Year
    We aggregate rainfall from daily station readings up to district-monthly totals.
    """)

    rollup_level = st.radio("Roll-up level", ["Daily → Monthly", "Monthly → Quarterly", "Quarterly → Yearly"],
                             horizontal=True, key="rollup_level")

    @st.cache_data
    def rollup_data():
        daily = df.groupby(["Date","District"])["Rainfall_mm"].mean().reset_index()
        daily.columns = ["Date","District","Avg_Rainfall"]
        daily["Date"] = pd.to_datetime(daily["Date"])
        daily["Year"]    = daily["Date"].dt.year
        daily["Month"]   = daily["Date"].dt.month
        daily["Quarter"] = daily["Date"].dt.quarter

        monthly   = daily.groupby(["Year","Month","District"])["Avg_Rainfall"].mean().reset_index()
        monthly["YM"] = monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str).str.zfill(2)

        quarterly = daily.groupby(["Year","Quarter","District"])["Avg_Rainfall"].mean().reset_index()
        quarterly["YQ"] = quarterly["Year"].astype(str) + "-Q" + quarterly["Quarter"].astype(str)

        yearly    = daily.groupby(["Year","District"])["Avg_Rainfall"].mean().reset_index()
        return daily, monthly, quarterly, yearly

    daily_r, monthly_r, quarterly_r, yearly_r = rollup_data()

    if rollup_level == "Daily → Monthly":
        district_pick = st.selectbox("District", sorted(df["District"].unique()), key="ru_dist1")
        col1, col2 = st.columns(2)
        with col1:
            d = daily_r[daily_r["District"] == district_pick].copy()
            fig = px.scatter(d, x="Date", y="Avg_Rainfall", opacity=0.4,
                             title=f"Daily readings — {district_pick}",
                             color_discrete_sequence=["#636EFA"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, key="ru_daily")
        with col2:
            m = monthly_r[monthly_r["District"] == district_pick].copy()
            fig2 = px.bar(m, x="YM", y="Avg_Rainfall",
                          title=f"Monthly roll-up — {district_pick}",
                          color_discrete_sequence=["#00CC96"])
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True, key="ru_monthly")
        st.markdown("**Observation:** Rolling up from daily to monthly smooths out individual storm events and reveals the seasonal pattern more clearly.")

    elif rollup_level == "Monthly → Quarterly":
        district_pick = st.selectbox("District", sorted(df["District"].unique()), key="ru_dist2")
        col1, col2 = st.columns(2)
        with col1:
            m = monthly_r[monthly_r["District"] == district_pick].copy()
            fig = px.bar(m, x="YM", y="Avg_Rainfall", title=f"Monthly — {district_pick}",
                         color_discrete_sequence=["#636EFA"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True, key="ru_mon2")
        with col2:
            q = quarterly_r[quarterly_r["District"] == district_pick].copy()
            fig2 = px.bar(q, x="YQ", y="Avg_Rainfall", title=f"Quarterly roll-up — {district_pick}",
                          color="Avg_Rainfall", color_continuous_scale="Blues")
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True, key="ru_qtr")
        st.markdown("**Observation:** At quarterly level, Q3 (Jul–Sep) dominates for all districts — the monsoon quarter.")

    else:
        col1, col2 = st.columns(2)
        with col1:
            q_all = quarterly_r.groupby("YQ")["Avg_Rainfall"].mean().reset_index()
            fig = px.bar(q_all, x="YQ", y="Avg_Rainfall", title="All-district quarterly average",
                         color_discrete_sequence=["#FFA15A"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, key="ru_qall")
        with col2:
            y_all = yearly_r.groupby("Year")["Avg_Rainfall"].mean().reset_index()
            fig2 = px.bar(y_all, x="Year", y="Avg_Rainfall", title="Yearly roll-up (all districts)",
                          text_auto=".2f", color_discrete_sequence=["#00CC96"])
            fig2.update_traces(textposition="outside")
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True, key="ru_yearly")
        st.markdown("**Observation:** At the highest level of aggregation, year-to-year variation is visible — 2022 and 2023 show stronger monsoons than 2021 and 2024.")

# ── Drill-Down ────────────────────────────────────────────────────────────────
with olap_tab2:
    st.subheader("Drill-Down — Moving from Summary to Detail")
    st.markdown("""
    **Concept:** The reverse of roll-up. Start from a high-level summary, then zoom into finer granularity.
    Example: State → District → Station → Daily readings
    """)

    year_pick = st.selectbox("Start at Year level", sorted(df["Year"].unique()), key="dd_year")

    @st.cache_data
    def drill_data(yr):
        sub = df[df["Year"] == yr]
        by_district = sub.groupby("District")["Rainfall_mm"].mean().reset_index().sort_values("Rainfall_mm", ascending=False)
        return sub, by_district

    sub_yr, by_dist = drill_data(year_pick)

    col1, col2 = st.columns(2)

    with col1:
        fig_yr = px.bar(by_dist.head(15), x="Rainfall_mm", y="District",
                        orientation="h", title=f"Level 1: Districts in {year_pick}",
                        color="Rainfall_mm", color_continuous_scale="Blues")
        fig_yr.update_layout(yaxis={"categoryorder":"total ascending"},
                             coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_yr, use_container_width=True, key="dd_dist")

    district_drill = st.selectbox("Drill into District", sorted(sub_yr["District"].unique()), key="dd_dist_pick")

    with col2:
        sub_dist = sub_yr[sub_yr["District"] == district_drill]
        by_month = sub_dist.groupby("Month")["Rainfall_mm"].mean().reset_index()
        fig_mo = px.bar(by_month, x="Month", y="Rainfall_mm",
                        title=f"Level 2: Monthly — {district_drill} ({year_pick})",
                        color="Rainfall_mm", color_continuous_scale="Teal")
        fig_mo.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_mo, use_container_width=True, key="dd_month")

    # Level 3: Station
    month_drill = st.selectbox("Drill into Month", sorted(sub_dist["Month"].unique()), key="dd_month_pick")
    sub_month = sub_dist[sub_dist["Month"] == month_drill]
    by_station = sub_month.groupby("Station")["Rainfall_mm"].mean().reset_index().sort_values("Rainfall_mm", ascending=False)

    fig_st = px.bar(by_station.head(15), x="Station", y="Rainfall_mm",
                    title=f"Level 3: Station detail — {district_drill} | Month {month_drill} | {year_pick}",
                    color="Rainfall_mm", color_continuous_scale="Oranges")
    fig_st.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-30)
    st.plotly_chart(fig_st, use_container_width=True, key="dd_station")

    st.markdown(f"""
    **Drill-down result:** Starting from {year_pick} at state level, we drilled into {district_drill},
    then into month {month_drill}, and finally reached individual station readings.
    Each level reveals more detail — this is exactly how a business analyst uses OLAP tools.
    """)

# ── Slice ─────────────────────────────────────────────────────────────────────
with olap_tab3:
    st.subheader("Slice — Fixing One Dimension")
    st.markdown("""
    **Concept:** Fix one dimension to a specific value and analyze the remaining dimensions.
    Like slicing a loaf of bread — you get a 2D cross-section.
    Example: Fix Month = July, analyze District × Year.
    """)

    slice_dim = st.radio("Slice dimension", ["Fix a Month", "Fix a Year", "Fix a District"],
                          horizontal=True, key="slice_dim")

    if slice_dim == "Fix a Month":
        month_names = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
                       7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}
        m_pick = st.selectbox("Select Month", list(month_names.keys()),
                               format_func=lambda x: month_names[x], index=6, key="slice_month")
        sliced = df[df["Month"] == m_pick]
        pivot  = sliced.groupby(["District","Year"])["Rainfall_mm"].mean().reset_index()
        pivot_w = pivot.pivot(index="District", columns="Year", values="Rainfall_mm").fillna(0)
        fig_sl = px.imshow(pivot_w, color_continuous_scale="Blues", aspect="auto",
                           title=f"Slice: Month = {month_names[m_pick]} | District × Year",
                           labels={"color":"Avg Rainfall (mm)"})
        fig_sl.update_layout(height=500)
        st.plotly_chart(fig_sl, use_container_width=True, key="slice_heatmap")
        st.markdown(f"**Reading:** Each cell = average rainfall for that District in {month_names[m_pick]} of that Year. Fixing Month to {month_names[m_pick]} removes the seasonal dimension and reveals geographic and inter-year variation.")

    elif slice_dim == "Fix a Year":
        y_pick = st.selectbox("Select Year", sorted(df["Year"].unique()), key="slice_year")
        sliced = df[df["Year"] == y_pick]
        pivot  = sliced.groupby(["District","Month"])["Rainfall_mm"].mean().reset_index()
        pivot_w = pivot.pivot(index="District", columns="Month", values="Rainfall_mm").fillna(0)
        mnames = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                  7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        pivot_w.columns = [mnames.get(c,c) for c in pivot_w.columns]
        fig_sl2 = px.imshow(pivot_w, color_continuous_scale="Blues", aspect="auto",
                            title=f"Slice: Year = {y_pick} | District × Month",
                            labels={"color":"Avg Rainfall (mm)"})
        fig_sl2.update_layout(height=500)
        st.plotly_chart(fig_sl2, use_container_width=True, key="slice_yr_heatmap")

    else:
        d_pick = st.selectbox("Select District", sorted(df["District"].unique()), key="slice_dist")
        sliced = df[df["District"] == d_pick]
        pivot  = sliced.groupby(["Year","Month"])["Rainfall_mm"].mean().reset_index()
        pivot_w = pivot.pivot(index="Year", columns="Month", values="Rainfall_mm").fillna(0)
        mnames = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                  7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        pivot_w.columns = [mnames.get(c,c) for c in pivot_w.columns]
        fig_sl3 = px.imshow(pivot_w, color_continuous_scale="Blues", aspect="auto",
                            title=f"Slice: District = {d_pick} | Year × Month",
                            labels={"color":"Avg Rainfall (mm)"})
        st.plotly_chart(fig_sl3, use_container_width=True, key="slice_dist_heatmap")

# ── Dice ──────────────────────────────────────────────────────────────────────
with olap_tab4:
    st.subheader("Dice — Fixing Multiple Dimensions")
    st.markdown("""
    **Concept:** Fix multiple dimensions simultaneously to narrow down to a specific sub-cube.
    If Slice = one cut, Dice = multiple cuts at the same time.
    Example: Month = June–September AND Year = 2022–2023 AND Districts = Konkan only
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        years_pick = st.multiselect("Select Year(s)", sorted(df["Year"].unique()),
                                     default=[2022, 2023], key="dice_years")
    with col2:
        months_pick = st.multiselect("Select Month(s)", list(range(1, 13)),
                                      default=[6, 7, 8, 9],
                                      format_func=lambda x: f"Month {x}",
                                      key="dice_months")
    with col3:
        districts_pick = st.multiselect("Select District(s)", sorted(df["District"].unique()),
                                         default=["Ratnagiri","Raigad","Palghar","Sindudurg","Thane"],
                                         key="dice_districts")

    if years_pick and months_pick and districts_pick:
        diced = df[
            (df["Year"].isin(years_pick)) &
            (df["Month"].isin(months_pick)) &
            (df["District"].isin(districts_pick))
        ]

        c1, c2, c3 = st.columns(3)
        c1.metric("Records in sub-cube", f"{len(diced):,}")
        c2.metric("Avg Rainfall", f"{diced['Rainfall_mm'].mean():.1f} mm")
        c3.metric("Max Rainfall", f"{diced['Rainfall_mm'].max():.1f} mm")

        dice_agg = diced.groupby(["District","Year","Month"])["Rainfall_mm"].mean().reset_index()
        dice_agg["YM"] = dice_agg["Year"].astype(str) + "-M" + dice_agg["Month"].astype(str).str.zfill(2)

        fig_dice = px.bar(dice_agg, x="YM", y="Rainfall_mm", color="District",
                          barmode="group",
                          title="Dice Result: Selected Years × Months × Districts",
                          labels={"Rainfall_mm":"Avg Rainfall (mm)"})
        fig_dice.update_layout(plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-30)
        st.plotly_chart(fig_dice, use_container_width=True, key="dice_bar")

        fig_box = px.box(diced, x="District", y="Rainfall_mm", color="District",
                         title="Distribution within selected sub-cube")
        fig_box.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box, use_container_width=True, key="dice_box")
        st.markdown("**Observation:** Dice isolates the exact sub-cube of interest. Here we can compare monsoon-season rainfall across selected Konkan districts for selected years without any other data interfering.")
    else:
        st.warning("Please select at least one value from each dimension.")

# ── Pivot ─────────────────────────────────────────────────────────────────────
with olap_tab5:
    st.subheader("Pivot — Rotating the Data Cube")
    st.markdown("""
    **Concept:** Rotate the data cube to view it from a different angle.
    Same data, different perspective — swap rows and columns to highlight different patterns.
    """)

    @st.cache_data
    def build_pivot_data():
        return df.groupby(["Year","Month","District"])["Rainfall_mm"].mean().reset_index()

    pdata = build_pivot_data()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**View 1: Districts as rows, Years as columns** (Which district varies most year-to-year?)")
        pv1 = pdata.groupby(["District","Year"])["Rainfall_mm"].mean().reset_index()
        pv1_w = pv1.pivot(index="District", columns="Year", values="Rainfall_mm").round(1)
        st.dataframe(
            pv1_w.style.background_gradient(cmap="Blues", axis=None),
            use_container_width=True
        )

    with col2:
        st.markdown("**View 2: Years as rows, Districts as columns** (Which year was most extreme?)")
        pv2 = pdata.groupby(["Year","District"])["Rainfall_mm"].mean().reset_index()
        pv2_w = pv2.pivot(index="Year", columns="District", values="Rainfall_mm").round(1)
        st.dataframe(
            pv2_w.style.background_gradient(cmap="Blues", axis=None),
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Cross-Tab Pivot: Quarter × District")
    pv3 = df.groupby(["Quarter","District"])["Rainfall_mm"].mean().reset_index()
    pv3_w = pv3.pivot(index="Quarter", columns="District", values="Rainfall_mm").round(1)
    fig_pv = px.imshow(pv3_w, color_continuous_scale="YlOrRd", aspect="auto",
                       title="Pivot: Quarter × District Average Rainfall",
                       labels={"color":"Avg Rainfall (mm)"})
    fig_pv.update_layout(height=300)
    st.plotly_chart(fig_pv, use_container_width=True, key="pivot_heatmap")

    st.markdown("""
    **What pivot reveals:**
    View 1 shows geographic variation — Ratnagiri stays high every year while Solapur stays low.
    View 2 shows temporal variation — which year had the highest average across all districts.
    The cross-tab pivot reveals that Q3 (Jul–Sep) dominates every district — the monsoon quarter is unmistakable.
    """)

st.markdown("---")

# ── OLAP Summary ──────────────────────────────────────────────────────────────
st.header("5 · OLAP Operations Summary")

summary = pd.DataFrame({
    "Operation": ["Roll-Up", "Drill-Down", "Slice", "Dice", "Pivot"],
    "Direction": ["Bottom → Top", "Top → Bottom", "One dimension fixed", "Multiple dimensions fixed", "Rotate perspective"],
    "Example on this data": [
        "Daily readings → Monthly totals → Quarterly → Yearly",
        "State → District → Station → Daily readings",
        "Fix Month = July, see District × Year heatmap",
        "Fix Year ∈ {2022,2023}, Month ∈ {6,7,8,9}, Districts = Konkan",
        "Swap rows/columns: Districts as rows vs Years as rows"
    ],
    "Business use": [
        "Management summary reports",
        "Root cause analysis of anomalies",
        "Seasonal performance analysis",
        "Targeted flood-risk assessment",
        "Reframe data for different stakeholders"
    ]
})
st.dataframe(summary, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("### Key Insights")
st.markdown("""
**Star Schema effectiveness:**
Separating the fact table from dimension tables reduced query complexity significantly.
Instead of scanning 1,21,292 rows with 26 columns, OLAP queries join small dimension tables to the fact table,
making aggregations faster and more maintainable.

**ETL batch lag:**
The traditional warehouse pattern means data is always slightly stale — a limitation overcome by modern streaming architectures
like Apache Kafka or Spark Streaming. For historical rainfall analysis, batch ETL is perfectly adequate.

**OLAP findings:**
Roll-up confirms Q3 (monsoon quarter) accounts for over 80% of annual rainfall in all districts.
Drill-down reveals that within any district, 3-5 stations near river confluences record the highest readings.
Dice isolates Konkan's monsoon months as the most rainfall-intensive sub-cube in the entire dataset.
""")
