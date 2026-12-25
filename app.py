"""Dashboard: finance and growth in Cambodia, its peers and its closest role model. Only reads saved files."""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from country_search import bfs, make_links

st.set_page_config(page_title="Cambodia's finance and its role models", layout="wide")
GROUPS = ["Large and low-cost", "Medium-sized", "Small and costly"]
BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
COLOR = alt.Scale(domain=GROUPS, range=[BLUE, "#00b894", ORANGE])
SHAPE = alt.Scale(domain=GROUPS, range=["circle", "triangle-up", "square"])
FIN = {"credit": "Bank credit (% of GDP)", "deposits": "Bank deposits (% of GDP)", "foreign_claims": "Owed to foreign banks (% of GDP)",
       "margin": "Bank margin (%): high = costly for customers", "cost_income": "Bank costs (% of income)", "roa": "Bank profit (% of assets)",
       "zscore": "Safety score: high = safer", "equity": "Banks' own money (% of assets)"}
MORE = {"bad_loans": "Bad loans (% of all loans)", "growth": "Growth in income per person (% per year)", "income_pc": "Income per person (US$)",
        "investment": "Investment (% of GDP)"}
LABEL = {**FIN, **MORE}
BELOW = ["Malaysia", "Viet Nam", "Mauritius", "Nepal"]          # labels under the dot, to avoid overlaps
X = alt.X("x:Q", title="small, costly banking  ←  →  large, low-cost banking", axis=alt.Axis(grid=False, labels=False, ticks=False))
Y = alt.Y("y:Q", title="less profit  ←  →  more profit", axis=alt.Axis(grid=False, labels=False, ticks=False))


@st.cache_data
def load():
    with open("models/search.json", encoding="utf-8") as f:
        s = json.load(f)
    with open("models/growth.json", encoding="utf-8") as f:
        g = json.load(f)
    return (pd.read_csv("data/clean/panel_clean.csv"), pd.read_csv("data/clean/countries_grouped.csv"),
            pd.read_csv("data/clean/cambodia_journey.csv"), pd.read_csv("data/clean/kmeans_rounds.csv"), pd.read_csv("data/clean/growth_pairs.csv"), pd.read_csv("data/clean/growth_features.csv"), s, g)


panel, c, journey, rounds, pairs, features, s, g = load()
info = c.set_index("name")
names = sorted(s["names"])


def country_map(d, opacity=1.0, size=90):
    return alt.Chart(d).mark_point(filled=True, size=size, opacity=opacity).encode(
        x=X, y=Y, color=alt.Color("group:N", scale=COLOR, sort=GROUPS, legend=alt.Legend(title=None, orient="top")),
        shape=alt.Shape("group:N", scale=SHAPE, sort=GROUPS, legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("name:N", title="Country"), alt.Tooltip("group:N", title="Group"), alt.Tooltip("credit:Q", format=".0f", title="Credit, % of GDP"),
                 alt.Tooltip("bad_loans:Q", format=".1f", title="Bad loans, %"), alt.Tooltip("growth:Q", format=".1f", title="Growth, %")])


def map_labels(d, bold=False, dy=-12):
    return alt.Chart(d).mark_text(dy=dy, fontSize=14 if bold else 11, fontWeight="bold" if bold else "normal", color=INK).encode(x=X, y=Y, text="name:N")


def ring(name):
    return alt.Chart(c[c.name == name]).mark_point(size=330, color=INK, strokeWidth=2, filled=False).encode(x=X, y=Y)


def line(var, country="Cambodia", height=230, compare=False):
    d = panel.loc[panel.name == country, ["year", var]].assign(who=country)
    if compare:
        d = pd.concat([d, panel.groupby("year")[var].median().reset_index().assign(who="Middle country of all 131")])
    base = alt.Chart(d.dropna()).encode(
        x=alt.X("year:Q", scale=alt.Scale(domain=[2002, 2024]), axis=alt.Axis(format="d", title=None, grid=False, tickMinStep=2)), y=alt.Y(f"{var}:Q", title=None),
        color=alt.Color("who:N", title=None, scale=alt.Scale(domain=[country, "Middle country of all 131"], range=[ORANGE, BLUE]), legend=alt.Legend(orient="top") if compare else None),
        tooltip=["who:N", alt.Tooltip("year:Q", format="d"), alt.Tooltip(f"{var}:Q", format=".1f")])
    return (base.mark_line(strokeWidth=2) + base.mark_circle(size=60, opacity=0.01)).properties(height=height)


st.title("Cambodia's banks grew fast. Did growth follow?")
st.caption("Financial development and growth in Cambodia, compared with other developing countries")
t_question, t_growth, t_groups, t_journey, t_search, t_how, t_data = st.tabs(
    ["1. The question", "2. Finance and growth", "3. Country groups", "4. Cambodia's journey", "5. Find a role model", "How it works", "Explore the data"])

with t_question:
    st.subheader("The problem")
    st.markdown("Banks turn savings into loans, which can help an economy grow. **Cambodia's bank lending has exploded**, but growth has slowed since COVID "
                "and **more and more loans are not being repaid**.")
    st.info("**Main question:** did more finance bring more growth? And if size is not enough, who can Cambodia learn from?")
    for col, v in zip(st.columns(3), ["credit", "bad_loans", "growth"]):
        col.markdown(f"**{LABEL[v]}**"); col.altair_chart(line(v), width="stretch")
    st.subheader("Three questions, three answers")
    for col, (q, how, a) in zip(st.columns(3), [
        ("Do countries with more credit grow faster?", "Linear regression", "**Credit alone says almost nothing** about later growth. Of the 12 features we tested, only **investment** has a clear link with growth in both of our tests."),
        ("Which countries have banks like Cambodia's, and do they grow?", "Clustering (K-means)", "A group of 9 with **large, low-cost banking**. It grew **4.6%** a year in 2022-2024, the others 2.4%. But not in every period."),
        ("Which similar country has healthy banks and good growth?", "Search (BFS)", "**Malaysia**: about as much credit as Cambodia, but bad loans of 1.6% instead of 4.8%."),
    ]):
        with col.container(border=True):
            st.markdown(f"**{q}**"); st.caption(f"Method: {how}"); st.markdown(a)
    st.subheader("What is a role model?")
    st.markdown("""
A country that passes **three rules** (averages for 2022-2024). We chose the limits ourselves, and you can change them in tab 5.

| Rule | Limit | Why | Cambodia | Malaysia |
|---|---|---|---|---|
| **Few bad loans** | 3% or less | Clearly fewer than Cambodia | 4.8% | 1.6% |
| **Good growth** | 4% a year or more | About as fast as Cambodia, or faster | 4.0% | 4.6% |
| **Safe banks** | Safety score above Cambodia's | Could the banks survive a bad year? | 17.6 | 53.5 |

Three of the 77 countries pass: **Malaysia, China and Armenia**. The search then finds the one closest to Cambodia.
""")
    st.caption("Averages for 2022-2024 unless stated otherwise. These are patterns, not proof of what causes growth.")

with t_growth:
    st.subheader("Cambodia: credit kept rising, growth did not")
    for col, x in zip(st.columns(3), g["stages"]):
        with col.container(border=True):
            st.markdown(f"**{x['stage']}** ({x['years']})")
            st.metric("Growth a year", f"{x['growth']:.1f}%"); st.markdown(f"Credit at the end: **{x['credit_end']:.0f}%** of GDP  \nTypical country's growth: **{x['typical']:.1f}%**")
    st.caption("Typical country = the middle one of all 131 countries. The COVID years 2019-2021 are left out of the last stage.")
    st.subheader("All countries: does more credit come before more growth?")
    st.markdown("Each dot is a country in one period: its bank credit in a year, and its average growth in the **next five years**. If more credit brought more growth, the black line would go up. **It is flat.**")
    show = st.selectbox("Show a country", sorted(pairs.name.unique()), index=sorted(pairs.name.unique()).index("Cambodia"))
    pts = pairs.assign(period=(pairs.start + 1).astype(str) + "-" + (pairs.start + 5).astype(str)); mine = pts[pts.name == show]
    cx = alt.X("credit:Q", scale=alt.Scale(type="log", base=2, domain=[.4, 180]), axis=alt.Axis(values=[1, 5, 10, 20, 40, 80, 160], grid=False, format="d"), title="bank credit at the start, % of GDP (doubling scale)")
    cy = alt.Y("growth_next:Q", title="growth in the next 5 years, % a year")
    tip = [alt.Tooltip("name:N", title="Country"), alt.Tooltip("period:N", title="Growth in"), alt.Tooltip("credit:Q", format=".0f", title="Credit, % of GDP"), alt.Tooltip("growth_next:Q", format=".1f", title="Growth, % a year")]
    ends = pd.DataFrame({"credit": [pairs.credit.min(), pairs.credit.max()]}); ends["growth_next"] = g["base"] + g["slope"] * np.log2(ends.credit)
    st.altair_chart((alt.Chart(pts).mark_circle(size=45, opacity=.55, color="#b0b0b0").encode(x=cx, y=cy, tooltip=tip) + alt.Chart(ends).mark_line(color=INK, strokeWidth=2.5).encode(x=cx, y=cy)
                     + alt.Chart(mine).mark_line(color=ORANGE, strokeWidth=2).encode(x=cx, y=cy, order="start:Q") + alt.Chart(mine).mark_circle(size=150, opacity=1, color=ORANGE).encode(x=cx, y=cy, tooltip=tip)
                     + alt.Chart(mine).mark_text(dy=-14, fontSize=12, fontWeight="bold", color=INK).encode(x=cx, y=cy, text="period:N")).properties(height=430), width="stretch")
    st.markdown(f"Orange: **{show}**. The chart has {g['cases']} cases from {g['countries']} countries. The correlation is **{g['corr']:.2f}**, where 0 means no link and 1 a perfect one.")
    st.subheader("Is that a fair comparison?")
    si, sa, iv = g["similar_income"], g["similar_all"], g["investment"]
    st.markdown(f"""
Rich countries have more credit but often grow more slowly, which can hide a link. **Linear regression** compares countries that are alike in other ways:

| We compare countries with... | Twice as much credit goes with | Range (95%) | Clear link? |
|---|---|---|---|
| similar income | {si[0]:+.1f} points of growth a year | {si[1]:.1f} to {si[2]:.1f} | Yes, but small |
| similar income, investment, trade, inflation and government | {sa[0]:+.1f} points | {sa[1]:.1f} to {sa[2]:.1f} | No, the range includes 0 |

**Investment** does keep a clear link: 10 points of GDP more investment goes with {iv[0]:+.1f} points of growth ({iv[1]:.1f} to {iv[2]:.1f}).
""")
    st.subheader("What about the other features?")
    st.markdown("Credit only measures the **size** of the banks. Here every feature gets the same test: 8 bank features and 4 others. A bar shows how much growth changes when a feature is **one typical step** higher (one standard deviation, roughly how far a country usually is from the average).")
    test = st.radio("Compare countries with", ["similar incomes", "all features together"], horizontal=True)
    pre = "" if test == "similar incomes" else "all_"
    f = features.assign(effect=features[pre + "effect"], low=features[pre + "from"], high=features[pre + "to"])
    f["result"] = np.where(f.low * f.high > 0, "Clear link", "No clear link")
    f["range"] = [f"{a:+.2f} to {b:+.2f}" for a, b in zip(f.low, f.high)]
    fy = alt.Y("feature:N", sort=f.sort_values("effect", ascending=False).feature.tolist(), title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13))
    ftip = [alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("kind:N", title="Type"), alt.Tooltip("effect:Q", format="+.2f", title="Points of growth a year"), alt.Tooltip("range:N", title="Range (95%)"), alt.Tooltip("result:N", title="Result")]
    bars = alt.Chart(f).encode(y=fy, tooltip=ftip)
    st.altair_chart((bars.mark_bar(size=18).encode(x=alt.X("effect:Q", scale=alt.Scale(domain=[-1, 1.25]), title="points of growth a year for one typical step more"),
                                                 color=alt.Color("result:N", scale=alt.Scale(domain=["Clear link", "No clear link"], range=[ORANGE, "#c8c8c8"]), legend=alt.Legend(title=None, orient="top")))
                     + bars.mark_rule(color=INK, strokeWidth=1.5).encode(x="low:Q", x2="high:Q")
                     + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK).encode(x="x:Q")).properties(height=400), width="stretch")
    st.markdown("Black lines: the 95% range. **If the line crosses 0, we cannot say that there is a link.**")
    both = features[features.link == "Clear in both tests"].feature.tolist()
    st.markdown(f"**Clear in both tests: {', '.join(both).lower()} only.** No bank feature passes both. When we test 12 features, one can look clear just by luck, so do not make much of a link that appears in one test only. "
                f"All features together explain only about {g['explained']:.0%} of the differences in growth ({g['together_cases']} cases with complete data).")
    st.info("**So more credit alone is not enough.** The next tabs ask what kind of banks Cambodia has, and which country has large banks, few bad loans and good growth.")
    st.caption("These are patterns, not proof of cause.")

with t_groups:
    st.markdown("Every dot is a country. **Countries close together have similar banks.** K-means sorted them into 3 groups using 8 facts about their banks. Hover over a dot for details.")
    pick = st.selectbox("Highlight a country", names, index=names.index("Cambodia"))
    near = c[(c.group == GROUPS[0]) & (c.name != pick)]
    st.altair_chart((country_map(c) + map_labels(near[~near.name.isin(BELOW)]) + map_labels(near[near.name.isin(BELOW)], dy=15)
                     + ring(pick) + map_labels(c[c.name == pick], True, -18)).properties(height=470), width="stretch")
    st.markdown(f"**{pick}** is in the group **{info.group[pick]}**.")
    text = {GROUPS[0]: "Much credit and many deposits. Banks are cheap for customers and fairly safe.",
            GROUPS[1]: "Average size and average cost. The fewest bad loans.",
            GROUPS[2]: "Little credit. Banks charge a lot and earn a lot, and have the most bad loans."}
    med = c.groupby("group")[list(LABEL)].median()
    for col, g in zip(st.columns(3), GROUPS):
        with col.container(border=True):
            st.markdown(f"**{g}** ({(c.group == g).sum()} countries)"); st.markdown(text[g])
            st.markdown("  \n".join(f"{n}: **{med.loc[g, v]:.1f}%**" for v, n in [("credit", "Credit, of GDP"), ("margin", "Bank margin"), ("bad_loans", "Bad loans"), ("growth", "Growth")]))
            with st.expander("Countries"):
                st.write(", ".join(sorted(c.name[c.group == g])))
    st.caption("Numbers show the middle (median) country of each group. Growth and bad loans were not used to form the groups. The groups overlap, so countries near a border could go either way.")

with t_journey:
    st.markdown("**Where was Cambodia on the map in earlier years?** Move the slider to follow it. Pale dots are the other countries today.")
    year = st.slider("Show Cambodia up to", 2002, 2024, 2024)
    j = journey[journey.year <= year].assign(name="Cambodia"); marks = j[j.year.isin([2002, 2010, 2014, 2019, year])].assign(name=lambda d: d.year.astype(str))
    others = c[c.name != "Cambodia"]
    st.altair_chart((country_map(others, .22) + alt.Chart(j).mark_line(color="#666666", strokeWidth=2).encode(x=X, y=Y, order="year:Q")
                     + alt.Chart(j).mark_point(filled=True, size=130, opacity=1, stroke=INK).encode(x=X, y=Y, color=alt.Color("group:N", scale=COLOR, sort=GROUPS),
                         shape=alt.Shape("group:N", scale=SHAPE, sort=GROUPS), tooltip=[alt.Tooltip("year:Q", format="d"), "group:N"])
                     + map_labels(marks, True, -16)).properties(height=470), width="stretch")
    st.markdown(f"In **{year}** Cambodia was in the group **{j.group.iloc[-1]}**.")
    st.markdown("- **2002-2013:** small and costly (except 2009)\n- **2014-2018:** medium-sized\n- **2019-2024:** large and low-cost")
    st.info("Cambodia joined the large group, but its bank margin is still 5.4%, against 3.3% for the middle country of that group. Its banks grew big faster than they became cheap.")

with t_search:
    st.markdown("**Think of a road map where countries are towns.** Each country has a road to the 3 countries with the most similar banks. "
                "A **role model** has few bad loans, good growth and safe banks. How many steps away is the closest one?")
    a, b, d = st.columns(3)
    start = a.selectbox("Start", names, index=names.index("Cambodia"))
    max_bad = b.slider("Role model: bad loans at most (%)", 1.0, 6.0, 3.0, .5)
    min_growth = d.slider("Role model: growth at least (%)", 0.0, 8.0, 4.0, .5)
    safer = st.toggle("Role model: banks must be safer than in the start country", value=True)
    links = make_links(s["names"], s["distance"], 3)
    goal = lambda n: n != start and info.bad_loans[n] <= max_bad and info.growth[n] >= min_growth and (not safer or info.zscore[n] > info.zscore[start])
    path, _ = bfs(links, start, goal)
    _, steps = bfs(links, start)
    if path:
        st.success("Closest role model: **" + path[-1] + f"**, {len(path) - 1} step{'s' if len(path) > 2 else ''} away.  \n" + " → ".join(path))
    else:
        st.warning("No country meets these conditions. Make them less strict.")
    longest = len(path) - 1 if path else max(steps.values())
    ripple = st.slider("Watch the search spread: steps from the start", 0, longest, longest, key=f"r{start}{longest}") if longest else 0
    roads = pd.DataFrame([{"x": info.x[p], "y": info.y[p], "x2": info.x[q], "y2": info.y[q]} for p in links for q in links[p] if p < q])
    d = c.assign(steps=c.name.map(steps)); d["state"] = d.steps.map(lambda k: "Start" if k == 0 else "Reached" if k <= ripple else "Not reached yet")
    d["model"] = d.name.map(lambda n: "yes" if goal(n) else "no")
    chart = (alt.Chart(roads).mark_rule(color="#e0e0e0").encode(x=X, y=Y, x2="x2:Q", y2="y2:Q")
             + alt.Chart(d).mark_circle(size=110, opacity=1, stroke="white").encode(
                 x=X, y=Y, color=alt.Color("state:N", scale=alt.Scale(domain=["Start", "Reached", "Not reached yet"], range=[INK, BLUE, "#cfcfcf"]), legend=alt.Legend(title=None, orient="top")),
                 tooltip=[alt.Tooltip("name:N", title="Country"), alt.Tooltip("steps:Q", title="Steps from start"), alt.Tooltip("model:N", title="Role model?"),
                          alt.Tooltip("bad_loans:Q", format=".1f", title="Bad loans, %"), alt.Tooltip("growth:Q", format=".1f", title="Growth, %")]))
    if path and ripple == longest:
        route = info.loc[path, ["x", "y"]].reset_index().assign(i=range(len(path)))
        chart += alt.Chart(route).mark_line(color=ORANGE, strokeWidth=4).encode(x=X, y=Y, order="i:Q") + map_labels(route[~route.name.isin(BELOW)], True, -15) + map_labels(route[route.name.isin(BELOW)], True, 17)
    else:
        chart += map_labels(d[(d.steps <= min(ripple, 1)) & ~d.name.isin(BELOW)]) + map_labels(d[(d.steps <= min(ripple, 1)) & d.name.isin(BELOW)], dy=15)
    st.altair_chart(chart.properties(height=470), width="stretch")
    if path:
        st.markdown(f"**What is different along the way?** Compare {start} with {path[-1]}.")
        table = info.loc[path, ["bad_loans", "growth", "growth_10y", *FIN]].T.map(lambda v: "no data" if pd.isna(v) else f"{v:.1f}"); table.index = [{**LABEL, "growth_10y": "Growth over ten years, 2015-2024 (% per year)"}[i] for i in table.index]
        st.dataframe(table, width="stretch")
        if info.growth_10y[path[-1]] < info.growth_10y[start]:
            st.warning(f"Look at the longer period too: over 2015-2024 {path[-1]} grew {info.growth_10y[path[-1]]:.1f}% a year, less than {start} ({info.growth_10y[start]:.1f}%). "
                       "Its recent growth may partly be a rebound after COVID.")
    st.caption("The path shows which countries are worth studying. It is not a policy recipe: similar banks do not mean that everything can be copied. "
               f"{int(info.bad_loans.isna().sum())} countries have no bad loans data and cannot be chosen.")

with t_how:
    st.subheader("From data to answer")
    for col, (n, h, x) in zip(st.columns(4), [("1", "Collect", "World Bank data on 131 developing countries"), ("2", "Clean", "77 countries have all 8 bank facts for 2022-2024"),
                                              ("3", "Compare", "Regression tests finance and growth, K-means finds 3 groups"), ("4", "Search", "BFS finds the closest role model")]):
        with col.container(border=True):
            st.markdown(f"**{n}. {h}**"); st.caption(x)

    st.subheader("Finance and growth: linear regression")
    st.markdown("Draw the best straight line through the dots. **Does the line go up?** With several variables, the method answers: if two countries are the same in everything else we put in, "
                "how much faster does the one with more credit grow? We repeat it 1,000 times with other random picks of countries, to see how sure we can be.")

    st.subheader("Grouping: K-means")
    a, b = st.columns([1, 2])
    a.markdown("1. Pick 3 random countries as **centres** (large crosses).\n2. Every country joins its **nearest centre**.\n3. Each centre moves to the **middle** of its group.\n4. Repeat until nothing changes.")
    last = int(rounds["round"].max()); r = a.slider("Round", 1, last, 1)
    if r == last:
        a.success("Finished: nobody changes group any more.")
    now = rounds[rounds["round"] == r]
    color = alt.Color("group:N", scale=COLOR, sort=GROUPS, legend=None)
    b.altair_chart((alt.Chart(now[now.kind == "country"]).mark_point(filled=True, size=70, opacity=.8).encode(x=X, y=Y, color=color, shape=alt.Shape("group:N", scale=SHAPE, legend=None), tooltip=["name:N", "group:N"])
                    + alt.Chart(now[now.kind == "centre"]).mark_point(filled=True, shape="cross", size=600, stroke=INK, strokeWidth=2, opacity=1).encode(x=X, y=Y, color=color)).properties(height=360), width="stretch")

    st.subheader("Drawing the map: PCA")
    st.markdown(f"""
Each country has **8 numbers** about its banks, but a screen has only 2 directions. **PCA** flattens 8 numbers into 2, like the shadow of an object on a wall.

- **Is something lost?** Yes. The map keeps **{s['map_share']:.0%}** of the information. That is fine for a picture, and **only** the picture uses it: the groups and the search use all 8 numbers.
- **Why not all 13 variables?** The other 5 (investment, trade, inflation, government quality, income) are not about banks, so the groups would no longer be about finance. The map would also get worse: it would keep only {s['map_share_13']:.0%}.
""")
    st.subheader("Finding the role model: breadth-first search")
    st.markdown("""
Like ripples in water. Look at every country **1 step** away. No role model? Look at every country **2 steps** away, and so on.
The first role model found must be the closest, because everything closer was already checked. Try the ripple slider in tab 5.
""")
    st.subheader("How far can we trust this?")
    st.markdown(f"""
- **The groups overlap.** The silhouette score is {s['silhouette']:.2f}, where 1 means perfectly separate groups and 0 means fully mixed.
- **54 of 131 countries are missing** because they lack some bank data. Many are small or fragile states.
- **Malaysia is a stable answer**, whether we link each country to 3, 4, 5 or 6 similar ones. But if a role model must grow at least 5% a year, the answer becomes Armenia.
- **Malaysia is an example of healthy banks, not of fast growth.** Over 2015-2024 it grew 2.5% a year, against 4.1% for Cambodia.
""")

with t_data:
    a, b = st.columns(2)
    who = a.selectbox("Country", sorted(panel.name.unique()), index=sorted(panel.name.unique()).index("Cambodia"))
    var = b.selectbox("Variable", list(LABEL), format_func=LABEL.get)
    st.altair_chart(line(var, who, 340, compare=True), width="stretch")
    miss = panel[list(LABEL)].isna().mean().mul(100).round(0).astype(int).rename(index=LABEL).rename("missing, %").sort_values(ascending=False)
    with st.expander("How much data is missing? (131 countries, 2002-2024)"):
        st.dataframe(miss, width="stretch")
        st.markdown("Numbers that could not be right, such as 0% trade for Venezuela, were set to missing. Gaps of 1-2 years were filled with the last known value; growth and bad loans were never filled. "
                    "FinData also contains some estimates of its own.")
    st.caption("Sources: World Bank World Development Indicators, Worldwide Governance Indicators and FinData (version of 8 October 2026).")
