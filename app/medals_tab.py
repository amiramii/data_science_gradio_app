from pathlib import Path
import gradio as gr
import pandas as pd
import plotly.express as px

DATA = Path(__file__).resolve().parent.parent / "data"

medallists = pd.read_csv(DATA / "processed" / "medallists_clean.csv")
events = pd.read_csv(DATA / "processed" / "events_clean.csv")
athletes = pd.read_csv(DATA / "raw" / "athletes.csv")

COUNTRIES = sorted(medallists["country_code"].dropna().unique())
SPORTS = sorted(events["sport"].dropna().unique())
MEDALS = ["Gold Medal", "Silver Medal", "Bronze Medal"]
COLORS = {"Gold Medal": "#d4af37", "Silver Medal": "#a8a9ad", "Bronze Medal": "#cd7f32"}


def update(countries, sports, medal_types):
    m = medallists[medallists["medal_type"].isin(medal_types)]
    a, e = athletes, events
    if countries:
        m = m[m["country_code"].isin(countries)]
        a = a[a["country_code"].isin(countries)]
    if sports:
        m = m[m["discipline"].isin(sports)]
        a = a[a["disciplines"].fillna("").apply(lambda d: any(f"'{s}'" in d for s in sports))]
        e = e[e["sport"].isin(sports)]

    # A team medal is listed once per player, so count it only once
    won = m.drop_duplicates(["country_code", "discipline", "event", "medal_type"])

    kpis = (f"### 🏃 Athletes: {len(a):,}  |  🌍 Countries: {a['country_code'].nunique()}  |  "
            f"🏟️ Sports: {e['sport'].nunique()}  |  🏅 Medals: {len(won):,}  |  🎯 Events: {len(e)}")

    share = won["medal_type"].value_counts().rename_axis("medal").reset_index(name="count")
    donut = px.pie(share, names="medal", values="count", hole=0.5, color="medal",
                   color_discrete_map=COLORS, title="Medal distribution")

    top = won.groupby(["country_code", "medal_type"]).size().reset_index(name="count")
    best = top.groupby("country_code")["count"].sum().nlargest(10).index.tolist()
    bars = px.bar(top[top["country_code"].isin(best)], x="country_code", y="count",
                  color="medal_type", color_discrete_map=COLORS,
                  category_orders={"country_code": best, "medal_type": MEDALS},
                  title="Top 10 countries by total medals")
    return kpis, donut, bars


def build():
    countries = gr.Dropdown(COUNTRIES, multiselect=True, label="Country (NOC)")
    sports = gr.Dropdown(SPORTS, multiselect=True, label="Sport")
    medal_types = gr.CheckboxGroup(MEDALS, value=MEDALS, label="Medal type")

    first_kpis, first_donut, first_bars = update([], [], MEDALS)
    kpis = gr.Markdown(first_kpis)
    with gr.Row():
        donut = gr.Plot(first_donut)
        bars = gr.Plot(first_bars)

    inputs = [countries, sports, medal_types]
    for control in inputs:
        control.change(update, inputs, [kpis, donut, bars])


if __name__ == "__main__":
    with gr.Blocks() as demo:
        build()
    demo.launch()
