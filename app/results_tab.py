"""Results Explorer tab (Imene)."""
import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ui_utils import CLEAN, kpi_html, read, style

results = read(CLEAN / "results_clean.csv")
medals = read(CLEAN / "medals_clean.csv")

for col in ["participant_code", "participant_name", "participant_country_code", "participant_country", "event_name", "stage", "discipline_name", "sport"]:
    if col in results.columns:
        results[col] = results[col].astype("string")

medal_lookup = dict(
    zip(
        zip(medals["discipline"].astype(str), medals["event"].astype(str), medals["code"].astype(str)),
        medals["medal_type"].astype(str),
    )
)
results["medal_type"] = [
    medal_lookup.get((str(d), str(e), str(c)))
    for d, e, c in zip(results["discipline_name"], results["event_name"], results["participant_code"])
]

sports = sorted(results["sport"].dropna().astype(str).unique())
countries = sorted(results["participant_country_code"].dropna().astype(str).unique())
participant_types = ["All", "Person", "Team"]
COLUMNS = {
    "sport": "Sport",
    "date": "Date (Paris)",
    "discipline_name": "Discipline",
    "event_name": "Event",
    "stage": "Stage",
    "participant_name": "Participant",
    "participant_country_code": "Country",
    "participant_type": "Type",
    "result": "Result",
    "rank": "Rank",
    "medal_type": "Medal entry",
}


def explore(sport, country, participant_type, query, medal_only):
    d = results
    if sport != "All":
        d = d[d["sport"] == sport]
    if country != "All":
        d = d[d["participant_country_code"] == country]
    if participant_type != "All":
        d = d[d["participant_type"] == participant_type]
    if medal_only:
        d = d[d["medal_type"].notna()]
    q = (query or "").strip()
    if q:
        low = d["event_name"].str.lower()
        pname = d["participant_name"].str.lower()
        code = d["participant_code"].str.lower()
        mask = low.str.contains(q.lower(), regex=False, na=False) | pname.str.contains(q.lower(), regex=False, na=False) | code.str.contains(q.lower(), regex=False, na=False)
        d = d[mask]

    kpis = kpi_html([
        ("Result rows", f"{len(d):,}"),
        ("Events", d["event_name"].nunique()),
        ("Sports", d["sport"].nunique()),
        ("Countries", d["participant_country_code"].nunique()),
        ("Medal-flagged rows", f"{int(d['medal_type'].notna().sum()):,}"),
    ])

    empty = len(d) == 0
    if empty:
        fig = style(go.Figure().update_layout(title="No results match these filters"), 320)
    else:
        counts = d.groupby("sport").size().sort_values(ascending=False).head(15).rename("rows").reset_index()
        fig = px.bar(
            counts.sort_values("rows"),
            x="rows",
            y="sport",
            orientation="h",
            color="rows",
            color_continuous_scale="Blues",
            labels={"rows": "Result rows", "sport": "Sport"},
            title="Result rows by sport (top 15 in filtered view)",
        )
        fig.update_coloraxes(showscale=False)
        style(fig, 380)

    table = d.reindex(columns=list(COLUMNS)).rename(columns=COLUMNS).head(500).copy()
    if "Date (Paris)" in table.columns:
        table["Date (Paris)"] = table["Date (Paris)"].astype(str).str.slice(0, 16)
    table["Medal entry"] = table["Medal entry"].fillna("")
    caption = (
        f"### Showing first {min(len(table), 500):,} of {len(d):,} filtered rows\n"
        "`Medal entry` marks every result row belonging to a medal-winning entry in that event (not only the final row). "
        "Results are shown for exploration only and are not used as pre-competition model features."
    )
    return kpis, caption, fig, table


def build():
    gr.Markdown(
        "## Results Explorer\n"
        "Search and filter the cleaned Paris 2024 results table (21,316 result rows across 45 sports and 329 events), "
        "including participant, country, stage, result and medal-entry flags."
    )
    with gr.Row():
        sport_dd = gr.Dropdown(["All"] + sports, value="All", label="Sport")
        country_dd = gr.Dropdown(["All"] + countries, value="All", label="Country (NOC)")
        type_dd = gr.Dropdown(participant_types, value="All", label="Participant type")
        medal_cb = gr.Checkbox(label="Medal-winning entries only", value=False)
    query = gr.Textbox(label="Search event, participant or code")
    inputs = [sport_dd, country_dd, type_dd, query, medal_cb]
    initial = explore("All", "All", "All", "", False)
    kpis = gr.HTML(value=initial[0])
    caption = gr.Markdown(value=initial[1])
    chart = gr.Plot(value=initial[2], show_label=False)
    table = gr.Dataframe(value=initial[3], label="Filtered results (first 500 rows)", max_height=450, wrap=False)

    for control in [sport_dd, country_dd, type_dd, medal_cb]:
        control.change(explore, inputs, [kpis, caption, chart, table])
    query.submit(explore, inputs, [kpis, caption, chart, table])
    query.change(explore, inputs, [kpis, caption, chart, table])
    return None
