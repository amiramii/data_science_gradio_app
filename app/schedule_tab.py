"""Tab 4 - Competition Arena & Schedule (Imene)."""
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ui_utils import BRONZE, CLEAN, GOLD, METRICS, ROOT, kpi_html, read, style

CEREMONIES = {"Opening Ceremony", "Closing Ceremony"}
SESSION_COLORS = {
    "Medal event": GOLD,
    "Bronze-medal event": BRONZE,
    "Non-medal session": "#0b63b6",
    "Ceremony": "#5bb3e8",
}

# ---------------------------------------------------------------- data
sched = read(CLEAN / "schedules_clean.csv")
for col in ["start_date", "end_date"]:
    sched[col] = pd.to_datetime(sched[col], utc=True, errors="coerce").dt.tz_convert("Europe/Paris")
sched["end_paris"] = sched["end_date"].fillna(sched["start_date"] + pd.Timedelta(minutes=60))
sched["start_plot"] = sched["start_date"].dt.tz_localize(None)
sched["end_plot"] = sched["end_paris"].dt.tz_localize(None)

code_map = read(CLEAN / "venue_code_mapping.csv")
code_to_venue = dict(zip(code_map["venue_code"], code_map["venue"]))
sched["venue_display"] = sched["venue_code"].map(code_to_venue).fillna(sched["venue"])

sched["session_type"] = np.select(
    [
        sched["discipline"].isin(CEREMONIES),
        sched["event_medal"] == 1,
        sched["event_medal"] == 3,
    ],
    ["Ceremony", "Medal event", "Bronze-medal event"],
    default="Non-medal session",
)

sports = sorted(sched.loc[~sched["discipline"].isin(CEREMONIES), "discipline"].dropna().unique())
venues = sorted(sched["venue_display"].dropna().unique())
default_sport = "Athletics" if "Athletics" in sports else sports[0]

venues_summary = read(METRICS / "venue_map_summary.csv")
venues_summary["first_session_short"] = venues_summary["first_session"].astype(str).str.slice(0, 16)
venues_summary["last_session_short"] = venues_summary["last_session"].astype(str).str.slice(0, 16)

daily = read(METRICS / "schedule_daily_comparison.csv")
by_sport = read(METRICS / "preliminary_vs_final_by_sport.csv")
overall = read(METRICS / "preliminary_vs_final_overall.csv")
band = read(METRICS / "medal_rate_by_time_band.csv").sort_values("band_order")
country_band = read(METRICS / "country_time_band.csv", dtype={"country_code": "string"})
rest = read(METRICS / "rest_rounds_summary.csv")
rate_days = read(METRICS / "medal_rate_by_competition_days.csv")
rate_stages = read(METRICS / "medal_rate_by_stages.csv")
torch = read(CLEAN / "torch_route_clean.csv")

medal_sessions = int(sched["event_medal"].isin([1, 3]).sum())
medal_events = int((sched["event_medal"] == 1).sum())
bronze_sessions = int((sched["event_medal"] == 3).sum())
non_ceremony = int((~sched["discipline"].isin(CEREMONIES)).sum())
days_count = int(sched.loc[sched["start_date"].notna(), "start_date"].dt.date.nunique())
venue_sessions_total = int(venues_summary["sessions"].sum())

# ---------------------------------------------------------------- Tab 4: timeline
def timeline(sport, venue, status):
    d = sched[sched["discipline"] == sport].copy()
    if venue != "All venues":
        d = d[d["venue_display"] == venue]
    if status != "All":
        d = d[d["status"] == status]
    if d.empty:
        fig = go.Figure().update_layout(title="No sessions match these filters")
        return style(fig, 300), "**No sessions match these filters.**"

    d = d.sort_values(["event", "start_plot"])
    fig = px.timeline(
        d,
        x_start="start_plot",
        x_end="end_plot",
        y="event",
        color="session_type",
        color_discrete_map=SESSION_COLORS,
        hover_name="phase",
        hover_data={
            "venue_display": True,
            "status": True,
            "start_plot": True,
            "end_plot": True,
            "phase": False,
            "discipline": False,
        },
        labels={"event": "Event", "venue_display": "Venue", "start_plot": "Start (Paris)", "end_plot": "End (Paris)"},
        title=f"{sport} - session schedule ({len(d):,} sessions)",
    )
    fig.update_yaxes(autorange="reversed", title="Event")
    fig.update_xaxes(title="Paris local time")
    fig.update_layout(
        height=max(420, min(900, 26 * d["event"].nunique() + 160)),
        legend_title_text="Session type",
        bargap=0.25,
    )
    n_medal = int((d["event_medal"] == 1).sum())
    n_bronze = int((d["event_medal"] == 3).sum())
    n_cancel = int((d["status"] == "CANCELLED").sum())
    note = (
        f"**{len(d):,} sessions** shown for **{sport}** | "
        f"medal sessions: **{n_medal + n_bronze}** ({n_medal} event medals, {n_bronze} bronze sessions) | "
        f"cancelled: **{n_cancel}** | Paris local time"
    )
    return style(fig), note


# ---------------------------------------------------------------- venue map
map_rows = venues_summary[venues_summary["country"] == "France"].copy()
if not map_rows.empty:
    fig_venue_map = px.scatter_map(
        map_rows,
        lat="latitude",
        lon="longitude",
        color="medal_events",
        size="sessions",
        hover_name="venue",
        hover_data={
            "city": True,
            "sports": True,
            "sessions": True,
            "medal_events": True,
            "bronze_sessions": True,
            "latitude": False,
            "longitude": False,
        },
        size_max=26,
        zoom=4.3,
        center={"lat": 46.7, "lon": 2.4},
        map_style="open-street-map",
        color_continuous_scale="Blues",
        labels={"medal_events": "Medal events", "sessions": "Sessions"},
        title="Paris 2024 competition venues in metropolitan France (34 venues)",
    )
    fig_venue_map.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=55, b=10),
        coloraxis_colorbar=dict(title="Medal events"),
    )
else:  # pragma: no cover
    fig_venue_map = style(go.Figure().update_layout(title="Venue coordinates unavailable"), 300)

venue_table = venues_summary[
    [
        "venue", "city", "country", "n_sports", "listed_sports", "sessions", "competition_days",
        "medal_events", "bronze_sessions", "first_session_short", "last_session_short", "latitude", "longitude",
    ]
].rename(columns={
    "venue": "Venue", "city": "City", "country": "Country", "n_sports": "Sports",
    "listed_sports": "Sports listed", "sessions": "Sessions", "competition_days": "Competition days",
    "medal_events": "Medal events", "bronze_sessions": "Bronze sessions",
    "first_session_short": "First session (Paris)", "last_session_short": "Last session (Paris)",
    "latitude": "Latitude", "longitude": "Longitude",
})
venue_table = venue_table.sort_values("Sessions", ascending=False).reset_index(drop=True)
tahiti = venues_summary[venues_summary["country"] != "France"]

# ---------------------------------------------------------------- preliminary vs final
daily_long = daily.melt(
    id_vars="day",
    value_vars=["preliminary_sessions", "final_sessions"],
    var_name="schedule",
    value_name="sessions",
)
daily_long["Schedule"] = daily_long["schedule"].map({
    "preliminary_sessions": "Preliminary schedule",
    "final_sessions": "Final schedule",
})
fig_daily = px.line(
    daily_long,
    x="day",
    y="sessions",
    color="Schedule",
    markers=True,
    color_discrete_map={"Preliminary schedule": "#5bb3e8", "Final schedule": "#0b63b6"},
    labels={"day": "Day", "sessions": "Sessions"},
    title="Daily sessions: preliminary vs final schedule",
)
fig_daily.update_layout(legend_title_text="")
fig_daily.update_xaxes(tickangle=-35)
style(fig_daily, 430)

peaks = by_sport.assign(abs_diff=by_sport["row_diff"].abs()).sort_values("abs_diff", ascending=False).head(15)
fig_sport_diff = px.bar(
    peaks.sort_values("row_diff"),
    x="row_diff",
    y="sport",
    orientation="h",
    color="row_diff",
    color_continuous_scale=["#c45a3c", "#dcefFA", "#0b63b6"],
    color_continuous_midpoint=0,
    hover_data=["prelim_rows", "final_rows", "prelim_medal_sessions", "final_medal_sessions", "start_shift_days", "end_shift_days"],
    labels={"row_diff": "Final minus preliminary sessions", "sport": "Sport"},
    title="Largest session-count changes (top 15 sports)",
)
fig_sport_diff.update_coloraxes(showscale=False)
style(fig_sport_diff, 470)

sport_compare = by_sport[
    [
        "sport", "prelim_rows", "final_rows", "row_diff", "prelim_competition_days", "final_competition_days",
        "prelim_medal_sessions", "final_medal_sessions", "medal_session_diff", "final_medal_events",
        "start_shift_days", "end_shift_days", "venue_count_diff", "venues_changed",
    ]
].rename(columns={
    "sport": "Sport", "prelim_rows": "Preliminary sessions", "final_rows": "Final sessions",
    "row_diff": "Session diff", "prelim_competition_days": "Prelim days",
    "final_competition_days": "Final days", "prelim_medal_sessions": "Prelim medal sessions",
    "final_medal_sessions": "Final medal sessions", "medal_session_diff": "Medal session diff",
    "final_medal_events": "Final medal events", "start_shift_days": "Start shift (days)",
    "end_shift_days": "End shift (days)", "venue_count_diff": "Venue count diff",
    "venues_changed": "Venues changed",
})
sport_compare = sport_compare.assign(_abs=sport_compare["Session diff"].abs()).sort_values(
    ["_abs", "Sport"], ascending=[False, True]
).drop(columns="_abs").reset_index(drop=True)

overall_table = overall.rename(columns={
    "metric": "Metric", "preliminary": "Preliminary", "final": "Final", "difference": "Difference",
})

# ---------------------------------------------------------------- timing patterns
fig_band = px.bar(
    band,
    x="time_band",
    y="medal_rate",
    text="n_medal_events",
    color="time_band",
    color_discrete_sequence=["#0b63b6", "#2a8c82", "#7d8fe0", "#10264a"],
    hover_data={"entries": True, "medal_entries": True, "person_entries": True, "team_entries": True, "avg_entries_per_event": ":.1f"},
    labels={"time_band": "Medal-session time band", "medal_rate": "Medal rate (entry level)", "n_medal_events": "Medal events"},
    title="Entry-level medal rate by medal-session time band",
)
fig_band.update_traces(texttemplate="%{text} events", textposition="outside", cliponaxis=False)
fig_band.update_yaxes(tickformat=".0%")
fig_band.update_layout(showlegend=False)
style(fig_band, 390)

band_table = band[
    ["time_band", "n_medal_events", "entries", "person_entries", "team_entries", "medal_entries", "medal_rate", "avg_entries_per_event"]
].rename(columns={
    "time_band": "Time band", "n_medal_events": "Medal events", "entries": "Entries",
    "person_entries": "Person entries", "team_entries": "Team entries", "medal_entries": "Medal entries",
    "medal_rate": "Medal rate", "avg_entries_per_event": "Avg entries / event",
})

country_band_labels = {}
for _, r in country_band.drop_duplicates("country_code").iterrows():
    label = f"{r['country_code']} - {r['country']}"
    country_band_labels[label] = r["country_code"]
default_country_label = next(
    (label for label in country_band_labels if label.startswith("FRA - ")),
    next(iter(country_band_labels)),
)


def country_time_band(label):
    code = country_band_labels.get(label, label.split(" - ")[0])
    d = country_band[country_band["country_code"] == code].sort_values("band_order")
    if d.empty:
        fig = go.Figure().update_layout(title="No data for this country")
        return style(fig, 330), pd.DataFrame()
    fig = px.bar(
        d,
        x="time_band",
        y="medal_rate",
        text="medal_entries",
        color="time_band",
        color_discrete_sequence=["#0b63b6", "#2a8c82", "#7d8fe0", "#10264a"],
        hover_data={"events": True, "entries": True, "medal_entries": True},
        labels={"time_band": "Time band", "medal_rate": "Medal rate", "medal_entries": "Medal entries"},
        title=f"{d['country'].iloc[0]} - medal rate by time band",
    )
    fig.update_traces(texttemplate="%{text} medals", textposition="outside", cliponaxis=False)
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False)
    style(fig, 330)
    table = d[["time_band", "events", "entries", "medal_entries", "medal_rate"]].rename(columns={
        "time_band": "Time band", "events": "Medal events", "entries": "Entries",
        "medal_entries": "Medal entries", "medal_rate": "Medal rate",
    })
    return fig, table


rest_table = rest.rename(columns={
    "participant_type": "Type", "won_medal": "Won medal", "entries": "Entries",
    "mean_result_rows": "Mean result rows", "mean_competition_days": "Mean competition days",
    "mean_distinct_stages": "Mean distinct stages", "mean_span_days": "Mean span days",
    "mean_max_gap_days": "Mean max gap days", "mean_last_gap_days": "Mean last gap days",
    "share_multi_day": "Share multi-day",
})
fig_rest = px.bar(
    rest.assign(outcome=np.where(rest["won_medal"], "Medal", "No medal")),
    x="participant_type",
    y="mean_competition_days",
    color="outcome",
    barmode="group",
    color_discrete_map={"Medal": GOLD, "No medal": "#5bb3e8"},
    hover_data=["entries", "mean_result_rows", "mean_distinct_stages", "mean_span_days"],
    labels={"participant_type": "Entry type", "mean_competition_days": "Mean competition days", "outcome": ""},
    title="Post-event progression: competition days by outcome",
)
style(fig_rest, 360)

fig_days = px.line(
    rate_days,
    x="n_competition_days",
    y="medal_rate",
    color="participant_type",
    markers=True,
    hover_data=["entries", "medal_entries"],
    labels={"n_competition_days": "Competition days in results", "medal_rate": "Medal rate", "participant_type": "Type"},
    title="Medal rate by actual competition days (post-event)",
)
fig_days.update_yaxes(tickformat=".0%")
style(fig_days, 340)

fig_stages = px.line(
    rate_stages,
    x="n_distinct_stages",
    y="medal_rate",
    color="participant_type",
    markers=True,
    hover_data=["entries", "medal_entries"],
    labels={"n_distinct_stages": "Distinct stages in results", "medal_rate": "Medal rate", "participant_type": "Type"},
    title="Medal rate by actual stages reached (post-event)",
)
fig_stages.update_yaxes(tickformat=".0%")
style(fig_stages, 340)

# ---------------------------------------------------------------- torch route
torch_plot = torch.copy()
torch_plot["date_start_dt"] = pd.to_datetime(torch_plot["date_start"], errors="coerce").dt.tz_localize(None)
torch_plot["date_end_dt"] = pd.to_datetime(torch_plot["date_end"], errors="coerce").dt.tz_localize(None)
torch_plot["stage_y"] = torch_plot["stage_number"].fillna(0)
torch_plot["city_plot"] = torch_plot["city"].fillna("(multi-city / route)")
fig_torch = px.scatter(
    torch_plot,
    x="date_start_dt",
    y="stage_y",
    hover_name="title",
    hover_data={"city_plot": True, "date_start_dt": True, "date_end_dt": True, "stage_number": True},
    labels={"date_start_dt": "Start date", "stage_y": "Stage number (0 = pre-relay milestone)", "city_plot": "City"},
    title="Olympic torch route: 73 stages and milestones (16 Apr - 26 Jul 2024)",
)
fig_torch.update_traces(marker=dict(size=8, color="#0b63b6", line=dict(width=1, color="white")))
style(fig_torch, 360)
torch_table = torch[["stage_number", "title", "city", "date_start", "date_end"]].copy()
torch_table["date_start"] = torch_table["date_start"].astype(str).str.slice(0, 16)
torch_table["date_end"] = torch_table["date_end"].astype(str).str.slice(0, 16)
torch_table = torch_table.rename(columns={
    "stage_number": "Stage", "title": "Stage title", "city": "City",
    "date_start": "Start", "date_end": "End",
})

# ---------------------------------------------------------------- build UI
def build():
    gr.Markdown(
        "## Competition Arena & Schedule\n"
        "Explore the Paris 2024 competition calendar, venues and timing patterns using the cleaned final schedule, "
        "preliminary schedule, venue coordinates and results-derived entry tables. All times are **Paris local time**. "
        "Timing and progression patterns are **descriptive associations**, not causal effects."
    )
    gr.HTML(kpi_html([
        ("Non-ceremony sessions", f"{non_ceremony:,}"),
        ("Sports", len(sports)),
        ("Venues", len(venues_summary)),
        ("Medal events", f"{medal_events:,}"),
        ("Medal + bronze sessions", f"{medal_sessions:,}"),
        ("Competition days", days_count),
    ]))

    with gr.Accordion("Venue map & venue summary", open=True):
        gr.Markdown(
            "All **35 venues** have documented coordinates. The map shows the 34 venues in metropolitan France; "
            "Surfing is held in **Teahupo'o, Tahiti (French Polynesia)** and appears in the table below."
        )
        gr.Plot(fig_venue_map, show_label=False)
        if not tahiti.empty:
            t = tahiti.iloc[0]
            gr.Markdown(
                f"**Outside metropolitan France:** {t['venue']} ({t['city']}, {t['country']}) - "
                f"{int(t['sessions'])} sessions, {int(t['medal_events'])} medal events, coordinates "
                f"{t['latitude']:.3f}, {t['longitude']:.3f}."
            )
        gr.Markdown(f"### Venue summary ({venue_sessions_total:,} mapped sessions)")
        gr.Dataframe(venue_table.round(3), label="Venues (35)", max_height=340, wrap=False)

    gr.Markdown("### Interactive schedule timeline")
    gr.Markdown(
        "Pick a sport, venue (`All venues`) and status to see its planned sessions as a Gantt timeline. "
        "Each row is an event; bars are sessions coloured by medal type."
    )
    with gr.Row():
        sport_dd = gr.Dropdown(sports, value=default_sport, label="Sport")
        venue_dd = gr.Dropdown(["All venues"] + venues, value="All venues", label="Venue")
        status_dd = gr.Dropdown(["All", "FINISHED", "CANCELLED", "SCHEDULED"], value="All", label="Status")
    initial_fig, initial_note = timeline(default_sport, "All venues", "All")
    timeline_note = gr.Markdown(value=initial_note)
    timeline_plot = gr.Plot(value=initial_fig, show_label=False)
    for control in [sport_dd, venue_dd, status_dd]:
        control.change(timeline, [sport_dd, venue_dd, status_dd], [timeline_plot, timeline_note])

    with gr.Accordion("Preliminary vs final schedule", open=True):
        gr.Markdown(
            "Compare the cleaned preliminary schedule with the final schedule. Session counts and medal sessions "
            "changed for some sports and days between versions."
        )
        gr.Dataframe(overall_table, label="Overall comparison", max_height=260)
        with gr.Row():
            gr.Plot(fig_daily, show_label=False)
            gr.Plot(fig_sport_diff, show_label=False)
        gr.Markdown("### Per-sport comparison (sorted by absolute session difference)")
        gr.Dataframe(sport_compare, label="45 sports", max_height=320, wrap=False)

    with gr.Accordion("Schedule & timing patterns (descriptive)", open=True):
        gr.Markdown(
            "Medal-session time bands mix different event formats and field sizes, so differences in entry-level "
            "medal rates are **descriptive associations, not causal effects of timing**."
        )
        with gr.Row():
            gr.Plot(fig_band, show_label=False)
            gr.Dataframe(band_table.round(4), label="Medal rate by time band", max_height=260)
        with gr.Row():
            country_dd = gr.Dropdown(list(country_band_labels), value=default_country_label, label="Country (time-band profile)")
        c_initial_fig, c_initial_table = country_time_band(default_country_label)
        with gr.Row():
            country_band_plot = gr.Plot(c_initial_fig, show_label=False)
            country_band_table = gr.Dataframe(c_initial_table.round(4), label="Country x time band", max_height=260)
        country_dd.change(country_time_band, country_dd, [country_band_plot, country_band_table])

        gr.Markdown(
            "### Progression and rest patterns (post-event, not used as model predictors)\n"
            "These tables describe what happened **after** competition (rounds completed and rest days between "
            "actual competition days). They are shown for interpretation only and are excluded from Model B predictors."
        )
        with gr.Row():
            gr.Plot(fig_rest, show_label=False)
            gr.Dataframe(rest_table.round(3), label="Rest / rounds summary", max_height=260)
        with gr.Row():
            gr.Plot(fig_days, show_label=False)
            gr.Plot(fig_stages, show_label=False)

    with gr.Accordion("Olympic torch route (optional extra)", open=False):
        gr.Markdown(
            f"The cleaned torch route has **{len(torch):,} rows**, **{torch['city'].nunique()} cities** and "
            "**68 numbered relay stages** (plus lighting, handover, crossing and epilogue milestones)."
        )
        gr.Plot(fig_torch, show_label=False)
        gr.Dataframe(torch_table, label="Torch route stages", max_height=300, wrap=False)

    return None
