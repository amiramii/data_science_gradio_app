"""Medal Likelihood tab (Model B, Imene)."""
import json

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ui_utils import CLEAN, GOLD, METRICS, MODELS, read, style

predictions = read(METRICS / "entry_medal_predictions.csv", dtype={"code": "string", "country_code": "string"})
results = read(CLEAN / "results_clean.csv", dtype={"participant_code": "string", "participant_name": "string"})
importance = read(METRICS / "medal_likelihood_feature_importance.csv")
metrics_df = read(METRICS / "medal_likelihood_model_metrics.csv")
comparison = read(METRICS / "medal_likelihood_model_comparison.csv")

metadata_path = MODELS / "schedule_medal_model_metadata.json"
metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
MODEL_NAME = metadata.get("model", "hgb_schedule")
BASELINE_FEATURES = metadata.get("baseline_features", [])
SCHEDULE_FEATURES = metadata.get("schedule_features", [])
ALL_FEATURES = BASELINE_FEATURES + SCHEDULE_FEATURES

# Attach human-readable participant names and feature values.
names = results[["participant_type", "participant_code", "participant_name"]].dropna().copy()
names["participant_type"] = names["participant_type"].astype(str)
names["participant_code"] = names["participant_code"].astype(str)
names = names.drop_duplicates(["participant_type", "participant_code"]).rename(columns={"participant_code": "code", "participant_name": "_name"})
predictions = predictions.merge(names, on=["participant_type", "code"], how="left")
predictions["name"] = predictions["_name"].fillna(predictions["code"]).astype(str)

feature_path = METRICS / "entry_medal_features.csv"
if feature_path.exists() and ALL_FEATURES:
    feat = read(feature_path)
    keep = list(dict.fromkeys(["event_key", "participant_type", "participant_code"] + ALL_FEATURES))
    feat = feat.reindex(columns=keep)
    overlap = [c for c in feat.columns if c not in ["event_key", "participant_type", "participant_code"] and c in predictions.columns]
    feat = feat.drop(columns=overlap).rename(columns={"participant_code": "code"})
    predictions = predictions.merge(feat, on=["event_key", "participant_type", "code"], how="left")

FEATURE_LABELS = {
    "event_entries_n": "Entrants in event",
    "country_entries_n": "Country entries",
    "country_events_n": "Country events",
    "country_sports_n": "Country sports",
    "country_team_entry_share": "Country team-entry share",
    "country_person_entries_n": "Country person entries",
    "country_team_entries_n": "Country team entries",
    "participant_type": "Entry type",
    "gender": "Gender category",
    "discipline_name": "Sport",
    "time_band": "Medal time band",
    "medal_venue": "Medal venue",
    "venue_city": "Venue city",
    "medal_hour": "Medal session hour",
    "medal_day_index": "Medal day index (from 24 Jul)",
    "event_start_day_index": "Event start day index (from 24 Jul)",
    "n_sessions": "Planned sessions",
    "n_competition_days": "Planned competition days",
    "n_phases": "Planned phases",
    "event_span_days": "Planned event span (days)",
    "max_gap_days": "Max planned gap (days)",
    "has_bronze_session": "Has bronze session",
    "n_bronze_sessions": "Bronze sessions",
    "medal_duration_min": "Medal session duration (min)",
}

# Group entries by event so the picker stays light and searchable.
EVENT_ENTRIES = {}
for event_key, sub in predictions.groupby("event_key", sort=False):
    sub = sub.sort_values("predicted_probability", ascending=False).reset_index(drop=True)
    seen, labels = {}, []
    for _, row in sub.iterrows():
        base = f"{row['name']} ({row['code']}) - {row['country_code']} - {row['participant_type']}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        labels.append(base if count == 1 else f"{base} [{count}]")
    EVENT_ENTRIES[event_key] = (sub, labels, {lab: i for i, lab in enumerate(labels)})

EVENT_CHOICES = sorted(EVENT_ENTRIES)
default_event = "Athletics | Men's 100m" if "Athletics | Men's 100m" in EVENT_ENTRIES else EVENT_CHOICES[0]


def _input_value(feature, value):
    if pd.isna(value):
        return "n/a"
    if feature == "country_team_entry_share":
        return f"{value:.1%}"
    if isinstance(value, (np.integer, int)):
        return f"{value:,}"
    if isinstance(value, (np.floating, float)):
        if float(value).is_integer():
            return f"{value:,.0f}"
        return f"{value:.2f}"
    return str(value)


def entry_detail(event_key, entry_label):
    if event_key not in EVENT_ENTRIES:
        event_key = default_event
    sub, labels, idxmap = EVENT_ENTRIES[event_key]
    if entry_label not in idxmap:
        entry_label = labels[0]
    idx = idxmap[entry_label]
    row = sub.iloc[idx]
    prob = float(row["predicted_probability"])
    base_prob = float(row["baseline_probability_hgb"])
    schedule_prob = float(row["schedule_probability_hgb"])
    delta = prob - base_prob
    rank = int((sub["predicted_probability"] > prob).sum() + 1)
    n_entries = len(sub)
    event_rate = float(sub["won_medal"].mean())

    summary = (
        f"### {row['name']} - {row['country_code']} ({row['participant_type']})\n"
        f"**Event:** {row['discipline']} | {row['event']}\n\n"
        f"- **Predicted medal likelihood:** **{prob:.1%}** (selected model: HGB + planned schedule, out-of-fold)\n"
        f"- **Baseline HGB (no schedule features):** {base_prob:.1%} | schedule vs baseline: **{delta:+.1%}**\n"
        f"- **Rank within event:** {rank} of {n_entries} entries by predicted probability\n"
        f"- **Actual Paris 2024 outcome (evaluation only):** "
        f"{'Won a medal' if int(row['won_medal']) == 1 else 'No medal'} | event medal rate {event_rate:.1%}\n\n"
        "> **Association, not causation.** Schedule timing is not shown to cause a medal; this model describes "
        "how entry context and planned schedule slots associate with medal outcomes in one Games edition. "
        "Post-event progression, rounds reached and actual rest days are not used as predictors."
    )

    fig_compare = go.Figure()
    fig_compare.add_trace(go.Bar(x=["HGB baseline", "HGB + planned schedule"], y=[base_prob, prob],
                                 marker_color=["#5bb3e8", "#0b63b6"],
                                 text=[f"{base_prob:.1%}", f"{prob:.1%}"], textposition="outside"))
    fig_compare.update_yaxes(range=[0, 1], tickformat=".0%", title="Predicted medal probability")
    fig_compare.update_layout(title="Selected entry: baseline vs planned schedule", showlegend=False)
    style(fig_compare, 350)

    plot_sub = pd.concat([sub.head(12), sub.iloc[[idx]]]).drop_duplicates(subset=["code"]).copy()
    plot_sub["short_label"] = plot_sub["name"] + " (" + plot_sub["country_code"] + ")"
    plot_sub["selected"] = [i == idx for i in plot_sub.index]
    plot_sub = plot_sub.sort_values("predicted_probability")
    fig_event = px.bar(
        plot_sub,
        x="predicted_probability",
        y="short_label",
        orientation="h",
        color="selected",
        color_discrete_map={True: "#d4af37", False: "#0b63b6"},
        hover_data={"predicted_probability": ":.1%", "baseline_probability_hgb": ":.1%", "participant_type": True},
        labels={"predicted_probability": "Predicted medal probability", "short_label": "", "selected": "Selected entry"},
        title=f"Top entries in {event_key}",
    )
    fig_event.update_xaxes(tickformat=".0%")
    fig_event.update_layout(showlegend=False)
    style(fig_event, 400)

    table = sub[
        ["name", "code", "country_code", "participant_type", "predicted_probability",
         "baseline_probability_hgb", "schedule_probability_hgb", "won_medal"]
    ].copy()
    table["selected"] = ["Yes" if i == idx else "" for i in table.index]
    table["schedule_delta"] = table["schedule_probability_hgb"] - table["baseline_probability_hgb"]
    table["outcome"] = np.where(table["won_medal"] == 1, "Medal", "No medal")
    table = table[["selected", "name", "code", "country_code", "participant_type", "predicted_probability",
                   "baseline_probability_hgb", "schedule_delta", "outcome"]]
    table = table.rename(columns={
        "selected": "Selected", "name": "Participant", "code": "Code", "country_code": "Country",
        "participant_type": "Type", "predicted_probability": "Predicted probability",
        "baseline_probability_hgb": "Baseline HGB", "schedule_delta": "Schedule delta",
        "outcome": "Actual outcome (eval)",
    })
    for col in ["Predicted probability", "Baseline HGB", "Schedule delta"]:
        table[col] = table[col].round(4)

    if ALL_FEATURES and all(f in row.index for f in ALL_FEATURES):
        inputs = pd.DataFrame({
            "Feature": [FEATURE_LABELS.get(f, f) for f in ALL_FEATURES],
            "Group": ["Baseline" if f in BASELINE_FEATURES else "Planned schedule" for f in ALL_FEATURES],
            "Value": [_input_value(f, row[f]) for f in ALL_FEATURES],
        })
    else:
        inputs = pd.DataFrame(columns=["Feature", "Group", "Value"])

    return summary, fig_compare, fig_event, table, inputs


def build():
    gr.Markdown(
        "## Medal Likelihood\n"
        "Estimate the probability that a **participant-event entry** (one person or one team in one event) wins any "
        "medal, using pre-competition entry context and planned schedule features only."
    )
    gr.Markdown(
        "> **Association, not causation.** These probabilities are predictive associations from Paris 2024, not causal "
        "effects of schedule timing or delegation size. Event-grouped cross-validation was used, and post-event "
        "progression/round/rest-day variables were excluded to prevent leakage."
    )
    first_sub, first_labels, _ = EVENT_ENTRIES[default_event]
    initial = entry_detail(default_event, first_labels[0])

    with gr.Row():
        event_dd = gr.Dropdown(EVENT_CHOICES, value=default_event, label="Event (329 medal events)", filterable=True)
        entry_dd = gr.Dropdown(first_labels, value=first_labels[0], label="Entry in selected event", filterable=True)
    summary = gr.Markdown(initial[0])
    with gr.Row():
        fig_compare = gr.Plot(initial[1], show_label=False)
        fig_event = gr.Plot(initial[2], show_label=False)
    with gr.Row():
        entry_table = gr.Dataframe(initial[3], label="Entries in this event (sorted by predicted probability)", max_height=320, wrap=False)
        inputs_table = gr.Dataframe(initial[4], label="Model inputs for the selected entry", max_height=320, wrap=False)

    def on_event(event_key):
        sub, labels, _ = EVENT_ENTRIES.get(event_key, EVENT_ENTRIES[default_event])
        detail = entry_detail(event_key, labels[0])
        return gr.update(choices=labels, value=labels[0]), *detail

    event_dd.change(on_event, event_dd, [entry_dd, summary, fig_compare, fig_event, entry_table, inputs_table])
    entry_dd.change(entry_detail, [event_dd, entry_dd], [summary, fig_compare, fig_event, entry_table, inputs_table])

    with gr.Accordion("Model performance, feature importance and leakage notes", open=False):
        gr.Markdown(
            f"**Selected model:** `{MODEL_NAME}` - HistGradientBoosting on 8,520 entries from 329 events, evaluated with "
            "5-fold `StratifiedGroupKFold` grouped by event (12.25% medal entries).\n\n"
            "**Leakage guard:** `won_medal` is the target only. Post-event progression tables "
            "(`timing_entry_progression.csv`, `rest_rounds_summary.csv`, `medal_rate_by_stages.csv`, "
            "`medal_rate_by_competition_days.csv`) are never used as predictors; only planned schedule fields enter the model.\n\n"
            "**Honest result:** planned schedule features add only a small change in discrimination over the baseline "
            "(higher PR-AUC, slightly lower ROC-AUC; see table). Medal likelihood is driven mainly by event field size "
            "and country participation context."
        )
        metrics_display = metrics_df.rename(columns={
            "variant": "Variant", "model": "Model", "n_entries": "Entries", "n_events": "Events",
            "positive_rate": "Positive rate", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
            "log_loss": "Log loss", "brier": "Brier",
        })
        gr.Dataframe(metrics_display.round(4), label="Baseline vs baseline + planned schedule (pooled out-of-fold)", max_height=240)
        comp_display = comparison[["model", "feature_set", "roc_auc", "pr_auc", "log_loss", "brier"]].rename(columns={
            "model": "Candidate model", "feature_set": "Feature set", "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC", "log_loss": "Log loss", "brier": "Brier",
        }).round(4)
        gr.Dataframe(comp_display, label="All candidate models (same event-grouped folds)", max_height=240)
        imp_plot = importance.head(12).sort_values("roc_auc_decrease_mean")
        fig_imp = px.bar(
            imp_plot,
            x="roc_auc_decrease_mean",
            y="feature",
            orientation="h",
            color="group",
            color_discrete_map={"baseline": "#0b63b6", "schedule": GOLD},
            error_x="roc_auc_decrease_std",
            labels={"roc_auc_decrease_mean": "ROC-AUC decrease when shuffled", "feature": "", "group": "Feature group"},
            title="Top 12 features - Model B (permutation importance, descriptive)",
        )
        gr.Plot(style(fig_imp, 380), show_label=False)
    return None
