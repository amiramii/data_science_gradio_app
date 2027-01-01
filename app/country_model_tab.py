"""Country Medal Predictor tab (Model A, Imene)."""
import numpy as np
import pandas as pd
import gradio as gr
import plotly.express as px

from ui_utils import METRICS, kpi_html, read, style

predictions = read(METRICS / "country_medal_predictions.csv", dtype={"country_code": "string"})
features = read(METRICS / "country_medal_features.csv", dtype={"country_code": "string"})
importance = read(METRICS / "country_medal_feature_importance.csv")
metrics = read(METRICS / "country_medal_model_metrics.csv").iloc[0]
comparison = read(METRICS / "country_medal_model_comparison.csv")

Q80 = float(metrics["interval_80_half_width"])
MODEL_NAME = str(metrics["model"])

FEATURE_LABELS = {
    "athletes_n": "Athletes entered",
    "athletes_female_share": "Share of women athletes",
    "athletes_mean_age": "Average athlete age",
    "athletes_mean_height_cm": "Average height (cm)",
    "athletes_height_missing_share": "Height missing share",
    "athletes_under20_share": "Share of athletes under 20",
    "athletes_30plus_share": "Share of athletes 30+",
    "athletes_disciplines_n": "Disciplines represented",
    "entries_n": "Participant entries",
    "entries_person_n": "Person entries",
    "entries_team_n": "Team entries",
    "entries_team_share": "Team-entry share",
    "entries_events_n": "Events entered",
    "entries_sports_n": "Sports entered",
    "entries_women_share": "Women's event share",
    "entries_mixed_share": "Mixed event share",
    "person_events_n": "Events with person entries",
    "team_events_n": "Events with team entries",
    "entries_per_athlete": "Entries per athlete",
    "entries_per_entered_event": "Entries per entered event",
    "teams_n": "Teams entered",
    "teams_mean_size": "Average team size",
    "teams_mean_female_share": "Teams' female share",
    "teams_mean_age": "Average team age",
    "teams_mean_coaches": "Coaches per team",
    "coaches_n": "Coaches",
    "coaches_female_share": "Share of women coaches",
    "coaches_mean_age": "Average coach age",
}

labels = {}
for _, row in predictions.iterrows():
    code = str(row["country_code"])
    labels[f"{code} - {row['country']}"] = code
default_label = next((l for l in labels if l.startswith("USA - ")), next(iter(labels)))


def _fmt_value(feature, value):
    if pd.isna(value):
        return "n/a"
    if "share" in feature:
        return f"{value:.1%}"
    if feature.endswith("_cm"):
        return f"{value:.1f} cm"
    if feature in {"athletes_mean_age", "teams_mean_age", "coaches_mean_age", "teams_mean_size", "teams_mean_coaches", "entries_per_athlete", "entries_per_entered_event"}:
        return f"{value:.2f}"
    return f"{value:,.0f}"


def predict_country(label):
    code = labels.get(label, str(label).split(" - ")[0])
    p = predictions[predictions["country_code"] == code]
    f = features[features["country_code"] == code]
    if p.empty or f.empty:
        return "No prediction available for this NOC.", style(px.bar(title="No data"), 300), pd.DataFrame()

    row = p.iloc[0]
    frow = f.iloc[0]
    idx = f.index[0]
    est = float(row["oof_predicted_total_medals"])
    low = max(0.0, est - Q80)
    high = est + Q80
    actual = int(row["target_total_medals"])
    diff = est - actual

    summary = (
        f"### {row['country']} ({code})\n"
        f"- **Out-of-fold predicted total medals:** **{est:.1f}** "
        f"(empirical 80% range **{low:.1f} to {high:.1f}**)\n"
        f"- **Actual Paris 2024 total (reference):** {actual} (difference {diff:+.1f})\n"
        f"- **Delegation profile:** {int(frow['athletes_n']):,} athletes, {int(frow['entries_n']):,} entries in "
        f"{int(frow['entries_events_n']):,} events across {int(frow['entries_sports_n'])} sports, "
        f"{int(frow['teams_n']):,} teams, {int(frow['coaches_n']):,} coaches.\n"
        "- For Paris 2024 NOCs the headline estimate is **out-of-fold** (not the model's memorized in-sample fit), "
        "so it reflects realistic generalisation. The saved model is refit on all 206 NOCs for reuse."
    )

    driver_rows = []
    for _, imp in importance.head(10).iterrows():
        feat = imp["feature"]
        val = frow[feat]
        if pd.isna(val):
            pct = np.nan
        else:
            pct = float((features[feat].dropna() <= val).mean() * 100)
        driver_rows.append({
            "feature": FEATURE_LABELS.get(feat, feat),
            "value": _fmt_value(feat, val),
            "percentile_among_nocs": round(pct, 1) if not pd.isna(pct) else np.nan,
            "rmse_increase_if_shuffled": round(float(imp["rmse_increase_mean"]), 3),
        })
    drivers = pd.DataFrame(driver_rows)
    drivers_display = drivers.rename(columns={
        "feature": "Driver", "value": "Value for this NOC",
        "percentile_among_nocs": "Percentile among 206 NOCs",
        "rmse_increase_if_shuffled": "Importance (RMSE increase)",
    })

    plot_df = drivers.head(8).dropna(subset=["percentile_among_nocs"]).sort_values("percentile_among_nocs")
    if plot_df.empty:
        fig = style(px.bar(title="No driver percentiles available"), 360)
    else:
        fig = px.bar(
            plot_df,
            x="percentile_among_nocs",
            y="feature",
            orientation="h",
            color="percentile_among_nocs",
            color_continuous_scale="Blues",
            range_color=[0, 100],
            hover_data={"value": True, "rmse_increase_if_shuffled": True},
            labels={
                "percentile_among_nocs": "Percentile among 206 NOCs",
                "feature": "",
                "value": "Feature value",
                "rmse_increase_if_shuffled": "Global importance",
            },
            title=f"{row['country']} - delegation profile on the top model drivers",
        )
        fig.update_xaxes(range=[0, 100])
        fig.update_coloraxes(showscale=False)
        style(fig, 360)

    return summary, fig, drivers_display


def build():
    gr.Markdown(
        "## Country Medal Predictor\n"
        "Predict the **total number of medals** a participating NOC could win from pre-competition delegation features "
        "(athletes, teams, coaches and entered events). No medal, rank or outcome information is used as a feature."
    )
    gr.Markdown(
        "**How to read this:** choose a participating NOC to see its out-of-fold predicted total, empirical 80% "
        "prediction range and the delegation traits driving the model. Predictions are **associations from a single "
        "Games edition** and are not causal forecasts. In-sample model fit on the training NOCs is optimistic; "
        "the out-of-fold estimate shown here is the honest historical estimate."
    )
    initial_summary, initial_fig, initial_drivers = predict_country(default_label)
    country_dd = gr.Dropdown(list(labels), value=default_label, label="Participating NOC (206)")
    summary = gr.Markdown(initial_summary)
    with gr.Row():
        driver_plot = gr.Plot(initial_fig, show_label=False)
        driver_table = gr.Dataframe(initial_drivers, label="Top model drivers for this NOC", max_height=300, wrap=False)
    country_dd.change(predict_country, country_dd, [summary, driver_plot, driver_table])

    with gr.Accordion("Model performance, comparison and feature importance", open=False):
        gr.Markdown(
            f"**Selected model:** `{MODEL_NAME}` (Extra Trees on `log1p(total medals)`), trained on 206 participating NOCs "
            f"with 114 zero-medal NOCs included.\n\n"
            f"- Repeated 5-fold CV (3 repeats): RMSE **{metrics['cv_rmse_mean']:.2f} ± {metrics['cv_rmse_std']:.2f}**, "
            f"MAE **{metrics['cv_mae_mean']:.2f}**, R² **{metrics['cv_r2_mean']:.3f}**, "
            f"Spearman **{metrics['cv_spearman_mean']:.3f}**.\n"
            f"- Single 5-fold out-of-fold evaluation: RMSE **{metrics['oof_rmse']:.2f}**, MAE **{metrics['oof_mae']:.2f}**, "
            f"R² **{metrics['oof_r2']:.3f}**, Spearman **{metrics['oof_spearman']:.3f}**.\n"
            f"- Empirical 80% interval half-width: **±{metrics['interval_80_half_width']:.2f}** medals "
            f"({metrics['interval_80_oof_coverage']:.1%} OOF coverage); 90% interval ±{metrics['interval_90_half_width']:.2f} "
            f"({metrics['interval_90_oof_coverage']:.1%} coverage).\n"
            "- Main limitation: delegation size and number of entered events dominate; errors are larger for the largest delegations."
        )
        comparison_display = comparison[["model", "rmse_mean", "rmse_std", "mae_mean", "r2_mean", "spearman_mean"]].rename(columns={
            "model": "Candidate model", "rmse_mean": "RMSE mean", "rmse_std": "RMSE std",
            "mae_mean": "MAE mean", "r2_mean": "R² mean", "spearman_mean": "Spearman mean",
        }).round(3)
        gr.Dataframe(comparison_display, label="Model comparison (repeated 5-fold CV)", max_height=260)
        gr.Markdown("### Feature importance (permutation importance on the final model; descriptive, in-sample)")
        imp_plot = importance.head(12).sort_values("rmse_increase_mean")
        fig_imp = px.bar(
            imp_plot,
            x="rmse_increase_mean",
            y="feature",
            orientation="h",
            error_x="rmse_increase_std",
            color="rmse_increase_mean",
            color_continuous_scale="Blues",
            labels={"rmse_increase_mean": "RMSE increase when shuffled", "feature": "Feature"},
            title="Top 12 features - Model A",
        )
        fig_imp.update_coloraxes(showscale=False)
        gr.Plot(style(fig_imp, 380), show_label=False)
    return None
