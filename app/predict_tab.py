from pathlib import Path
import gradio as gr
import joblib
import pandas as pd

saved = joblib.load(Path(__file__).resolve().parent.parent / "artifacts" / "medal_model.joblib")
model, typical = saved["model"], saved["typical"]
LABELS = {"age": "Age", "gender": "Gender", "sport": "Sport",
          "n_events": "Number of events", "delegation": "Country team size"}


def chance(row):
    return model.predict_proba(pd.DataFrame([row]))[0, 1]


def predict(age, gender, sport, n_events, country):
    row = {"age": age, "gender": gender, "sport": sport, "n_events": n_events,
           "delegation": saved["delegations"][country]}
    p = chance(row)
    # Explanation: how much does each value change the result, compared with a typical one?
    effects = [[LABELS[k], round(100 * (p - chance({**row, k: typical[k]})), 1)] for k in row]
    return ({"Medal": float(p), "No medal": float(1 - p)},
            pd.DataFrame(effects, columns=["Input", "Effect (percentage points)"]))


def build():
    gr.Markdown(f"Estimated from Paris 2024 patterns only ({saved['name']}). Not a forecast.")
    age = gr.Slider(12, 70, value=26, step=1, label="Age")
    gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
    sport = gr.Dropdown(saved["sports"], value=typical["sport"], label="Sport")
    n_events = gr.Slider(1, 8, value=1, step=1, label="Number of events")
    countries = sorted(saved["delegations"])
    country = gr.Dropdown(countries, value="ALG" if "ALG" in countries else countries[0],
                          label="Country (NOC)")
    button = gr.Button("Predict", variant="primary")
    result = gr.Label(label="Estimated probability")
    table = gr.Dataframe(label="What moved the estimate")
    button.click(predict, [age, gender, sport, n_events, country], [result, table])


if __name__ == "__main__":
    with gr.Blocks() as demo:
        build()
    demo.launch()
