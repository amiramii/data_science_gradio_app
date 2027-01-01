import ast
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent


def as_list(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []


# 1. One row per athlete
df = pd.read_csv(ROOT / "data/raw/athletes.csv")
medallists = pd.read_csv(ROOT / "data/processed/medallists_clean.csv")
id_col = "code_athlete" if "code_athlete" in medallists.columns else "code"
df["medal"] = df["code"].astype(str).isin(medallists[id_col].astype(str)).astype(int)
born = pd.to_datetime(df["birth_date"], errors="coerce")
df["age"] = ((pd.Timestamp("2024-07-26") - born).dt.days // 365.25)
df["sport"] = df["disciplines"].map(lambda v: (as_list(v) or ["Unknown"])[0])
df["n_events"] = df["events"].map(lambda v: len(as_list(v)))
df["delegation"] = df.groupby("country_code")["code"].transform("count")
df = df.dropna(subset=["age", "gender", "country_code"])
print(f"{len(df)} athletes, {df['medal'].mean():.1%} won a medal")

features = ["age", "gender", "sport", "n_events", "delegation"]
X, y = df[features], df["medal"]
# Keep teammates (same country and sport) on the same side of the split
groups = df["country_code"] + "-" + df["sport"]
train, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))


def pipeline(model):
    prep = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["gender", "sport"]),
        (StandardScaler(), ["age", "n_events", "delegation"]))
    return make_pipeline(prep, model)


# 2. Compare two models on the training data only
models = {
    "Logistic regression": pipeline(LogisticRegression(max_iter=2000)),
    "Random forest": pipeline(RandomForestClassifier(300, min_samples_leaf=10, random_state=42)),
}
cv = StratifiedGroupKFold(5, shuffle=True, random_state=1)
scores = {}
for name, model in models.items():
    scores[name] = cross_val_score(model, X.iloc[train], y.iloc[train], groups=groups.iloc[train],
                                   cv=cv, scoring="average_precision").mean()
    print(f"{name}: CV PR-AUC = {scores[name]:.3f}")

# 3. Test the winner once, then save it
best = max(scores, key=scores.get)
model = models[best].fit(X.iloc[train], y.iloc[train])
test_score = average_precision_score(y.iloc[test], model.predict_proba(X.iloc[test])[:, 1])
print(f"Best: {best}. Test PR-AUC = {test_score:.3f} (random guessing = {y.iloc[test].mean():.3f})")

(ROOT / "artifacts").mkdir(exist_ok=True)
joblib.dump({
    "model": model,
    "name": best,
    "sports": sorted(df["sport"].unique()),
    "delegations": df.groupby("country_code")["delegation"].first().to_dict(),
    "typical": {"age": df["age"].median(), "gender": df["gender"].mode()[0],
                "sport": df["sport"].mode()[0], "n_events": df["n_events"].median(),
                "delegation": df["delegation"].median()},
}, ROOT / "artifacts/medal_model.joblib")
print("Saved artifacts/medal_model.joblib")
