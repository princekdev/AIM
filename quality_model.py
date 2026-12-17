"""Module 2: Decision Tree for PASS / FAIL."""
import joblib, pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from data import ROOT, load

FEATURES = ["Temperature", "Pressure", "Production Time"]
PATH = ROOT / "models" / "quality_model.joblib"

def train():
    df = load("quality")
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df["Quality"], test_size=0.2, random_state=42, stratify=df["Quality"])
    model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, random_state=42).fit(Xtr, ytr)
    pred = model.predict(Xte)
    kw = {"pos_label": "FAIL", "zero_division": 0}   # FAIL (defect) is the positive class
    bundle = {"model": model, "cm": confusion_matrix(yte, pred, labels=["PASS", "FAIL"]),
              "metrics": {"Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred, **kw),
                          "Recall": recall_score(yte, pred, **kw), "F1-score": f1_score(yte, pred, **kw)}}
    PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, PATH)
    return bundle

def predict(model, temp, pressure, minutes):
    """Return label, class probabilities and the tree rules that led to it."""
    row = pd.DataFrame([[temp, pressure, minutes]], columns=FEATURES)
    label = model.predict(row)[0]
    probs = dict(zip(model.classes_, model.predict_proba(row)[0]))
    t, rules = model.tree_, []
    for node in model.decision_path(row).indices:
        f = t.feature[node]
        if f >= 0:
            op = "≤" if row.iloc[0, f] <= t.threshold[node] else ">"
            rules.append(f"{FEATURES[f]} = {row.iloc[0, f]:g} is {op} {t.threshold[node]:.1f}")
    return label, probs, rules
