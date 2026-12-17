from datetime import datetime
import joblib, matplotlib.pyplot as plt, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.tree import plot_tree
import production_model as pm, quality_model as qm
from data import ROOT, PRODUCTS, MACHINES, load

st.set_page_config("Production AI", "🏭", layout="wide")
BLUE, NAVY, GREEN, RED = "#2563eb", "#0f1f3d", "#15803d", "#c62828"
COLORS = {"PASS": GREEN, "FAIL": RED}
st.markdown(f"""<style>
.stApp{{background:#eef1f6}} .block-container{{padding:3.5rem 2rem 2rem;max-width:1500px}}
[data-testid=stSidebar]{{background:{NAVY}}} [data-testid=stSidebar] *{{color:#e5ecf8}}
.head{{background:{NAVY};color:#fff;padding:18px 24px;border-radius:8px;border-left:6px solid {BLUE};margin-bottom:16px}}
.head h2{{color:#fff;margin:0;padding:0}} .head p{{margin:4px 0 0;color:#b9c6de}}
.card{{background:#fff;border:1px solid #d9dfe9;border-top:4px solid var(--c);border-radius:8px;padding:14px 18px;margin-bottom:12px}}
.card span{{color:#5b6678;font-size:.9rem}} .card b{{display:block;font-size:1.8rem;color:{NAVY}}}
[data-testid=stForm],[data-testid=stPlotlyChart]{{background:#fff;border:1px solid #d9dfe9;border-radius:8px;padding:10px}}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def get_model(kind):
    module = pm if kind == "p" else qm
    try:
        return joblib.load(module.PATH)
    except Exception:            # missing or unreadable file: retrain
        return module.train()

def history(kind):
    path = ROOT / "history" / f"{kind}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def save(kind, row):
    path = ROOT / "history" / f"{kind}.csv"
    path.parent.mkdir(exist_ok=True)
    row = {"Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **row}
    pd.concat([history(kind), pd.DataFrame([row])]).to_csv(path, index=False)

def header(title, text):
    st.markdown(f'<div class="head"><h2>{title}</h2><p>{text}</p></div>', unsafe_allow_html=True)

def cards(items):
    for col, (label, value, color) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card" style="--c:{color}"><span>{label}</span><b>{value}</b></div>', unsafe_allow_html=True)

def chart(fig, col=st, height=330):
    # Reserve room for tick labels and axis titles so Plotly does not clip or
    # draw them on top of each other, especially in the two-column charts.
    fig.update_layout(height=height, margin=dict(l=70, r=30, t=55, b=70), paper_bgcolor="white",
                      plot_bgcolor="white", font_color=NAVY)
    fig.update_xaxes(automargin=True, title_standoff=12)
    fig.update_yaxes(automargin=True, title_standoff=12)
    col.plotly_chart(fig, theme=None)

def prob_chart(probs, col=st):
    chart(px.bar(x=list(probs), y=[float(v) for v in probs.values()], color=list(probs), color_discrete_map=COLORS,
                 labels={"x": "Class", "y": "Probability"}, title="Class probabilities", range_y=[0, 1]), col, 260)

def table(df):
    if df.empty:
        st.info("No records yet. Make a prediction to fill this table.")
    else:
        st.dataframe(df, hide_index=True)

try:
    P, Q = get_model("p"), get_model("q")
    prod, qual = load("production"), load("quality")
except Exception as e:
    st.error(f"Could not load data or models: {e}. Delete the dataset and models folders, then run train_model.py.")
    st.stop()

st.sidebar.title("🏭 Production AI")
page = st.sidebar.radio("Navigation", ["📊 Overview", "⏱️ Time Prediction", "✅ Quality Prediction",
                        "🔗 Integrated Prediction",                        "🗂️ Dataset Explorer", "📈 Model Performance", "📄 Reports and History"])
st.sidebar.caption("Academic demo built on synthetic data.")

if page == "📊 Overview":
    header("Manufacturing overview", "Estimates production time and predicts PASS or FAIL using two machine learning models.")
    hp, hq = history("production"), history("quality")
    results = pd.concat([qual["Quality"], hq["Result"] if not hq.empty else pd.Series(dtype=str)])
    counts = results.value_counts()
    avg = hp["Predicted Time (min)"].mean() if not hp.empty else P["predicted"].mean()
    cards([("Products processed", f"{len(results):,}", BLUE), ("PASS products", f"{counts.get('PASS', 0):,}", GREEN),
           ("FAIL products", f"{counts.get('FAIL', 0):,}", RED),
           ("Avg predicted time" + ("" if not hp.empty else " (test set)"), f"{avg:.0f} min", NAVY)])
    st.caption("Counts include the demonstration quality records plus your saved quality checks.")
    a, b = st.columns([3, 2])
    chart(px.histogram(prod, x="Production Time", nbins=30, title="Production time distribution", color_discrete_sequence=[BLUE]), a)
    chart(px.pie(names=counts.index, values=counts.values, hole=.6, title="PASS vs FAIL", color=counts.index, color_discrete_map=COLORS), b)
    cards([("Saved time predictions", len(hp), BLUE), ("Saved quality checks", len(hq), BLUE),
           ("Production time range (dataset)", f"{prod['Production Time'].min():.0f} to {prod['Production Time'].max():.0f} min", NAVY),
           ("Model status", "Both loaded", GREEN)])
    st.subheader("Model performance")
    cards([("Time model R²", f"{P['metrics']['R²']:.3f}", BLUE), ("Time model MAE", f"{P['metrics']['MAE']:.1f} min", BLUE),
           ("Quality accuracy", f"{Q['metrics']['Accuracy']:.1%}", NAVY), ("Quality F1 (FAIL)", f"{Q['metrics']['F1-score']:.1%}", NAVY)])
    a, b = st.columns(2)
    with a:
        st.subheader("Recent time predictions"); table(hp.tail(5).iloc[::-1])
    with b:
        st.subheader("Recent quality checks"); table(hq.tail(5).iloc[::-1])

elif page == "⏱️ Time Prediction":
    header("Production time prediction", "Linear Regression estimates the minutes needed for a production batch.")
    a, b = st.columns([2, 3])
    with a.form("time"):
        product = st.selectbox("Product type", list(PRODUCTS))
        machine = st.selectbox("Machine type", list(MACHINES))
        load_pct = st.slider("Workload (%)", 10, 100, 60)
        qty = st.number_input("Production quantity (units)", 10, 500, 200)
        if st.form_submit_button("Predict time", type="primary"):
            minutes = round(pm.predict(P["model"], product, machine, load_pct, qty), 1)
            st.session_state.last_time = {"Product Type": product, "Machine Type": machine, "Workload": load_pct,
                                     "Production Quantity": qty, "Predicted Time (min)": minutes}
    with b:
        r = st.session_state.get("last_time")
        if not r:
            st.info("Enter the batch details and select Predict time.")
            chart(px.box(prod, x="Product Type", y="Production Time", title="Historical times by product"))
        else:
            minutes = r["Predicted Time (min)"]
            similar = prod[(prod["Product Type"] == r["Product Type"]) & (prod["Machine Type"] == r["Machine Type"])]
            cards([("Estimated production time", f"{minutes} min", BLUE),
                   ("Historical average, same product and machine", f"{similar['Production Time'].mean():.0f} min", NAVY)])
            table(pd.DataFrame([r]))
            fig = px.scatter(similar, x="Production Quantity", y="Production Time", title="Your estimate vs similar past batches")
            fig.add_trace(go.Scatter(x=[r["Production Quantity"]], y=[minutes], name="Your estimate", mode="markers",
                                     marker=dict(size=18, color=RED, symbol="star")))
            chart(fig)
            if st.button("Save prediction"):
                save("production", r); st.success("Prediction saved to history.")

elif page == "✅ Quality Prediction":
    header("Product quality prediction", "A Decision Tree classifies the product as PASS or FAIL.")
    a, b = st.columns([2, 3])
    with a:
        last = st.session_state.get("last_time")
        use = st.checkbox("Use production time from Module 1", value=bool(last), disabled=not last)
        if not last:
            st.caption("Run a time prediction first to enable this option.")
        with st.form("quality"):
            temp = st.number_input("Temperature (°C)", 140.0, 260.0, 200.0)
            pres = st.number_input("Pressure (bar)", 25.0, 95.0, 60.0)
            if use and last:
                minutes = float(last["Predicted Time (min)"]); st.info(f"Using predicted time: {minutes} min")
            else:
                minutes = st.number_input("Actual production time (min)", 1.0, 1000.0, 240.0)
            go_btn = st.form_submit_button("Predict quality", type="primary")
    with b:
        if go_btn:
            label, probs, rules = qm.predict(Q["model"], temp, pres, minutes)
            cards([("Result", "✅ PASS (Good Quality)" if label == "PASS" else "❌ FAIL (Defective)", COLORS[label]),
                   ("Model probability", f"{probs[label]:.1%}", COLORS[label])])
            if not 40 <= minutes <= 600:
                st.warning("This time is outside the training range (40 to 600 min), so the result is less reliable.")
            row = {"Temperature": temp, "Pressure": pres, "Production Time": minutes,
                   "Result": label, "Probability": round(float(probs[label]), 3)}
            table(pd.DataFrame([row]))
            prob_chart(probs)
            st.markdown(f"**Why {label}?** The tree followed these rules:\n" + "".join(f"\n- {x}" for x in rules))
            save("quality", row); st.caption("Saved to history.")
        fig = px.scatter(qual, x="Temperature", y="Pressure", color="Quality", color_discrete_map=COLORS,
                         opacity=.5, title="Your input against past products")
        fig.add_trace(go.Scatter(x=[temp], y=[pres], name="Your input", mode="markers",
                                 marker=dict(size=18, color=NAVY, symbol="star")))
        chart(fig)

elif page == "🔗 Integrated Prediction":
    header("Integrated manufacturing prediction", "Linear Regression predicts the time, then the Decision Tree uses it to check quality.")
    with st.form("integrated"):
        a, b, c = st.columns(3)
        product = a.selectbox("Product type", list(PRODUCTS))
        machine = a.selectbox("Machine type", list(MACHINES))
        load_pct = b.slider("Workload (%)", 10, 100, 60)
        qty = b.number_input("Production quantity (units)", 10, 500, 200)
        temp = c.number_input("Temperature (°C)", 140.0, 260.0, 200.0)
        pres = c.number_input("Pressure (bar)", 25.0, 95.0, 60.0)
        run = st.form_submit_button("Run both models", type="primary")
    if run:
        minutes = round(pm.predict(P["model"], product, machine, load_pct, qty), 1)
        label, probs, rules = qm.predict(Q["model"], temp, pres, minutes)
        cards([("Step 1: predicted production time", f"{minutes} min", BLUE),
               ("Step 2: quality result", "✅ PASS" if label == "PASS" else "❌ FAIL", COLORS[label]),
               ("Model probability", f"{probs[label]:.1%}", COLORS[label])])
        if not 40 <= minutes <= 600:
            st.warning("The predicted time is outside the quality model's training range (40 to 600 min).")
        save("production", {"Product Type": product, "Machine Type": machine, "Workload": load_pct,
                            "Production Quantity": qty, "Predicted Time (min)": minutes})
        save("quality", {"Temperature": temp, "Pressure": pres, "Production Time": minutes,
                         "Result": label, "Probability": round(float(probs[label]), 3)})
        a, b = st.columns(2)
        prob_chart(probs, a)
        b.markdown(f"**Why {label}?** The tree followed these rules:\n" + "".join(f"\n- {x}" for x in rules))
        st.caption("Both results were saved to history.")
    else:
        st.info("Enter the values and select Run both models.")
        a, b = st.columns(2)
        chart(px.box(prod, x="Machine Type", y="Production Time", title="Historical time by machine"), a)
        chart(px.histogram(qual, x="Production Time", color="Quality", color_discrete_map=COLORS, title="Quality by production time"), b)

elif page == "🗂️ Dataset Explorer":
    header("Dataset explorer", "Search, filter and visualise the two synthetic datasets.")
    for tab, name, df in zip(st.tabs(["Production data", "Quality data"]), ["production", "quality"], [prod, qual]):
        with tab:
            view = df
            cols = [c for c in ["Product Type", "Machine Type", "Quality"] if c in df]
            for box, c in zip(st.columns(len(cols) + 1)[1:], cols):
                chosen = box.multiselect(c, sorted(df[c].unique()), key=f"{name}{c}")
                if chosen: view = view[view[c].isin(chosen)]
            text = st.text_input("Search any value", key=name)
            if text:
                view = view[view.astype(str).apply(lambda s: s.str.contains(text, case=False, regex=False)).any(axis=1)]
            cards([("Matching records", len(view), BLUE), ("Total records", len(df), NAVY),
                   ("Average production time", f"{view['Production Time'].mean():.0f} min" if len(view) else "n/a", BLUE)])
            table(view)
            st.markdown("**Statistics**"); st.dataframe(view.describe().round(1))
            if view.empty: continue
            a, b = st.columns(2)
            if name == "production":
                for box, c in [(a, "Product Type"), (b, "Machine Type")]:
                    chart(px.histogram(view, x=c, title=f"{c} distribution", color=c), box)
            else:
                chart(px.histogram(view, x="Quality", color="Quality", color_discrete_map=COLORS, title="Quality distribution"), a)
                chart(px.scatter(view, x="Temperature", y="Pressure", color="Quality", color_discrete_map=COLORS, title="Temperature vs pressure"), b)
                for box, c in zip(st.columns(2), ["Temperature", "Pressure"]):
                    chart(px.histogram(view, x=c, color="Quality", color_discrete_map=COLORS, title=f"{c} by quality"), box)

elif page == "📈 Model Performance":
    header("Model performance", "All scores come from the 20% test data that was not used for training.")
    one, two = st.tabs(["Linear Regression", "Decision Tree"])
    with one:
        cards([(k, f"{v:.3f}", BLUE) for k, v in P["metrics"].items()])
        y, yhat = P["actual"], P["predicted"]
        a, b = st.columns(2)
        fig = px.scatter(x=y, y=yhat, labels={"x": "Actual (min)", "y": "Predicted (min)"}, title="Actual vs predicted")
        fig.add_shape(type="line", x0=y.min(), y0=y.min(), x1=y.max(), y1=y.max(), line=dict(color=RED, dash="dash"))
        chart(fig, a, 420)
        fig = px.scatter(x=yhat, y=y - yhat, labels={"x": "Predicted (min)", "y": "Residual (min)"}, title="Residual plot")
        fig.add_hline(y=0, line_color=RED)
        chart(fig, b, 420)
    with two:
        cards([(k, f"{v:.1%}", NAVY) for k, v in Q["metrics"].items()])
        a, b = st.columns([2, 3])
        chart(px.imshow(Q["cm"], text_auto=True, x=["PASS", "FAIL"], y=["PASS", "FAIL"], color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual"), title="Confusion matrix"), a)
        imp = pd.Series(Q["model"].feature_importances_, index=qm.FEATURES).sort_values()
        chart(px.bar(x=imp.values, y=imp.index, orientation="h", title="Feature importance"), b)
        st.subheader("Decision tree (first 3 levels)")
        fig, ax = plt.subplots(figsize=(18, 8))
        plot_tree(Q["model"], max_depth=3, feature_names=qm.FEATURES, class_names=list(Q["model"].classes_),
                  filled=True, rounded=True, fontsize=9, ax=ax)
        st.pyplot(fig); plt.close(fig)

else:
    header("Reports and history", "Review saved predictions and download them as CSV.")
    for kind, title in [("production", "Production time predictions"), ("quality", "Quality predictions")]:
        df = history(kind)
        st.subheader(f"{title} ({len(df)})"); table(df.iloc[::-1])
        st.download_button(f"Download {kind} report", df.to_csv(index=False), f"{kind}_report.csv",
                           "text/csv", disabled=df.empty, key=kind)
