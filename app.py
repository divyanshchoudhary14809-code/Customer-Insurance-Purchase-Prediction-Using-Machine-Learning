from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_utils import FEATURES, TARGET, load_dataset, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Social_Network_Ads.csv"

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Preparing the dataset and evaluating the models...")
def get_project_results():
    data, duplicate_count = load_dataset(DATA_PATH)
    evaluation = train_and_evaluate(data)
    return data, duplicate_count, evaluation


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


st.title("Customer Purchase Prediction")
st.caption("Machine learning case study using Age and Estimated Salary")

try:
    df, duplicates_removed, evaluation = get_project_results()
except Exception as exc:
    st.error(f"The project could not be loaded: {exc}")
    st.info(
        "Check that Social_Network_Ads.csv is in the same folder as app.py "
        "and contains Age, EstimatedSalary, and Purchased columns."
    )
    st.stop()

st.warning(
    "**Dataset limitation:** The supplied file is named Social_Network_Ads.csv and "
    "contains only Age, EstimatedSalary, and Purchased. It does not identify an "
    "insurance product or insurer. The dashboard keeps the project's insurance-purchase "
    "case-study framing, but its predictions should be treated as illustrative "
    "purchase-response estimates—not as validated insurance underwriting or actuarial decisions."
)

results = evaluation["results"]
best_name = evaluation["best_model_name"]
best_row = results.loc[results["Model"] == best_name].iloc[0]
purchase_rate = float(df[TARGET].mean())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Usable customer records", f"{len(df):,}")
k2.metric("Duplicate rows removed", f"{duplicates_removed:,}")
k3.metric("Observed purchase rate", format_percent(purchase_rate))
k4.metric("Top model (CV F1)", best_name)

with st.sidebar:
    st.header("Project overview")
    st.write("**Input features**")
    st.write("Age and Estimated Salary")
    st.write("**Target**")
    st.write("Purchased (0 = No, 1 = Yes)")
    st.write("**Models compared**")
    st.write(
        "Logistic Regression, KNN, SVM, Decision Tree, and Random Forest"
    )
    st.divider()
    st.caption(
        f"Evaluation: stratified {evaluation['cv_splits']}-fold cross-validation "
        "on the training set plus a separate 20% holdout test set."
    )

overview_tab, evaluation_tab, prediction_tab, data_tab = st.tabs(
    ["Overview", "Model evaluation", "Try a prediction", "Explore the data"]
)

with overview_tab:
    st.subheader("What the data shows")
    left, right = st.columns([1.1, 1])
    with left:
        purchase_counts = (
            df[TARGET]
            .value_counts()
            .rename(index={0: "Not purchased", 1: "Purchased"})
            .rename_axis("Customer response")
            .reset_index(name="Customers")
        )
        pie = px.pie(
            purchase_counts,
            names="Customer response",
            values="Customers",
            hole=0.52,
            title="Purchase response distribution",
        )
        pie.update_layout(margin=dict(l=10, r=10, t=55, b=10), legend_title="")
        st.plotly_chart(pie, use_container_width=True)
    with right:
        scatter = px.scatter(
            df,
            x="Age",
            y="EstimatedSalary",
            color=TARGET,
            color_discrete_map={0: "#64748b", 1: "#0f766e"},
            opacity=0.78,
            title="Age and estimated salary by purchase response",
            labels={TARGET: "Purchased", "EstimatedSalary": "Estimated salary"},
        )
        scatter.update_layout(margin=dict(l=10, r=10, t=55, b=10), legend_title="Purchase")
        st.plotly_chart(scatter, use_container_width=True)

    st.subheader("Current model selection")
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected model", best_name)
    c2.metric("Mean CV F1-score", format_percent(float(best_row["CV F1"])))
    c3.metric("Holdout accuracy", format_percent(float(best_row["Test Accuracy"])))
    st.caption(
        "The selected model is chosen by mean F1-score across cross-validation folds "
        "on the training data. The holdout test set is kept separate for a final "
        "performance estimate."
    )

with evaluation_tab:
    st.subheader("Compare the five classifiers")
    display_cols = [
        "Model",
        "CV Accuracy",
        "CV Precision",
        "CV Recall",
        "CV F1",
        "Test Accuracy",
        "Test Precision",
        "Test Recall",
        "Test F1-Score",
    ]
    st.dataframe(
        results[display_cols].style.format(
            {column: "{:.3f}" for column in display_cols if column != "Model"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    metric_choice = st.selectbox(
        "Choose a metric to compare",
        [
            "CV Accuracy",
            "CV Precision",
            "CV Recall",
            "CV F1",
            "Test Accuracy",
            "Test F1-Score",
        ],
        index=3,
    )
    sorted_results = results.sort_values(metric_choice, ascending=False)
    metric_fig = px.bar(
        sorted_results,
        x="Model",
        y=metric_choice,
        text=sorted_results[metric_choice].map(lambda value: f"{value:.3f}"),
        title=f"Classifier comparison — {metric_choice}",
        range_y=[0, 1],
    )
    metric_fig.update_layout(xaxis_title="", yaxis_title="Score", showlegend=False)
    st.plotly_chart(metric_fig, use_container_width=True)

    st.subheader(f"Holdout performance: {best_name}")
    cm = evaluation["confusion_matrix"]
    cm_fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted: No", "Predicted: Yes"],
            y=["Actual: No", "Actual: Yes"],
            text=cm,
            texttemplate="%{text}",
            colorscale="Teal",
            showscale=False,
        )
    )
    cm_fig.update_layout(
        title="Confusion matrix",
        xaxis_title="",
        yaxis_title="",
        height=360,
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    report = evaluation["classification_report"]
    report_rows = []
    for label, display_label in [("0", "Not purchased"), ("1", "Purchased")]:
        row = report[label]
        report_rows.append(
            {
                "Class": display_label,
                "Precision": row["precision"],
                "Recall": row["recall"],
                "F1-score": row["f1-score"],
                "Support": int(row["support"]),
            }
        )
    report_df = pd.DataFrame(report_rows)
    st.dataframe(
        report_df.style.format(
            {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

with prediction_tab:
    st.subheader("Estimate a customer's purchase response")
    st.write("Enter values within the ranges represented in the supplied dataset.")

    age_min = int(df["Age"].min())
    age_max = int(df["Age"].max())
    salary_min = int(df["EstimatedSalary"].min())
    salary_max = int(df["EstimatedSalary"].max())
    default_age = int(round(float(df["Age"].median())))
    default_salary = int(round(float(df["EstimatedSalary"].median()) / 1000) * 1000)

    model_names = list(evaluation["models"].keys())
    selected_model_name = st.selectbox(
        "Classification model",
        model_names,
        index=model_names.index(best_name),
    )
    p1, p2 = st.columns(2)
    with p1:
        age = st.slider("Age", min_value=age_min, max_value=age_max, value=default_age)
    with p2:
        salary = st.slider(
            "Estimated salary",
            min_value=salary_min,
            max_value=salary_max,
            value=min(max(default_salary, salary_min), salary_max),
            step=1000,
        )

    if st.button("Predict purchase response", type="primary"):
        customer = pd.DataFrame([[age, salary]], columns=FEATURES)
        prediction = int(
            evaluation["models"][selected_model_name].predict(customer)[0]
        )
        if prediction == 1:
            st.success("The model predicts: **Purchase response likely**")
        else:
            st.info("The model predicts: **Purchase response not likely**")
        st.caption(
            f"Model: {selected_model_name}. This is a classification result, not a "
            "calibrated probability. It reflects patterns in the supplied dataset "
            "and should not be treated as a real-world decision."
        )

with data_tab:
    st.subheader("Cleaned dataset")
    st.write(
        f"{len(df):,} unique usable rows after removing {duplicates_removed:,} "
        "exact duplicate rows."
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    summary = df.describe().T.reset_index(names="Feature")
    st.subheader("Descriptive statistics")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    age_groups = pd.cut(
        df["Age"],
        bins=[int(df["Age"].min()) - 1, 25, 35, 45, 55, int(df["Age"].max())],
        include_lowest=True,
        duplicates="drop",
    )
    age_summary = (
        df.assign(AgeGroup=age_groups)
        .groupby("AgeGroup", observed=False)[TARGET]
        .agg(Customers="count", Purchases="sum", PurchaseRate="mean")
        .reset_index()
    )
    age_summary["PurchaseRate"] = age_summary["PurchaseRate"] * 100

    # Plotly's JSON encoder cannot serialize pandas Interval objects created by
    # pd.cut(). Convert the grouped interval labels to regular Python strings.
    age_summary["AgeGroup"] = age_summary["AgeGroup"].astype(str)

    st.subheader("Purchase response by age group")
    age_fig = px.bar(
        age_summary,
        x="AgeGroup",
        y="PurchaseRate",
        text=age_summary["PurchaseRate"].map(
            lambda value: f"{value:.1f}%" if pd.notna(value) else ""
        ),
        title="Observed purchase rate by age group",
        labels={"PurchaseRate": "Purchase rate (%)", "AgeGroup": "Age group"},
    )
    age_fig.update_layout(yaxis_range=[0, 100], xaxis_title="")
    st.plotly_chart(age_fig, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned dataset (CSV)",
        data=csv_bytes,
        file_name="customer_purchase_cleaned.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Academic project demonstration. Model outputs describe associations learned "
    "from this dataset; they do not establish causation and are not suitable for "
    "insurance underwriting or eligibility decisions."
)
