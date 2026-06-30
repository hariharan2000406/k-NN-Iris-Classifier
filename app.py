

import io

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Iris Species Classifier", page_icon="🌸", layout="wide")

SPECIES_EMOJI = {"setosa": "🌼", "versicolor": "🌺", "virginica": "🌷"}
SPECIES_COLOR = {"setosa": "#4C72B0", "versicolor": "#DD8452", "virginica": "#55A868"}


def load_data() -> pd.DataFrame:
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df = df.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    df["species"] = pd.Series(iris.target).map(dict(enumerate(iris.target_names)))
    return df, iris.feature_names, iris.target_names


df, feature_names, target_names = load_data()
feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

st.sidebar.header("⚙️ Controls")
algorithm = st.sidebar.selectbox("Algorithm", ["Random Forest", "k-Nearest Neighbours"])
test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.3, 0.05)
random_state = st.sidebar.number_input("Random state", value=1, step=1)

if algorithm == "Random Forest":
    n_estimators = st.sidebar.slider("Trees in forest", 50, 300, 200, 25)
else:
    k_neighbors = st.sidebar.slider("k (number of neighbours)", 1, 15, 3, 1)

train_clicked = st.sidebar.button("🚀 Train Model", type="primary", use_container_width=True)

st.title("🌸 Iris Species Classifier")
st.caption("A real-time classification dashboard built on the classic Iris dataset")

tab_overview, tab_train, tab_predict = st.tabs(
    ["📊 Data Overview", "🧮 Train & Evaluate", "🔮 Real-Time Predict"]
)

with tab_overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total samples", len(df))
    c2.metric("Features", len(feature_cols))
    c3.metric("Classes", df["species"].nunique())

    left, right = st.columns([2, 1])
    with left:
        x_axis = st.selectbox("X axis", feature_cols, index=2)
        y_axis = st.selectbox("Y axis", feature_cols, index=3)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for species, color in SPECIES_COLOR.items():
            subset = df[df["species"] == species]
            ax.scatter(subset[x_axis], subset[y_axis], label=species, color=color, alpha=0.75)
        ax.set_xlabel(x_axis.replace("_", " "))
        ax.set_ylabel(y_axis.replace("_", " "))
        ax.set_title(f"{x_axis.replace('_',' ')} vs {y_axis.replace('_',' ')}")
        ax.legend()
        st.pyplot(fig)
    with right:
        st.write("**Samples per species**")
        st.bar_chart(df["species"].value_counts())
        st.write("**Summary stats**")
        st.dataframe(df[feature_cols].describe().round(2), use_container_width=True)

    with st.expander("View raw data"):
        st.dataframe(df, use_container_width=True)


if train_clicked or "model" not in st.session_state:
    X = df[feature_cols].values
    y = df["species"].map({v: k for k, v in dict(enumerate(target_names)).items()}).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state), stratify=y
    )

    if algorithm == "Random Forest":
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=int(random_state))
    else:
        model = KNeighborsClassifier(n_neighbors=k_neighbors)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    st.session_state.update({
        "model": model,
        "algorithm": algorithm,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred,
    })

model = st.session_state["model"]
algorithm = st.session_state.get("algorithm", algorithm)
X_train, X_test = st.session_state["X_train"], st.session_state["X_test"]
y_train, y_test = st.session_state["y_train"], st.session_state["y_test"]
y_pred = st.session_state["y_pred"]
acc = accuracy_score(y_test, y_pred)

with tab_train:
    m1, m2, m3 = st.columns(3)
    m1.metric("Algorithm", algorithm)
    m2.metric("Test samples", len(X_test))
    m3.metric("Test accuracy", f"{acc:.1%}")

    st.info(
        "The test set was never shown to the model during training — accuracy here "
        "reflects real generalization, not memorization."
    )

    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
    with c2:
        if hasattr(model, "feature_importances_"):
            importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
            fig2, ax2 = plt.subplots(figsize=(5, 4.5))
            importances.plot(kind="barh", ax=ax2, color="#4C72B0")
            ax2.set_title("Feature Importance")
            ax2.set_xlabel("Importance")
            st.pyplot(fig2)
        else:
            st.write("**Accuracy vs k**")
            k_range = list(range(1, 16))
            accs = []
            for k in k_range:
                m = KNeighborsClassifier(n_neighbors=k)
                m.fit(X_train, y_train)
                accs.append(m.score(X_test, y_test))
            fig2, ax2 = plt.subplots(figsize=(5, 4.5))
            ax2.plot(k_range, [a * 100 for a in accs], marker="o", color="#55A868")
            ax2.axvline(model.n_neighbors, color="red", linestyle="--", alpha=0.6,
                        label=f"Current k = {model.n_neighbors}")
            ax2.set_xlabel("k")
            ax2.set_ylabel("Test accuracy (%)")
            ax2.legend()
            st.pyplot(fig2)

    st.subheader("Classification report")
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    buf = io.BytesIO()
    joblib.dump({"model": model, "feature_names": feature_cols, "target_names": list(target_names)}, buf)
    st.download_button(
        "⬇️ Download trained model (.pkl)",
        data=buf.getvalue(),
        file_name="iris_classifier.pkl",
        mime="application/octet-stream",
    )


with tab_predict:
    st.subheader("Enter flower measurements")
    st.caption("Move the sliders to see the prediction update live")

    c1, c2 = st.columns(2)
    with c1:
        sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
        sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
    with c2:
        petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3, 0.1)
        petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 1.3, 0.1)

    new_sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred_id = model.predict(new_sample)[0]
    pred_species = target_names[pred_id]
    probs = model.predict_proba(new_sample)[0]

    st.markdown(f"## {SPECIES_EMOJI[pred_species]} Predicted species: **{pred_species.capitalize()}**")

    prob_df = pd.DataFrame({"Species": target_names, "Probability": probs}).set_index("Species")
    st.bar_chart(prob_df)

    fig3, ax3 = plt.subplots(figsize=(6.5, 5))
    for species, color in SPECIES_COLOR.items():
        subset = df[df["species"] == species]
        ax3.scatter(subset["petal_length"], subset["petal_width"], label=species, color=color, alpha=0.5)
    ax3.scatter(
        [petal_length], [petal_width],
        color="red", s=180, marker="*", zorder=5, label="Your input"
    )
    ax3.set_xlabel("Petal length (cm)")
    ax3.set_ylabel("Petal width (cm)")
    ax3.set_title("Where your flower falls (petal measurements)")
    ax3.legend()
    st.pyplot(fig3)

st.divider()
st.caption("Built with scikit-learn RandomForestClassifier · Streamlit dashboard")
