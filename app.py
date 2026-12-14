import streamlit as st
import pandas as pd
import plotly.express as px

from core.data_loader import load_builtin_dataset, load_uploaded_csv
from core.preprocessing import prepare_data
from core.classical_models import train_classical_models
from core.quantum_kernel import train_quantum_kernel_svm
from core.vqc import train_vqc
from core.evaluation import evaluate_classifier, make_confusion_frame

st.set_page_config(page_title="QML-X", page_icon="⚛️", layout="wide")
st.title("⚛️ QML-X")
st.subheader("Hybrid Quantum Machine Learning Platform")
st.caption("Educational simulator: compare classical ML with quantum-kernel and variational quantum classifiers.")

with st.sidebar:
    st.header("Experiment setup")
    source = st.selectbox("Dataset", ["Iris (binary)", "Wine (binary)", "Two Moons", "Upload CSV"])
    uploaded = None
    target_col = None
    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            preview = pd.read_csv(uploaded)
            target_col = st.selectbox("Target column", list(preview.columns))
            uploaded.seek(0)

    test_size = st.slider("Test fraction", 0.2, 0.4, 0.25, 0.05)
    max_samples = st.slider("Maximum total samples", 30, 160, 60, 10)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    run_classical = st.checkbox("Run classical models", value=True)
    run_quantum = st.checkbox("Run Quantum Kernel SVM", value=True)
    run_vqc = st.checkbox("Run VQC (slower)", value=False)
    st.caption("For first experiments, use 40–60 samples and 2–4 features.")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Dataset", "Train & Compare", "Quantum concepts"])

with tab1:
    st.markdown("""
    ### What this platform does
    1. Loads a small classification dataset.
    2. Scales features and reduces them to at most four dimensions.
    3. Trains classical baseline models.
    4. Builds a Qiskit statevector fidelity kernel and trains an SVM.
    5. Optionally trains a small variational quantum classifier.
    6. Compares metrics and visualizes results.

    **Important:** A quantum model is not automatically faster or more accurate.
    This application is an experimental learning platform, not proof of quantum advantage.
    """)
    c1, c2, c3 = st.columns(3)
    c1.metric("Quantum simulator", "Qiskit Statevector")
    c2.metric("Qubits", "Up to 4")
    c3.metric("Classical baseline", "LR + RBF SVM")

with tab2:
    st.markdown("### Dataset preview")
    try:
        if source == "Upload CSV":
            if uploaded is None:
                st.info("Upload a CSV file in the sidebar.")
                raw = None
            else:
                raw, target_col = load_uploaded_csv(uploaded, target_col)
        else:
            raw, target_col = load_builtin_dataset(source)
        if raw is not None:
            st.write(f"Target column: **{target_col}**")
            st.dataframe(raw.head(15), use_container_width=True)
            st.write("Shape:", raw.shape)
            st.write("Missing values:", int(raw.isna().sum().sum()))
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        raw = None

with tab3:
    st.markdown("### Train models")
    st.warning("Quantum simulation can take time. Start with a small sample count.")
    if st.button("Run experiment", type="primary"):
        try:
            if source == "Upload CSV":
                if uploaded is None:
                    st.error("Upload a CSV first.")
                    st.stop()
                raw, target_col = load_uploaded_csv(uploaded, target_col)
            else:
                raw, target_col = load_builtin_dataset(source)

            data = prepare_data(raw, target_col, float(test_size), int(max_samples), int(random_state))
            X_train, X_test = data["X_train"], data["X_test"]
            y_train, y_test = data["y_train"], data["y_test"]
            st.write(f"Training rows: {len(X_train)} | Test rows: {len(X_test)} | Features/qubits: {X_train.shape[1]}")
            results, predictions = [], {}

            if run_classical:
                with st.spinner("Training classical models..."):
                    models = train_classical_models(X_train, y_train)
                    for name, model in models.items():
                        pred = model.predict(X_test)
                        results.append(evaluate_classifier(name, y_test, pred))
                        predictions[name] = pred

            if run_quantum:
                with st.spinner("Building quantum kernel and training SVM..."):
                    qmodel, qkernel, _ = train_quantum_kernel_svm(X_train, y_train)
                    test_matrix = qkernel.evaluate(X_test, X_train)
                    pred = qmodel.predict(test_matrix)
                    results.append(evaluate_classifier("Quantum Kernel SVM", y_test, pred))
                    predictions["Quantum Kernel SVM"] = pred

            if run_vqc:
                with st.spinner("Training VQC; this may take several minutes..."):
                    vmodel = train_vqc(X_train, y_train, maxiter=35)
                    pred = vmodel.predict(X_test)
                    results.append(evaluate_classifier("Variational Quantum Classifier", y_test, pred))
                    predictions["Variational Quantum Classifier"] = pred

            if not results:
                st.error("Select at least one model.")
                st.stop()

            result_df = pd.DataFrame(results).sort_values("F1", ascending=False)
            st.session_state["qmlx_results"] = result_df
            st.session_state["qmlx_predictions"] = predictions
            st.session_state["qmlx_y_test"] = y_test
            st.session_state["qmlx_labels"] = data["labels"]
            st.success("Experiment completed.")
        except Exception as exc:
            st.exception(exc)

    if "qmlx_results" in st.session_state:
        result_df = st.session_state["qmlx_results"]
        st.markdown("### Results")
        st.dataframe(result_df, use_container_width=True)
        st.download_button("Download results CSV", result_df.to_csv(index=False).encode("utf-8"),
                           file_name="qmlx_results.csv", mime="text/csv")
        metric = st.selectbox("Chart metric", ["Accuracy", "Precision", "Recall", "F1"])
        st.plotly_chart(px.bar(result_df, x="Model", y=metric, title=f"Model comparison: {metric}"),
                        use_container_width=True)
        selected = st.selectbox("Confusion matrix model", list(st.session_state["qmlx_predictions"].keys()))
        cm = make_confusion_frame(st.session_state["qmlx_y_test"],
                                  st.session_state["qmlx_predictions"][selected],
                                  st.session_state["qmlx_labels"])
        st.plotly_chart(px.imshow(cm, text_auto=True, aspect="auto",
                                  labels=dict(x="Predicted", y="Actual", color="Count"),
                                  title=f"Confusion matrix: {selected}"),
                        use_container_width=True)

with tab4:
    st.markdown("""
    ### Quantum concepts used
    **Qubit:** Basic unit of quantum information.

    **Hadamard gate:** Creates an equal superposition from computational basis state |0⟩.

    **Phase encoding:** Encodes classical feature values into quantum phase rotations.

    **Entanglement:** CNOT operations connect qubits.

    **Quantum feature map:** Maps a classical input vector to a quantum state |φ(x)⟩.
    """)
    st.latex(r"K(x_i,x_j)=|\langle\phi(x_i)|\phi(x_j)\rangle|^2")
    st.markdown("""
    The fidelity kernel is supplied to a conventional SVM. The SVM optimizer is classical; the kernel values are calculated using Qiskit statevector simulation.

    **VQC:** A parameterized circuit is trained by a classical optimizer using measurement expectations as model outputs.
    """)
