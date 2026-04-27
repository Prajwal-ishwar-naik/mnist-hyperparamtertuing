"""
app.py
──────
Streamlit dashboard for the Multilayer Perceptron MNIST project.

Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="MLP MNIST — Hyperparameter Tuning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ---- gradient header ---- */
    .main-header {
        background: linear-gradient(135deg, #6C63FF 0%, #3F3D99 50%, #1A1D29 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(108, 99, 255, 0.25);
    }
    .main-header h1 {
        color: #FAFAFA;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
    }
    .main-header p {
        color: #C8C6FF;
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }

    /* ---- metric cards ---- */
    .metric-card {
        background: linear-gradient(145deg, #1E2030, #252840);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(108, 99, 255, 0.2);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 24px rgba(108, 99, 255, 0.3);
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: #6C63FF;
    }
    .metric-card .label {
        font-size: 0.9rem;
        color: #A0A0B8;
        margin-top: 0.3rem;
    }

    /* ---- tab styling ---- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
    }

    /* ---- sidebar ---- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12141F, #1A1D29);
    }

    /* ---- progress ---- */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #6C63FF, #9B59B6);
    }

    /* ---- hide streamlit branding ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ───────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>🧠 Multilayer Perceptron — MNIST</h1>
        <p>Interactive deep-learning dashboard · Train, tune, and evaluate an MLP on handwritten digits</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ── Load data (cached) ──────────────────────────────────────────────
@st.cache_data(show_spinner="Loading MNIST dataset …")
def load_data():
    from src.data_loader import load_mnist, get_dataset_info
    data = load_mnist()
    info = get_dataset_info(data)
    return data, info


data, dataset_info = load_data()

# ── Tabs ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dataset Explorer", "🧠 Train Model", "🔍 Hyperparameter Tuning", "📈 Results & Predictions"]
)


# =====================================================================
# TAB 1 — Dataset Explorer
# =====================================================================
with tab1:
    st.subheader("Dataset Overview")

    # Metric cards
    cols = st.columns(4)
    metrics = [
        ("Training Samples", f"{dataset_info['train_samples']:,}"),
        ("Test Samples", f"{dataset_info['test_samples']:,}"),
        ("Image Shape", dataset_info["image_shape"]),
        ("Classes", str(dataset_info["num_classes"])),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="value">{value}</div>
                <div class="label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("🖼️ Sample Images")
        fig_samples, axes = plt.subplots(3, 6, figsize=(12, 6))
        for i, ax in enumerate(axes.flat):
            idx = np.random.randint(0, len(data["x_train_raw"]))
            ax.imshow(data["x_train_raw"][idx], cmap="gray")
            ax.set_title(f"Label: {data['y_train_raw'][idx]}", fontsize=9)
            ax.axis("off")
        fig_samples.tight_layout()
        st.pyplot(fig_samples)
        plt.close(fig_samples)

    with col_right:
        st.subheader("📊 Class Distribution")
        from src.utils import plot_class_distribution
        fig_dist = plot_class_distribution(data["y_train_raw"], title="Training Set Class Distribution")
        st.pyplot(fig_dist)
        plt.close(fig_dist)


# =====================================================================
# TAB 2 — Train Model
# =====================================================================
with tab2:
    st.subheader("Configure & Train Your MLP")

    # Sidebar controls
    with st.sidebar:
        st.markdown("## ⚙️ Model Configuration")
        st.markdown("---")

        num_layers = st.slider("Hidden Layers", 1, 5, 2, key="train_layers")

        neurons = []
        for i in range(num_layers):
            n = st.select_slider(
                f"Neurons — Layer {i+1}",
                options=[32, 64, 128, 256, 512],
                value=128,
                key=f"neurons_{i}",
            )
            neurons.append(n)

        activation = st.selectbox("Activation Function", ["relu", "tanh", "sigmoid"], key="train_act")
        dropout = st.slider("Dropout Rate", 0.0, 0.5, 0.2, 0.05, key="train_drop")
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001,
            key="train_lr",
        )
        optimizer_name = st.selectbox("Optimizer", ["Adam", "SGD", "RMSprop"], key="train_opt")
        use_bn = st.checkbox("Batch Normalization", value=False, key="train_bn")
        epochs = st.slider("Epochs", 1, 50, 10, key="train_epochs")
        batch_size = st.select_slider(
            "Batch Size",
            options=[32, 64, 128, 256, 512],
            value=128,
            key="train_bs",
        )

    # Architecture preview
    with st.expander("🔎 Model Architecture Preview", expanded=True):
        from src.model import build_mlp, get_model_summary_string

        preview_model = build_mlp(
            num_hidden_layers=num_layers,
            neurons_per_layer=neurons,
            activation=activation,
            dropout_rate=dropout,
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
            use_batch_norm=use_bn,
        )
        st.code(get_model_summary_string(preview_model), language="text")

    # Train button
    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        from src.model import build_mlp

        model = build_mlp(
            num_hidden_layers=num_layers,
            neurons_per_layer=neurons,
            activation=activation,
            dropout_rate=dropout,
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
            use_batch_norm=use_bn,
        )

        progress_bar = st.progress(0, text="Training in progress …")
        status_text = st.empty()

        class StreamlitCallback:
            """Keras callback that updates Streamlit progress."""
            def __init__(self, total_epochs):
                self.total_epochs = total_epochs
                self.history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}

            def on_epoch_end(self, epoch, logs):
                pct = int((epoch + 1) / self.total_epochs * 100)
                progress_bar.progress(pct, text=f"Epoch {epoch+1}/{self.total_epochs}")
                for k in self.history:
                    self.history[k].append(logs.get(k, 0))

        import tensorflow as tf

        cb = StreamlitCallback(epochs)

        class _KerasCB(tf.keras.callbacks.Callback):
            def __init__(self, scb):
                super().__init__()
                self._scb = scb
            def on_epoch_end(self, epoch, logs=None):
                self._scb.on_epoch_end(epoch, logs)

        keras_cb = _KerasCB(cb)

        history = model.fit(
            data["x_train"],
            data["y_train"],
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.15,
            callbacks=[keras_cb],
            verbose=0,
        )

        progress_bar.progress(100, text="✅ Training complete!")

        # Store in session
        st.session_state["trained_model"] = model
        st.session_state["history"] = history

        # Show metrics
        train_loss, train_acc = model.evaluate(data["x_train"], data["y_train"], verbose=0)
        test_loss, test_acc = model.evaluate(data["x_test"], data["y_test"], verbose=0)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train Accuracy", f"{train_acc:.4f}")
        m2.metric("Test Accuracy", f"{test_acc:.4f}")
        m3.metric("Train Loss", f"{train_loss:.4f}")
        m4.metric("Test Loss", f"{test_loss:.4f}")

        # Plot curves
        from src.utils import plot_training_history
        fig_hist = plot_training_history(history)
        st.pyplot(fig_hist)
        plt.close(fig_hist)


# =====================================================================
# TAB 3 — Hyperparameter Tuning
# =====================================================================
with tab3:
    st.subheader("🔍 Automated Hyperparameter Tuning")
    st.markdown(
        """
        Uses **Keras Tuner RandomSearch** to explore the hyperparameter space and find
        the best MLP configuration automatically.
        """
    )

    col_t1, col_t2 = st.columns(2)
    max_trials = col_t1.slider("Max Trials", 3, 30, 10, key="tune_trials")
    epochs_per_trial = col_t2.slider("Epochs per Trial", 2, 15, 5, key="tune_epochs")

    if st.button("⚡ Run Hyperparameter Tuning", type="primary", use_container_width=True):
        from src.hyperparameter_tuning import run_tuner, get_trial_summary

        with st.spinner("Running hyperparameter search — this may take a few minutes …"):
            tuner, best_hps = run_tuner(
                data["x_train"],
                data["y_train"],
                data["x_test"],
                data["y_test"],
                max_trials=max_trials,
                epochs_per_trial=epochs_per_trial,
            )

        st.success("Tuning complete! 🎉")

        # Best hyperparameters
        st.subheader("🏆 Best Hyperparameters")
        best_vals = best_hps.values
        bp_df = pd.DataFrame(
            [{"Parameter": k, "Value": str(v)} for k, v in best_vals.items()]
        )
        st.dataframe(bp_df, use_container_width=True, hide_index=True)

        # Trial comparison
        st.subheader("📋 Trial Comparison")
        trial_summaries = get_trial_summary(tuner, top_n=min(max_trials, 10))
        rows = []
        for t in trial_summaries:
            row = {"Trial ID": t["trial_id"], "Val Accuracy": t["val_accuracy"]}
            row.update(t["hyperparameters"])
            rows.append(row)
        trial_df = pd.DataFrame(rows)
        st.dataframe(trial_df, use_container_width=True, hide_index=True)

        # Train best model for more epochs
        st.subheader("🧠 Retrain Best Model (20 epochs)")
        best_model = tuner.get_best_models(num_models=1)[0]

        history_best = best_model.fit(
            data["x_train"],
            data["y_train"],
            epochs=20,
            batch_size=128,
            validation_split=0.15,
            verbose=0,
        )

        test_loss, test_acc = best_model.evaluate(data["x_test"], data["y_test"], verbose=0)
        st.metric("Best Model Test Accuracy", f"{test_acc:.4f}")

        st.session_state["trained_model"] = best_model
        st.session_state["history"] = history_best

        from src.utils import plot_training_history
        fig_best = plot_training_history(history_best)
        st.pyplot(fig_best)
        plt.close(fig_best)


# =====================================================================
# TAB 4 — Results & Predictions
# =====================================================================
with tab4:
    if "trained_model" not in st.session_state:
        st.info("👈 Train a model first (Tab 2 or Tab 3) to see results here.")
    else:
        model = st.session_state["trained_model"]

        st.subheader("Model Evaluation")

        # Predictions
        y_pred_probs = model.predict(data["x_test"], verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = np.argmax(data["y_test"], axis=1)

        test_loss, test_acc = model.evaluate(data["x_test"], data["y_test"], verbose=0)

        mc1, mc2 = st.columns(2)
        mc1.metric("Test Accuracy", f"{test_acc:.4f}")
        mc2.metric("Test Loss", f"{test_loss:.4f}")

        st.markdown("---")

        col_cm, col_cr = st.columns([1, 1])

        with col_cm:
            st.subheader("Confusion Matrix")
            from src.utils import plot_confusion_matrix
            fig_cm = plot_confusion_matrix(y_true, y_pred)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with col_cr:
            st.subheader("Classification Report")
            from src.utils import get_classification_report
            report = get_classification_report(y_true, y_pred)
            st.code(report, language="text")

        st.markdown("---")
        st.subheader("🖼️ Sample Predictions")
        from src.utils import plot_sample_predictions

        n_samples = st.slider("Number of samples", 8, 32, 16, key="pred_samples")
        indices = np.random.choice(len(data["x_test_raw"]), n_samples, replace=False)
        fig_pred = plot_sample_predictions(
            data["x_test_raw"][indices],
            y_true[indices],
            y_pred[indices],
            n=n_samples,
        )
        st.pyplot(fig_pred)
        plt.close(fig_pred)

        # ── Image Upload ─────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📁 Upload Your Own Image")
        st.markdown("Upload a grayscale image of a handwritten digit (28x28 preferred).")
        
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="uploader")
        
        if uploaded_file is not None:
            from PIL import Image
            up_img = Image.open(uploaded_file).convert('L')
            st.image(up_img, caption="Uploaded Image", width=150)
            
            if st.button("🔍 Predict Uploaded Image", type="primary"):
                # Preprocess
                up_img_resized = np.array(up_img.resize((28, 28)))
                up_img_input = up_img_resized.reshape(1, 784).astype("float32") / 255.0
                
                prediction = model.predict(up_img_input, verbose=0)
                predicted_digit = np.argmax(prediction)
                confidence = float(np.max(prediction))
                
                uc1, uc2 = st.columns(2)
                uc1.metric("Predicted Digit", str(predicted_digit))
                uc2.metric("Confidence", f"{confidence:.1%}")
                
                # Probability bar chart
                fig_up_bar, ax_up_bar = plt.subplots(figsize=(10, 3))
                colours = ["#6C63FF" if i == predicted_digit else "#3A3A5C" for i in range(10)]
                ax_up_bar.bar(range(10), prediction[0], color=colours, edgecolor="white", linewidth=0.5)
                ax_up_bar.set_xticks(range(10))
                ax_up_bar.set_title("Prediction Probabilities")
                fig_up_bar.tight_layout()
                st.pyplot(fig_up_bar)
                plt.close(fig_up_bar)

        # ── Draw your own digit ──────────────────────────────────────
        st.markdown("---")
        st.subheader("✏️ Draw Your Own Digit")
        st.markdown("Draw a digit below and click the button to predict!")

        try:
            from streamlit_drawable_canvas import st_canvas

            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0.3)",
                stroke_width=20,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )

            if canvas_result.image_data is not None:
                if st.button("🔮 Predict Drawing", type="primary", use_container_width=True):
                    img = canvas_result.image_data[:, :, :3]
                    if img.sum() > 0:  # only predict if something is drawn
                        from PIL import Image

                        img_gray = np.mean(img, axis=2)
                        img_resized = np.array(
                            Image.fromarray(img_gray.astype("uint8")).resize((28, 28))
                        )
                        img_input = img_resized.reshape(1, 784).astype("float32") / 255.0

                        prediction = model.predict(img_input, verbose=0)
                        predicted_digit = np.argmax(prediction)
                        confidence = float(np.max(prediction))

                        rc1, rc2 = st.columns(2)
                        rc1.metric("Predicted Digit", str(predicted_digit))
                        rc2.metric("Confidence", f"{confidence:.1%}")

                        # Probability bar chart
                        fig_bar, ax_bar = plt.subplots(figsize=(10, 3))
                        colours = ["#6C63FF" if i == predicted_digit else "#3A3A5C" for i in range(10)]
                        ax_bar.bar(range(10), prediction[0], color=colours, edgecolor="white", linewidth=0.5)
                        ax_bar.set_xticks(range(10))
                        ax_bar.set_xlabel("Digit")
                        ax_bar.set_ylabel("Probability")
                        ax_bar.set_title("Prediction Probabilities")
                        ax_bar.grid(axis="y", alpha=0.3)
                        fig_bar.tight_layout()
                        st.pyplot(fig_bar)
                        plt.close(fig_bar)
                    else:
                        st.warning("Please draw something first!")

        except ImportError:
            st.warning(
                "Install `streamlit-drawable-canvas` to enable the drawing feature:\n\n"
                "```pip install streamlit-drawable-canvas```"
            )


# ── Footer ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #5A5A7A; font-size: 0.85rem;">
        Built with ❤️ using TensorFlow, Keras Tuner & Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
