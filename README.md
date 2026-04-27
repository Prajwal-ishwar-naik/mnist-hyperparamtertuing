# 🧠 Multilayer Perceptron — MNIST Hyperparameter Tuning

An interactive deep-learning project that trains, tunes, and evaluates a **Multilayer Perceptron (MLP)** on the **MNIST** handwritten-digit dataset, complete with a polished **Streamlit** dashboard.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Configurable MLP** | 1–5 hidden layers, variable neurons, activation, dropout, batch norm |
| **Hyperparameter Tuning** | Automated search via Keras Tuner (RandomSearch) |
| **Interactive Dashboard** | 4-tab Streamlit UI with live training, metrics, and visualisations |
| **Draw-a-Digit** | Canvas to draw your own digit and get a real-time prediction |
| **Confusion Matrix** | Seaborn heatmap + classification report |

---

## 📁 Project Structure

```
multilayer/
├── .streamlit/
│   └── config.toml                # Streamlit dark-theme config
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Load & preprocess MNIST
│   ├── model.py                   # Configurable MLP builder
│   ├── hyperparameter_tuning.py   # Keras Tuner integration
│   └── utils.py                   # Plotting & metric helpers
├── app.py                         # Streamlit dashboard (entry point)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Create & activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard
streamlit run app.py
```

---

## 🎛️ Dashboard Tabs

1. **📊 Dataset Explorer** — Sample images, class distribution, dataset stats
2. **🧠 Train Model** — Configure all hyperparameters via sidebar, train, view accuracy/loss curves
3. **🔍 Hyperparameter Tuning** — Run Keras Tuner, compare trials, retrain the best model
4. **📈 Results & Predictions** — Confusion matrix, classification report, sample predictions, draw-a-digit

---

## 🔧 Technologies Used

- **TensorFlow / Keras** — model building & training
- **Keras Tuner** — automated hyperparameter search
- **Streamlit** — interactive web dashboard
- **Matplotlib / Seaborn** — visualisations
- **scikit-learn** — metrics & evaluation

---

## 📄 License

This project is for educational purposes.
