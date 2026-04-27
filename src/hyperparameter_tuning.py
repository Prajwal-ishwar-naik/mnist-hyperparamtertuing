"""
hyperparameter_tuning.py
────────────────────────
Automated hyperparameter search using Keras Tuner.
"""

import keras_tuner as kt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam, SGD, RMSprop


def _build_tunable_model(hp):
    """Define a tunable MLP for Keras Tuner."""
    model = Sequential()
    model.add(Input(shape=(784,)))

    # Tune number of hidden layers
    num_layers = hp.Int("num_hidden_layers", min_value=1, max_value=4, step=1)

    # Tune activation
    activation = hp.Choice("activation", values=["relu", "tanh"])

    # Tune whether to use batch normalisation
    use_bn = hp.Boolean("batch_norm")

    for i in range(num_layers):
        units = hp.Int(f"units_layer_{i}", min_value=64, max_value=512, step=64)
        model.add(Dense(units, activation=activation, name=f"hidden_{i+1}"))

        if use_bn:
            model.add(BatchNormalization(name=f"bn_{i+1}"))

        dropout = hp.Float("dropout", min_value=0.1, max_value=0.5, step=0.1)
        model.add(Dropout(dropout, name=f"dropout_{i+1}"))

    model.add(Dense(10, activation="softmax", name="output"))

    # Tune optimiser and learning rate
    optimizer_name = hp.Choice("optimizer", values=["Adam", "SGD", "RMSprop"])
    learning_rate = hp.Float("learning_rate", min_value=1e-4, max_value=1e-2, sampling="log")

    opt_map = {"Adam": Adam, "SGD": SGD, "RMSprop": RMSprop}
    optimizer = opt_map[optimizer_name](learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_tuner(
    x_train,
    y_train,
    x_val,
    y_val,
    max_trials: int = 10,
    epochs_per_trial: int = 5,
    project_name: str = "mlp_mnist_tuning",
):
    """
    Run a RandomSearch hyperparameter sweep.

    Returns
    -------
    tuner : kt.RandomSearch
    best_hps : kt.HyperParameters
    """
    tuner = kt.RandomSearch(
        _build_tunable_model,
        objective="val_accuracy",
        max_trials=max_trials,
        executions_per_trial=1,
        directory="tuner_results",
        project_name=project_name,
        overwrite=True,
    )

    tuner.search(
        x_train,
        y_train,
        epochs=epochs_per_trial,
        validation_data=(x_val, y_val),
        verbose=1,
    )

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    return tuner, best_hps


def get_trial_summary(tuner, top_n: int = 5) -> list[dict]:
    """
    Extract a summary of the top-N trials.

    Returns
    -------
    list of dicts with trial id, score, and hyperparameters.
    """
    results = []
    for trial in tuner.oracle.get_best_trials(num_trials=top_n):
        results.append(
            {
                "trial_id": trial.trial_id,
                "val_accuracy": round(trial.score, 4),
                "hyperparameters": trial.hyperparameters.values,
            }
        )
    return results
