"""
model.py
────────
Build a configurable Multilayer Perceptron for MNIST classification.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam, SGD, RMSprop


OPTIMIZERS = {
    "Adam": Adam,
    "SGD": SGD,
    "RMSprop": RMSprop,
}


def build_mlp(
    num_hidden_layers: int = 2,
    neurons_per_layer: list | int = 128,
    activation: str = "relu",
    dropout_rate: float = 0.2,
    learning_rate: float = 0.001,
    optimizer_name: str = "Adam",
    use_batch_norm: bool = False,
    input_dim: int = 784,
    num_classes: int = 10,
):
    """
    Build and compile a Multilayer Perceptron.

    Parameters
    ----------
    num_hidden_layers : int
        Number of hidden layers (1–5).
    neurons_per_layer : int or list[int]
        Neurons in each hidden layer. If int, every layer gets the same count.
    activation : str
        Activation function for hidden layers ('relu', 'tanh', 'sigmoid').
    dropout_rate : float
        Dropout probability after each hidden layer.
    learning_rate : float
        Learning rate for the optimiser.
    optimizer_name : str
        One of 'Adam', 'SGD', 'RMSprop'.
    use_batch_norm : bool
        Whether to add BatchNormalization after each hidden layer.
    input_dim : int
        Dimensionality of input features.
    num_classes : int
        Number of output classes.

    Returns
    -------
    tensorflow.keras.Model
    """
    if isinstance(neurons_per_layer, int):
        neurons_per_layer = [neurons_per_layer] * num_hidden_layers

    model = Sequential()
    model.add(Input(shape=(input_dim,)))

    for i in range(num_hidden_layers):
        n_units = neurons_per_layer[i] if i < len(neurons_per_layer) else neurons_per_layer[-1]
        model.add(Dense(n_units, activation=activation, name=f"hidden_{i+1}"))

        if use_batch_norm:
            model.add(BatchNormalization(name=f"bn_{i+1}"))

        if dropout_rate > 0:
            model.add(Dropout(dropout_rate, name=f"dropout_{i+1}"))

    # Output layer
    model.add(Dense(num_classes, activation="softmax", name="output"))

    # Compile
    opt_cls = OPTIMIZERS.get(optimizer_name, Adam)
    optimizer = opt_cls(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def get_model_summary_string(model) -> str:
    """Return the model summary as a string."""
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines)
