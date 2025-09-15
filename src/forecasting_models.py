"""
Forecasting models for counterfactual generation experiments.
Includes GRU, Seq2Seq, WaveNet, and N-Beats implementations.
"""

import tensorflow as tf
import numpy as np
# from nbeats_keras.model import NBeatsNet
import tfts
from helper_utils import reset_seeds


class ForecastingModels:
    """
    Factory class for creating different forecasting models.
    """
    
    @staticmethod
    def build_gru_model(back_horizon: int, horizon: int, learning_rate: float = 0.0001):
        """
        Build a GRU-based forecasting model.
        
        Parameters:
        -----------
        back_horizon : int
            Number of input time steps
        horizon : int
            Number of forecasting steps
        learning_rate : float
            Learning rate for optimizer
            
        Returns:
        --------
        tf.keras.Model
            Compiled GRU model
        """
        model = tf.keras.models.Sequential([
            tf.keras.layers.GRU(100, activation="tanh", return_sequences=True),
            tf.keras.layers.GRU(100, activation="tanh", return_sequences=False),
            tf.keras.layers.Dense(horizon, activation="linear"),
            tf.keras.layers.Reshape((horizon, 1)),
        ])
        
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="mae")
        return model
    
    @staticmethod
    def build_seq2seq_model(back_horizon: int, horizon: int, learning_rate: float = 0.0001):
        """
        Build a Seq2Seq forecasting model using TFTS.
        
        Parameters:
        -----------
        back_horizon : int
            Number of input time steps
        horizon : int
            Number of forecasting steps
        learning_rate : float
            Learning rate for optimizer
            
        Returns:
        --------
        tf.keras.Model
            Compiled Seq2Seq model
        """
        n_features = 1
        inputs = tf.keras.layers.Input([back_horizon, n_features])
        
        backbone = tfts.AutoModel(
            "seq2seq",
            predict_length=horizon,
            custom_model_params={"rnn_size": 256, "dense_size": 256},
        )
        
        outputs = backbone(inputs)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="mae")
        return model
    
    @staticmethod
    def build_wavenet_model(back_horizon: int, horizon: int, learning_rate: float = 0.0001):
        """
        Build a WaveNet forecasting model using TFTS.
        
        Parameters:
        -----------
        back_horizon : int
            Number of input time steps
        horizon : int
            Number of forecasting steps
        learning_rate : float
            Learning rate for optimizer
            
        Returns:
        --------
        tf.keras.Model
            Compiled WaveNet model
        """
        n_features = 1
        inputs = tf.keras.layers.Input([back_horizon, n_features])
        
        backbone = tfts.AutoModel(
            "wavenet",
            predict_length=horizon,
            custom_model_params={
                "filters": 256,
                "skip_connect_circle": True,
            },
        )
        
        outputs = backbone(inputs)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="mae")
        return model
    
    @staticmethod
    def build_nbeats_model(back_horizon: int, horizon: int, learning_rate: float = 0.0001):
        """
        Build an N-Beats forecasting model.
        
        Parameters:
        -----------
        back_horizon : int
            Number of input time steps (backcast length)
        horizon : int
            Number of forecasting steps (forecast length)
        learning_rate : float
            Learning rate for optimizer
            
        Returns:
        --------
        NBeatsNet
            Compiled N-Beats model
        """
        model = NBeatsNet(
            stack_types=(NBeatsNet.GENERIC_BLOCK, NBeatsNet.GENERIC_BLOCK),
            forecast_length=horizon,
            backcast_length=back_horizon,
            hidden_layer_units=256,
        )
        
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss="mae")
        return model
    
    @staticmethod
    def get_model(model_name: str, back_horizon: int, horizon: int, 
                  learning_rate: float = 0.0001, random_state: int = 42):
        """
        Get a forecasting model by name.
        
        Parameters:
        -----------
        model_name : str
            Name of the model ('gru', 'seq2seq', 'wavenet', 'nbeats')
        back_horizon : int
            Number of input time steps
        horizon : int
            Number of forecasting steps
        learning_rate : float
            Learning rate for optimizer
        random_state : int
            Random seed for reproducibility
            
        Returns:
        --------
        tf.keras.Model or NBeatsNet
            Compiled forecasting model
        """
        reset_seeds(random_state)
        
        if model_name.lower() == 'gru':
            return ForecastingModels.build_gru_model(back_horizon, horizon, learning_rate)
        elif model_name.lower() == 'seq2seq':
            return ForecastingModels.build_seq2seq_model(back_horizon, horizon, learning_rate)
        elif model_name.lower() == 'wavenet':
            return ForecastingModels.build_wavenet_model(back_horizon, horizon, learning_rate)
        elif model_name.lower() == 'nbeats':
            return ForecastingModels.build_nbeats_model(back_horizon, horizon, learning_rate)
        else:
            raise ValueError(f"Unknown model name: {model_name}. "
                           "Available models: 'gru', 'seq2seq', 'wavenet', 'nbeats'")


def train_forecasting_model(model, X_train, Y_train, X_val, Y_val, 
                          epochs: int = 100, batch_size: int = 128,
                          random_state: int = 42):
    """
    Train a forecasting model with early stopping.
    
    Parameters:
    -----------
    model : tf.keras.Model or NBeatsNet
        The forecasting model to train
    X_train : np.ndarray
        Training input data
    Y_train : np.ndarray
        Training target data
    X_val : np.ndarray
        Validation input data
    Y_val : np.ndarray
        Validation target data
    epochs : int
        Maximum number of training epochs
    batch_size : int
        Training batch size
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    tf.keras.Model or NBeatsNet
        Trained model
    """
    reset_seeds(random_state)
    
    # Define early stopping criteria
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", 
        min_delta=0.0001, 
        patience=10, 
        restore_best_weights=True
    )
    
    # Train the model
    model.fit(
        X_train,
        Y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, Y_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    return model


def polynomial_values(shift, change_percent, poly_order, horizon):
    """
    Generate polynomial trajectory values for desired bounds.
    
    Parameters:
    -----------
    shift : float
        Starting shift value (e.g., +0.1 for 110% of start value)
    change_percent : float
        Change percentage (e.g., 0.1 for 10% increase)
    poly_order : int
        Polynomial order (e.g., 1, 2, ...)
    horizon : int
        Forecasting horizon
        
    Returns:
    --------
    np.ndarray
        Polynomial trajectory values
    """
    if horizon == 1:
        return np.asarray([shift + change_percent])

    p_orders = [shift]  # intercept
    p_orders.extend([0 for i in range(poly_order)])
    p_orders[-1] = change_percent / ((horizon - 1) ** poly_order)

    p = np.polynomial.Polynomial(p_orders)
    p_coefs = list(reversed(p.coef))
    value_lst = np.asarray([np.polyval(p_coefs, i) for i in range(horizon)])

    return value_lst


def generate_bounds(center, shift, change_percent, poly_order, horizon, 
                   fraction_std, input_series):
    """
    Generate upper and lower bounds for desired counterfactual predictions.
    
    Parameters:
    -----------
    center : str
        Center function ('last', 'median', 'mean', 'min', 'max')
    shift : float
        Shift parameter
    change_percent : float
        Desired change percentage
    poly_order : int
        Polynomial order
    horizon : int
        Forecasting horizon
    fraction_std : float
        Fraction of standard deviation for bound width
    input_series : np.ndarray
        Input time series
        
    Returns:
    --------
    tuple
        (upper_bound, lower_bound) arrays
    """
    from helper_utils import add_extra_dim
    
    if center == "last":
        start_value = input_series[-1, 0]
    elif center == "median":
        start_value = np.median(input_series)
    elif center == "mean":
        start_value = np.mean(input_series)
    elif center == "min":
        start_value = np.min(input_series)
    elif center == "max":
        start_value = np.max(input_series)
    else:
        raise ValueError("Center function not implemented.")

    std = np.std(input_series)

    upper = add_extra_dim(
        start_value
        * (
            1
            + polynomial_values(shift, change_percent, poly_order, horizon)
            + fraction_std * std
        )
    )
    lower = add_extra_dim(
        start_value
        * (
            1
            + polynomial_values(shift, change_percent, poly_order, horizon)
            - fraction_std * std
        )
    )

    return upper, lower