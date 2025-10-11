import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from carecast.params import PROCESSED_DATA
import os

def create_sequences(data, sequence_length):
    X, y = [], []
    # `data` here is `scaled_data` where the target column is guaranteed to be the last column.
    for i in range(len(data) - sequence_length):
        X.append(data[i:(i + sequence_length), :-1]) # All features except the target for the sequence
        y.append(data[i + sequence_length, -1])     # The target for the next step
    return np.array(X), np.array(y)

def build_and_train_lstm(df_path, target_column='used_appointments_1000pts', sequence_length=24, epochs=50, batch_size=32):
    # Load the processed data
    df = pd.read_csv(df_path)
    df['datetime_local'] = pd.to_datetime(df['datetime_local'])
    df = df.sort_values('datetime_local').reset_index(drop=True)

    # Fill any NaN values that might have been introduced by lags in preprocessing.
    # For now, let's drop rows with NaNs.
    df.dropna(inplace=True)

    # Prepare features: drop non-numeric and move target to the end
    # First, drop columns that are not features for the model
    features_df = df.drop(columns=['datetime_local', 'surgery_prefix'])

    # Ensure target column is the last column
    if target_column in features_df.columns:
        target_series = features_df.pop(target_column) # Remove and get series
        features_df[target_column] = target_series      # Add it back as the last column
    else:
        raise ValueError(f"Target column '{target_column}' not found in the DataFrame.")

    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(features_df)

    # Create sequences
    X, y = create_sequences(scaled_data, sequence_length)

    # Split data into training and testing sets
    # We use shuffle=False to maintain the time series order
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

    # Build the LSTM model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))

    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    # Train the model
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, y_test), verbose=1)

    # The last `sequence_length` rows of features (without the target) from `scaled_data`
    # This will be used as the initial input for recursive prediction.
    last_sequence_for_prediction = scaled_data[-sequence_length:, :-1]

    return model, scaler, sequence_length, features_df.columns.tolist(), last_sequence_for_prediction, X_test, y_test

def predict_next_week(model, scaler, sequence_length, last_sequence_input_features, original_features_columns):
    predictions = []
    current_input_sequence = last_sequence_input_features.copy() # Shape: (sequence_length, num_features - 1)

    # Find the index of the target column in the `original_features_columns`
    # This list includes the target column, and it's guaranteed to be the last one.
    target_column_idx_in_full_features = len(original_features_columns) - 1

    # `feature_columns_without_target` list is implicitly managed by `X.append(data[i:(i + sequence_length), :-1])`
    # We need the column names of the features *without* the target to correctly update `new_timestep_features`.
    feature_cols_without_target_names = original_features_columns[:-1]


    for _ in range(7 * 24): # Predict for 7 days (hourly)
        # Reshape for prediction: (1, sequence_length, num_features - 1)
        input_for_prediction = current_input_sequence.reshape(1, sequence_length, current_input_sequence.shape[1])

        # Predict the next scaled target value
        predicted_scaled_target = model.predict(input_for_prediction, verbose=0)[0, 0]

        # To inverse transform, we need a full row of scaled features (including the target position)
        # Create a dummy row with zeros (or mean of scaled features from scaler.mean_ if available)
        dummy_full_row_scaled = np.zeros(len(original_features_columns))
        # Place the predicted target into its position
        dummy_full_row_scaled[target_column_idx_in_full_features] = predicted_scaled_target

        # Inverse transform to get the actual predicted value
        predicted_actual_values = scaler.inverse_transform(dummy_full_row_scaled.reshape(1, -1))[0]
        predicted_actual_target = predicted_actual_values[target_column_idx_in_full_features]
        predictions.append(predicted_actual_target)

        # Update current_input_sequence for the next prediction step (recursive prediction)
        # Shift the sequence: remove the oldest timestep, add a new one at the end
        new_timestep_features = current_input_sequence[-1, :].copy() # Start with the last known features

        # Update lagged target features in `new_timestep_features` with the current prediction
        for lag_col in ['used_appointments_lag1', 'used_appointments_lag24', 'used_appointments_lag168']:
            if lag_col in feature_cols_without_target_names:
                current_lag_idx_in_input = feature_cols_without_target_names.index(lag_col)
                if lag_col == 'used_appointments_lag1':
                     # The target of the current step becomes lag1 for the next step
                     new_timestep_features[current_lag_idx_in_input] = predicted_scaled_target
                # For other lags (24, 168), a more sophisticated tracking of past predictions
                # would be needed to correctly update them. For this example, we keep them as last known.

        # Construct the new sequence: drop the first row, append the new feature vector
        current_input_sequence = np.vstack(
            [current_input_sequence[1:], new_timestep_features.reshape(1, -1)]
        )

    return predictions

def evaluate_model(model, X_test, y_test, scaler, original_features_columns):
    # Make predictions on the test set
    y_pred_scaled = model.predict(X_test, verbose=0)

    # Inverse transform predictions and true values
    target_column_idx_in_full_features = len(original_features_columns) - 1

    y_test_actual = []
    y_pred_actual = []

    # Inverse transform true y_test values
    for scaled_val in y_test:
        dummy_full_row_scaled = np.zeros(len(original_features_columns))
        dummy_full_row_scaled[target_column_idx_in_full_features] = scaled_val
        actual_val = scaler.inverse_transform(dummy_full_row_scaled.reshape(1, -1))[0][target_column_idx_in_full_features]
        y_test_actual.append(actual_val)

    # Inverse transform predicted y_pred values
    for scaled_val in y_pred_scaled:
        dummy_full_row_scaled = np.zeros(len(original_features_columns))
        dummy_full_row_scaled[target_column_idx_in_full_features] = scaled_val
        actual_val = scaler.inverse_transform(dummy_full_row_scaled.reshape(1, -1))[0][target_column_idx_in_full_features]
        y_pred_actual.append(actual_val)

    y_test_actual = np.array(y_test_actual)
    y_pred_actual = np.array(y_pred_actual)

    # Calculate metrics
    mse = mean_squared_error(y_test_actual, y_pred_actual)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    r2 = r2_score(y_test_actual, y_pred_actual)

    print("\n--- Model Evaluation ---")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"R-squared (R2): {r2:.4f}")


if __name__ == '__main__':
    # Example usage:
    df_file_path = os.path.join(PROCESSED_DATA, 'df_ecs.csv')

    # Ensure the directory exists
    os.makedirs(PROCESSED_DATA, exist_ok=True)

    # Placeholder for creating df_ecs.csv if it doesn't exist for testing purposes
    if not os.path.exists(df_file_path):
        print(f"'{df_file_path}' not found. Please ensure `preprocess.py` is run to generate it.")
        # Create a dummy dataframe for testing if file doesn't exist
        dummy_data = {
            'datetime_local': pd.to_datetime(pd.date_range(start='2023-01-01', periods=1000, freq='H')),
            'used_appointments_1000pts': np.random.rand(1000) * 10,
            'dna_appointments_1000pts': np.random.rand(1000) * 2,
            'used_appointments_lag1': np.random.rand(1000) * 10,
            'used_appointments_lag24': np.random.rand(1000) * 10,
            'used_appointments_lag168': np.random.rand(1000) * 10,
            'dna_appointments_lag1': np.random.rand(1000) * 2,
            'dna_appointments_lag24': np.random.rand(1000) * 2,
            'dna_appointments_lag168': np.random.rand(1000) * 2,
            'call_length_mean': np.random.rand(1000) * 200,
            'ivr_duration_mean': np.random.rand(1000) * 50,
            'queue_duration_mean': np.random.rand(1000) * 60,
            'talk_duration_mean': np.random.rand(1000) * 100,
            'hold_duration_mean': np.random.rand(1000) * 10,
            'surgery_prefix': ['ecs'] * 1000,
            'list_size': [4200] * 1000,
            'total calls_1000pts': np.random.rand(1000) * 5,
            'answered_1000pts': np.random.rand(1000) * 4,
            'abandoned_1000pts': np.random.rand(1000) * 1,
            'total calls_lag1': np.random.rand(1000) * 5,
            'total calls_lag24': np.random.rand(1000) * 5,
            'total calls_lag168': np.random.rand(1000) * 5,
            'answered_lag1': np.random.rand(1000) * 4,
            'answered_lag24': np.random.rand(1000) * 4,
            'answered_lag168': np.random.rand(1000) * 4,
            'abandoned_lag1': np.random.rand(1000) * 1,
            'abandoned_lag24': np.random.rand(1000) * 1,
            'abandoned_lag168': np.random.rand(1000) * 1,
            'call_length_mean_lag1': np.random.rand(1000) * 200,
            'call_length_mean_lag24': np.random.rand(1000) * 200,
            'call_length_mean_lag168': np.random.rand(1000) * 200,
            'queue_duration_mean_lag1': np.random.rand(1000) * 60,
            'queue_duration_mean_lag24': np.random.rand(1000) * 60,
            'queue_duration_mean_lag168': np.random.rand(1000) * 60,
            'talk_duration_mean_lag1': np.random.rand(1000) * 100,
            'talk_duration_mean_lag24': np.random.rand(1000) * 100,
            'talk_duration_mean_lag168': np.random.rand(1000) * 100,
        }
        pd.DataFrame(dummy_data).to_csv(df_file_path, index=False)
        print(f"Created a dummy '{df_file_path}' for testing.")


    model, scaler, sequence_length, original_features_columns, last_sequence_input, X_test, y_test = \
        build_and_train_lstm(df_file_path, epochs=1) # Reduced epochs for faster testing

    evaluate_model(model, X_test, y_test, scaler, original_features_columns)

    print("\n--- Making Predictions for the next week ---")

    next_week_predictions = predict_next_week(model, scaler, sequence_length, last_sequence_input, original_features_columns)

    print("\nNext week's 'used_appointments_1000pts' predictions:")
    print(next_week_predictions)
