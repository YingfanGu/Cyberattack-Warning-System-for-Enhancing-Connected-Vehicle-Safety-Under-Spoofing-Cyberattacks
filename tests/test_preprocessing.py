import pandas as pd
import numpy as np

from src.caca.preprocessing import get_speed_data, get_X_y


def make_sample_df():
    # small synthetic dataset to exercise get_speed_data
    return pd.DataFrame(
        {
            "tester_ID": ["A", "A", "B", "B", "B"],
            "coord_1": [100, 101, 110, 111, 112],
            "coord_2": [1075, 1076, 1077, 1080, 1085],
            "coord_3": [0, 0, 0, 0, 0],
            "speed": [10, 9, 8, 7, 6],
            "Accel_2": [0, 0, 0, 0, 0],
            "Accel_3": [0, 0, 0, 0, 0],
            "Counter": [0, 1, 0, 1, 2],
        }
    )


def test_get_speed_data_drops_columns_and_creates_ttc():
    df = make_sample_df()
    processed = get_speed_data(df, coord2_min=1074, coord2_max=1090)
    # coord_3, Accel_2, Accel_3 should be dropped
    assert "coord_3" not in processed.columns
    assert "Accel_2" not in processed.columns
    assert "Accel_3" not in processed.columns
    # ttc should be present
    assert "ttc" in processed.columns


def test_get_X_y_sequences():
    # create simple arrays
    X_data = np.arange(12).reshape(6, 2).astype(float)
    y_data = (np.arange(6) * 1.0).reshape(6, 1)
    X, y, yc = get_X_y(X_data, y_data, n_steps_in=3, n_steps_out=1)
    assert X.shape[0] == 3
    assert X.shape[1] == 3
    assert y.shape[0] == 3
    assert yc.shape[0] == 3
