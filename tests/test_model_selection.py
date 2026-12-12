import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))
from model_selection import select_and_evaluate, simulate_policy

class ConstantModel:
    def fit(self, frame):
        self.mean = frame["y"].mean()
    def predict(self, frame):
        return frame.assign(yhat=self.mean)

def test_selection_does_not_use_final_holdout():
    data = pd.DataFrame({"ds": pd.date_range("2023-01-02", periods=104, freq="W-MON"), "y": np.arange(104) % 7 + 1})
    original = select_and_evaluate(data, 12, ConstantModel)
    changed = data.copy()
    changed.loc[92:, "y"] = 10000
    modified = select_and_evaluate(changed, 12, ConstantModel)
    assert original[0] == modified[0]
    assert original[1] == modified[1]
    np.testing.assert_allclose(original[2], modified[2])

def test_simulation_conserves_demand():
    result = simulate_policy([10, 20, 30], [10, 10, 10], 7, 10, 0)
    assert result["served_units"] + result["lost_units"] == 60
    assert result["avg_ending_stock"] >= 0

def test_no_instant_replenishment():
    result = simulate_policy([10], [10], 7, 0, 0)
    assert result["lost_units"] == 10
    assert result["served_units"] == 0
