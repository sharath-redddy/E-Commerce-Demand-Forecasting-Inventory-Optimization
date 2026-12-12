"""Select models on validation only; reserve final holdout for evaluation."""
import numpy as np
import pandas as pd

MODELS = ("MovingAverage", "SeasonalNaive", "ExponentialSmoothing", "Prophet", "RobustProphet")

def predict(train, dates, name, prophet_factory):
    y = train["y"].to_numpy(dtype=float)
    n = len(dates)
    if name == "MovingAverage":
        values = np.repeat(y[-4:].mean(), n)
    elif name == "SeasonalNaive":
        values = np.resize(y[-52:], n) if len(y) >= 52 else np.repeat(y.mean(), n)
    elif name == "ExponentialSmoothing":
        level = y[0]
        for value in y[1:]:
            level = 0.2 * value + 0.8 * level
        values = np.repeat(level, n)
    elif name in ("Prophet", "RobustProphet"):
        fit = train[["ds", "y"]].copy()
        if name == "RobustProphet":
            # Learn cap on training data only; preserve raw actuals for scoring.
            cap = max(float(fit["y"].quantile(.95)), 1.0)
            fit["y"] = fit["y"].clip(upper=cap)
        model = prophet_factory()
        model.fit(fit)
        values = model.predict(pd.DataFrame({"ds": list(dates)}))["yhat"].to_numpy()
    else:
        raise ValueError(name)
    values = np.maximum(np.asarray(values, dtype=float), 0)
    if len(values) != n or not np.isfinite(values).all():
        raise ValueError("Invalid predictions")
    return values

def select_and_evaluate(data, test_weeks, prophet_factory):
    validation_weeks = 12
    if len(data) < test_weeks + validation_weeks + 24:
        raise ValueError("Insufficient history for independent validation and testing")
    train = data.iloc[:-(test_weeks + validation_weeks)]
    validation = data.iloc[-(test_weeks + validation_weeks):-test_weeks]
    test = data.iloc[-test_weeks:]
    scores = {}
    for name in MODELS:
        pred = predict(train, validation["ds"], name, prophet_factory)
        scores[name] = float(np.mean(np.abs(validation["y"].to_numpy() - pred)))
    selected = min(scores, key=scores.get)
    pretest = data.iloc[:-test_weeks]
    pred = predict(pretest, test["ds"], selected, prophet_factory)
    baseline = predict(pretest, test["ds"], "MovingAverage", prophet_factory)
    return selected, scores, pred, baseline

def simulate_policy(actual, predictions, lead_days, initial_stock, safety_stock):
    """Illustrative weekly lost-sales simulation; fixed review cadence and lead time."""
    lead = max(1, int(np.ceil(lead_days / 7)))
    stock = float(initial_stock)
    pipeline = {}
    lost = served = inventory_sum = ordered = 0.0
    for i, demand in enumerate(actual):
        stock += pipeline.pop(i, 0.0)
        # Fixed forecast path from before the test, no actual future demand used.
        horizon = predictions[i:min(i + lead + 1, len(predictions))]
        target = float(sum(horizon)) + safety_stock
        position = stock + sum(pipeline.values())
        order = max(0.0, target - position)
        pipeline[i + lead] = pipeline.get(i + lead, 0.0) + order
        ordered += order
        sale = min(stock, float(demand))
        served += sale
        lost += float(demand) - sale
        stock -= sale
        inventory_sum += stock
    return {"lost_units": lost, "served_units": served,
            "avg_ending_stock": inventory_sum / len(actual), "ordered_units": ordered}
