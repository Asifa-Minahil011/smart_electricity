from src.forecast import load_model, load_history, get_forecast
import src.forecast as F

model, history = load_model(), load_history()
print("Model type:", type(model).__name__)
fc, source = get_forecast(model, history)
print("Source:", source, "| fallback reason:", F.FALLBACK_REASON)
print("24 forecast values (kW):", fc.round(2).tolist())

h2 = history.copy()
h2.iloc[-24:, 0] *= 1.5
fc2, _ = get_forecast(model, h2)
print("Reacts to input:", not (fc.values == fc2.values).all())