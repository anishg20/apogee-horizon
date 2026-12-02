"""Matplotlib charts for the dashboard."""
import matplotlib.pyplot as plt
import pandas as pd

def plot_trajectory(df, pred_apogee):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df['time'], df['alt'], label="Altitude (m)", color="blue")
    ax.axvline(x=1.0, color="orange", linestyle="--", label="Prediction Cutoff (1s)")
    ax.axhline(y=pred_apogee, color="red", linestyle=":", label="AI Apogee Prediction")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude (m)")
    ax.legend()
    ax.grid(True)
    return fig

def plot_feature_importance(model, feature_names):
    data = pd.DataFrame({'Feature': feature_names, 'Importance': model.feature_importances_}).sort_values('Importance')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(data['Feature'], data['Importance'], color='teal')
    ax.set_xlabel('Relative Importance Score')
    return fig
