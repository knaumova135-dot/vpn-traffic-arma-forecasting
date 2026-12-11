# -*- coding: utf-8 -*-
import os
import math
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

FILE_PATH = os.path.join("data", "VNAT_Feature_Dataframe_release_1.h5")
IMAGES_DIR = "images"

def main():
    if not os.path.exists(FILE_PATH):
        raise FileNotFoundError(
            f"Файл датасета не найден по пути '{FILE_PATH}'. "
            "Скачайте VNAT_Feature_Dataframe_release_1.h5 (MIT Lincoln Laboratory VNAT) "
            "и поместите его в папку data/."
        )

    os.makedirs(IMAGES_DIR, exist_ok=True)
    df = pd.read_hdf(FILE_PATH)
  
    app_type = "STREAMING"
    df_app = df[df["labels"] == app_type].copy()
    target_col = "log_bytes_per_sec"
    raw_ts = df_app[target_col].dropna().reset_index(drop=True)

    ts = raw_ts.rolling(window=3).mean().dropna().reset_index(drop=True).iloc[:600]
  
    adf_stat, p_value, _, _, _, _ = adfuller(ts)
    print("\nТест Дики-Фуллера на стационарность")
    print(f"ADF Statistic: {adf_stat:.4f} | p-value: {p_value:.4f}")
    if p_value > 0.05:
        print("Ряд нестационарен -> берём первые разности.")
        ts = ts.diff().dropna().reset_index(drop=True)
    else:
        print("Ряд стационарен (p <= 0.05) -> готов к моделированию ARMA")

    train_size = int(len(ts) * 0.9)
    train_data, test_data = ts.iloc[:train_size], ts.iloc[train_size:]
    print(f"\nОбучающая выборка: {len(train_data)} отсчётов | Тестовая выборка: {len(test_data)} отсчётов")

    p_values = range(0, 5)
    q_values = range(0, 5)
    d = 0 
    experiments = []
    print("\nПеребор параметров ARMA(p, q)")
    for p in p_values:
        for q in q_values:
            if p == 0 and q == 0:
                continue
            try:
                model = ARIMA(train_data, order=(p, d, q))
                model_fit = model.fit()
                aic = model_fit.aic
                bic = model_fit.bic
                val_pred = model_fit.predict(start=len(train_data) - 40, end=len(train_data) - 1)
                val_rmse = math.sqrt(mean_squared_error(train_data.iloc[-40:], val_pred))

                experiments.append({
                    "Model": f"ARMA({p},{q})",
                    "p": p,
                    "q": q,
                    "AIC": aic,
                    "BIC": bic,
                    "Val_RMSE": val_rmse,
                })
                print(f"ARMA({p},{q}) -> AIC: {aic:.2f} | BIC: {bic:.2f} | Val RMSE: {val_rmse:.4f}")
            except Exception:
                continue

    exp_df = pd.DataFrame(experiments).sort_values(by="AIC").reset_index(drop=True)
    best_p = int(exp_df.iloc[0]["p"])
    best_q = int(exp_df.iloc[0]["q"])
    best_order = (best_p, 0, best_q)
    print(f"\nВыбрана оптимальная модель: ARMA({best_p}, {best_q}) с минимальным AIC = {exp_df.iloc[0]['AIC']:.2f}")

    top8 = exp_df.head(8)
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.set_xlabel("Конфигурация модели ARMA(p, q)")
    ax1.set_ylabel("Информационный критерий AIC", color="tab:blue")
    ax1.bar(top8["Model"], top8["AIC"], color="tab:blue", alpha=0.6, label="AIC")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(top8["AIC"].min() * 0.995, top8["AIC"].max() * 1.005)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Ошибка RMSE на валидации", color="tab:red")
    ax2.plot(top8["Model"], top8["Val_RMSE"], color="tab:red", marker="o", linewidth=2.5, label="RMSE")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Сравнение качества (AIC) и точности (RMSE) лучших конфигураций ARMA")
    fig1.tight_layout()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(IMAGES_DIR, "models_comparison.png"), dpi=300)
    plt.close(fig1)

    history = [x for x in train_data]
    predictions = []

    print(f"\nПошаговое прогнозирование оптимальной моделью ARMA({best_p}, {best_q}) на тестовой выборке")
    for t in range(len(test_data)):
        model = ARIMA(history, order=best_order)
        model_fit = model.fit()
        yhat = model_fit.forecast()[0]
        predictions.append(yhat)
        history.append(test_data.iloc[t])

    mse = mean_squared_error(test_data, predictions)
    mae = mean_absolute_error(test_data, predictions)
    rmse = math.sqrt(mse)

    print("\nИтоговые метрики качества прогноза")
    print(f"MSE:  {mse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    fig2 = plt.figure(figsize=(16, 7))
    plt.plot(train_data.index[-150:], train_data.iloc[-150:], color="green", label="Обучающие данные (Train)")
    plt.plot(test_data.index, test_data.values, color="red", label="Фактические значения (Test)")
    plt.plot(test_data.index, predictions, color="blue", linestyle="--", marker=".", label=f"Прогноз ARMA({best_p},{best_q})")
    plt.title(f"Прогнозирование интенсивности VPN-трафика ({target_col}) моделью ARMA({best_p},{best_q})")
    plt.xlabel("Временные отсчёты (t)")
    plt.ylabel(f"Интенсивность трафика ({target_col})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "arma_forecast.png"), dpi=300)
    plt.close(fig2)

    residuals = pd.Series(model_fit.resid)
    fig3 = plt.figure(figsize=(12, 5))
    plt.plot(residuals, color="purple")
    plt.axhline(0, color="black", linestyle="--")
    plt.title("График остатков модели ARMA во времени")
    plt.xlabel("Отсчёты")
    plt.ylabel("Ошибка")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "residuals_analysis.png"), dpi=300)
    plt.close(fig3)


if __name__ == "__main__":
    main()
