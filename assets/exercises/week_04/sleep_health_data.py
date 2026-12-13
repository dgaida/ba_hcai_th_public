"""Hilfsfunktionen für den Sleep-Health-Datensatz in Woche 04."""

from pathlib import Path
import zipfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_health_data():
    """Lädt den Sleep-Health-Datensatz von Kaggle und gibt ihn als DataFrame zurück."""
    zip_path = Path("sleep-health-and-lifestyle-dataset.zip")
    if not zip_path.is_file():
        url = "https://www.kaggle.com/api/v1/datasets/download/uom190346a/sleep-health-and-lifestyle-dataset"
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall("sleep_dataset")

    csv_path = Path("sleep_dataset") / "Sleep_health_and_lifestyle_dataset.csv"
    return pd.read_csv(csv_path)


def prepare_sleep_health_train_test_data(test_size=0.2, random_state=42):
    """Lädt und verarbeitet die Daten wie in Woche 02 und gibt Trainings- und Testdaten zurück.

    Args:
        test_size: Anteil der Daten, der als Testdatensatz genutzt wird.
        random_state: Zufallsstartwert für den reproduzierbaren Train/Test-Split.

    Returns:
        Tuple aus ``df_sleep_train``, ``df_sleep_test``, ``X_train_sleep_raw``,
        ``X_test_sleep_raw``, ``y_train_sleep`` und ``y_test_sleep``.
    """
    df_sleep = load_health_data()

    # Dieselbe Zielvariablen-Definition wie in Woche 02:
    # 0 = keine dokumentierte Schlafstörung, 1 = dokumentierte Schlafstörung.
    df_sleep = df_sleep[df_sleep["Sleep Disorder"].isin([np.nan, "Insomnia", "Sleep Apnea"])]
    df_sleep["Sleep Disorder"] = df_sleep["Sleep Disorder"].notna().astype(int)

    # Person ID ist nur ein technischer Identifikator.
    df_sleep = df_sleep.drop(columns=["Person ID"])

    df_sleep_train, df_sleep_test = train_test_split(
        df_sleep,
        test_size=test_size,
        random_state=random_state,
    )

    X_train_sleep_raw = df_sleep_train.drop("Sleep Disorder", axis=1)
    X_test_sleep_raw = df_sleep_test.drop("Sleep Disorder", axis=1)
    y_train_sleep = df_sleep_train["Sleep Disorder"]
    y_test_sleep = df_sleep_test["Sleep Disorder"]

    return (
        df_sleep_train,
        df_sleep_test,
        X_train_sleep_raw,
        X_test_sleep_raw,
        y_train_sleep,
        y_test_sleep,
    )
