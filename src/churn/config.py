"""Configurações centrais do projeto: caminhos, seed e definição das features."""

from __future__ import annotations

import json
import os
from pathlib import Path

# ------------------------------------------------------------------ reprodutibilidade
SEED: int = 42

# ------------------------------------------------------------------ caminhos
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"

RAW_DATA_FILE: Path = RAW_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Pode ser sobrescrito por variável de ambiente (útil no container / AWS).
MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", MODELS_DIR / "churn_model.joblib"))

# ------------------------------------------------------------------ dataset (Telco - IBM)
ID_COLUMN: str = "customerID"
TARGET: str = "Churn"

NUMERIC_FEATURES: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ------------------------------------------------------------------ treino
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5

# ------------------------------------------------------------------ caminhos de artefatos
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
COMPARISON_REPORT_PATH: Path = REPORTS_DIR / "model_comparison.csv"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# ------------------------------------------------------------------ negócio e quality gate
BUSINESS_LTV_MONTHS: int = 6
BUSINESS_RETENTION_SUCCESS_RATE: float = 0.30
BUSINESS_ACTION_COST: float = 30.0

MIN_ROC_AUC: float = 0.80
MIN_F1: float = 0.55
MIN_RECALL: float = 0.60

# ------------------------------------------------------------------ limiar de decisão (API)
DEFAULT_THRESHOLD: float = 0.5


def load_threshold(metrics_path: Path | str | None = None) -> float:
    """Retorna o limiar de decisão usado pela API.

    Ordem de prioridade:
    1. Variável de ambiente ``CHURN_THRESHOLD`` (sobrescrita manual).
    2. Campo ``threshold`` do ``metrics.json`` salvo ao lado do modelo, ou seja, o
       limiar calibrado no OOF de treino durante a Etapa 2.
    3. ``DEFAULT_THRESHOLD`` (0.5), se o arquivo não existir ou não tiver o campo.

    O ``metrics.json`` é procurado na mesma pasta de ``MODEL_PATH``, o que funciona
    tanto localmente quanto no container (onde ``MODEL_PATH`` aponta para /app/models).
    """
    env_value = os.getenv("CHURN_THRESHOLD")
    if env_value not in (None, ""):
        threshold = float(env_value)
    else:
        path = Path(metrics_path) if metrics_path else MODEL_PATH.parent / "metrics.json"
        try:
            threshold = float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            threshold = DEFAULT_THRESHOLD

    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Limiar de decisão inválido: {threshold}. Use um valor entre 0 e 1.")
    return threshold
