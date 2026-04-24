"""Terminal tabanli kira tahmini (Model A: price_per_m2 yok).

Calistirma (proje kokunden):
    python src/app/app.py

Oncelikle ``model_data.csv`` olmalidir:
    python -m src.features.build_features
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = PROJECT_ROOT / "src" / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from train_model import (  # noqa: E402  # train_model.py bu klasorde
    BASE_FEATURES,
    TARGET_COLUMN,
    load_model_data,
    make_models,
    make_preprocessor,
    train_and_evaluate,
    validate_columns,
)

APP_SCENARIO = "Model A - without_price_per_m2"


def prompt_non_empty_number(
    label: str,
    *,
    allow_negative: bool = False,
    positive_only: bool = False,
) -> float:
    """Sayisal girdi; bos, parse hatasi ve istege bagli isaret kurallari."""
    while True:
        raw = input(f"{label}: ").strip().replace(",", ".")
        if not raw:
            print("Bu alan bos birakilamaz.")
            continue
        try:
            value = float(raw)
        except ValueError:
            print("Lutfen sayisal bir deger girin.")
            continue
        if positive_only and value <= 0:
            print("Lutfen sifirdan buyuk bir deger girin.")
            continue
        if not allow_negative and value < 0:
            print("Lutfen negatif olmayan bir deger girin.")
            continue
        return value


def prompt_positive_float(label: str) -> float:
    return prompt_non_empty_number(label, positive_only=True)


def prompt_non_negative_float(label: str) -> float:
    return prompt_non_empty_number(label, allow_negative=False)


def prompt_floor() -> float:
    """Kat; temiz veride bodrum/kot negatif kodlanmis olabilir."""
    return prompt_non_empty_number(
        "Kat (floor; bodrum/kot icin negatif sayi, ornek -1)",
        allow_negative=True,
    )


def _district_match_key(text: str) -> str:
    """Turkce karakter ve birlesik harf farklarini yumusat (kullanici girisi icin)."""
    normalized = unicodedata.normalize("NFKC", text).strip().casefold()
    for old, new in (
        ("ı", "i"),
        ("i̇", "i"),
        ("ş", "s"),
        ("ğ", "g"),
        ("ü", "u"),
        ("ö", "o"),
        ("ç", "c"),
    ):
        normalized = normalized.replace(old, new)
    return normalized


def prompt_district(valid_districts: list[str]) -> str:
    """Egitimde gecen ilce adlariyla eslestir."""
    canon = {_district_match_key(v): v for v in valid_districts}
    while True:
        raw = input("Ilce (district): ").strip()
        if not raw:
            print("Bu alan bos birakilamaz.")
            continue
        key = _district_match_key(raw)
        if key in canon:
            return canon[key]
        opts = ", ".join(sorted(valid_districts))
        print(f"Gecerli ilce adlarindan biri degil. Secenekler: {opts}")


def get_available_districts(df: pd.DataFrame) -> list[str]:
    return sorted(df["district"].dropna().astype(str).str.strip().unique().tolist())


def print_banner(df: pd.DataFrame) -> None:
    districts = ", ".join(get_available_districts(df))
    print("\n=== Kira tahmin uygulamasi ===")
    print("Ham veri kullanilmaz; veri temizleme yapilmaz.")
    print("Model: Model A (price_per_m2 YOK; sizinti riski dusuk).")
    print(f"Verideki ilce degerleri: {districts}\n")


def collect_user_row(valid_districts: list[str]) -> pd.DataFrame:
    print("Tahmin icin bilgileri girin.\n")
    area = prompt_positive_float("Metrekare (area)")
    room = prompt_non_negative_float("Oda sayisi (room)")
    living_room = prompt_non_negative_float("Salon sayisi (living_room)")
    age = prompt_non_negative_float("Bina yasi (age)")
    floor = prompt_floor()
    district = prompt_district(valid_districts)

    total_rooms = room + living_room
    if total_rooms <= 0:
        print("Oda + salon toplami sifirdan buyuk olmalidir. Bastan deneyin.\n")
        return collect_user_row(valid_districts)

    is_new_building = 1 if age <= 1 else 0

    row = {
        "area": area,
        "room": room,
        "living_room": living_room,
        "total_rooms": total_rooms,
        "age": age,
        "floor": floor,
        "is_new_building": is_new_building,
        "district": district,
    }
    return pd.DataFrame([row], columns=BASE_FEATURES)


def pick_model_a_name(df: pd.DataFrame) -> str:
    """Model A ozellikleriyle LR ve RF karsilastir; uygulama icin en iyisini sec."""
    results, _ = train_and_evaluate(df, APP_SCENARIO, BASE_FEATURES)
    results_df = pd.DataFrame(results).sort_values(
        by=["RMSE", "MAE"],
        ascending=[True, True],
    )
    print("\n--- Model A egitim/test karsilastirmasi (price_per_m2 yok) ---")
    print(results_df.to_string(index=False))
    best = str(results_df.iloc[0]["model"])
    print(f"\nUygulamada kullanilacak model: {best}")
    return best


def fit_production_pipeline(df: pd.DataFrame, model_name: str) -> Pipeline:
    validate_columns(df, BASE_FEATURES)
    X = df[BASE_FEATURES]
    y = df[TARGET_COLUMN]
    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(BASE_FEATURES)),
            ("model", make_models()[model_name]),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def format_try(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def main() -> None:
    try:
        df = load_model_data()
    except FileNotFoundError as exc:
        print(exc)
        print("\nOnce: python -m src.features.build_features")
        sys.exit(1)

    print_banner(df)
    model_name = pick_model_a_name(df)
    pipeline = fit_production_pipeline(df, model_name)

    user_X = collect_user_row(get_available_districts(df))
    pred = float(pipeline.predict(user_X)[0])

    print("\n--- Tahmin ---")
    print(f"Tahmini aylik kira: {format_try(pred)} TL")
    print(
        "\nBu deger, model verisi uzerinde egitilen ve price_per_m2 icermeyen "
        "Model A pipeline ile uretilmistir. Gercek piyasada farklilik gosterebilir."
    )


if __name__ == "__main__":
    main()
