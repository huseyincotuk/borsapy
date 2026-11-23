"""W3j — Volume Profile (POC / value area / HVN-LVN) testleri.

Tüm fixture'lar ELLE HESAPLANMIŞTIR; beklenen değerler yorumlarda adım adım
yazılıdır. Fiyat aralığı 0..10 ve ``bins=5`` olduğunda kova genişliği
``w = 10/5 = 2.0`` ve kova sınırları:

    bin0 [0, 2)  mid 1.0
    bin1 [2, 4)  mid 3.0
    bin2 [4, 6)  mid 5.0
    bin3 [6, 8)  mid 7.0
    bin4 [8, 10] mid 9.0   (son kova sağ kapalı)
"""

from __future__ import annotations

import pandas as pd
import pytest

from borsapy import technical
from borsapy.technical import (
    TechnicalAnalyzer,
    calculate_avwap,
    calculate_volume_profile,
    calculate_vwap,
)

# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------


def make_df(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """(Low, High, Close, Volume) satırlarından OHLCV DataFrame üretir."""
    return pd.DataFrame(
        {
            "Low": [r[0] for r in rows],
            "High": [r[1] for r in rows],
            "Close": [r[2] for r in rows],
            "Volume": [r[3] for r in rows],
        }
    )


def close_bins_df(volumes: list[float]) -> pd.DataFrame:
    """0..10 aralığında, her barı tek kovaya düşen (close yöntemi) fixture.

    Bar i, bin i'nin içinde kalır; aralık uçları 0 ve 10'u kapsar:
        bar0 L=0  H=1  C=0.5 -> bin0
        bar1 L=2  H=3  C=3.0 -> bin1
        bar2 L=4  H=5  C=5.0 -> bin2
        bar3 L=6  H=7  C=7.0 -> bin3
        bar4 L=9  H=10 C=9.5 -> bin4
    """
    assert len(volumes) == 5
    base = [
        (0.0, 1.0, 0.5),
        (2.0, 3.0, 3.0),
        (4.0, 5.0, 5.0),
        (6.0, 7.0, 7.0),
        (9.0, 10.0, 9.5),
    ]
    rows = [(lo, hi, c, volumes[i]) for i, (lo, hi, c) in enumerate(base)]
    return make_df(rows)


def bin_volumes(result: dict) -> list[float]:
    return [b["volume"] for b in result["profile"]]


# ---------------------------------------------------------------------------
# 1) Basit 3 bar, tek kova aralığı
# ---------------------------------------------------------------------------


def test_basic_three_bars_single_bin_range():
    # Her bar tek kovaya düşer -> uniform == close == typical.
    df = make_df(
        [
            (0.0, 1.0, 0.5, 10.0),  # bin0
            (4.0, 5.0, 5.0, 30.0),  # bin2
            (9.0, 10.0, 9.5, 50.0),  # bin4
        ]
    )
    out = calculate_volume_profile(df, bins=5)
    assert out["barlar"] == 3
    assert out["price_low"] == pytest.approx(0.0)
    assert out["price_high"] == pytest.approx(10.0)
    # En yüksek hacim bin4 (50) -> POC mid = 9.0
    assert out["poc_price"] == pytest.approx(9.0)
    assert out["poc_volume"] == pytest.approx(50.0)
    assert out["total_volume"] == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# 2) uniform elle dağıtım (pinli profile)
# ---------------------------------------------------------------------------


def test_uniform_hand_distribution():
    # bar1 L=0 H=4 V=100 -> [0,2)=2 birim, [2,4)=2 birim -> 50/50
    # bar2 L=6 H=10 V=100 -> [6,8)=2 birim, [8,10]=2 birim -> 50/50
    df = make_df([(0.0, 4.0, 2.0, 100.0), (6.0, 10.0, 8.0, 100.0)])
    out = calculate_volume_profile(df, bins=5, method="uniform")
    # Elle hesap: bin0=50, bin1=50, bin2=0, bin3=50, bin4=50
    assert bin_volumes(out) == pytest.approx([50.0, 50.0, 0.0, 50.0, 50.0])
    assert out["total_volume"] == pytest.approx(200.0)
    assert out["poc_volume"] == pytest.approx(50.0)
    # Beraberlik (4 kova): düşük fiyatlı kova -> bin0 mid 1.0
    assert out["poc_price"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3) close yöntemi
# ---------------------------------------------------------------------------


def test_close_method_puts_all_volume_in_close_bin():
    # Tek bar L=0 H=10 C=0 V=100 -> close 0 falls in bin0 -> tüm hacim bin0
    df = make_df([(0.0, 10.0, 0.0, 100.0)])
    out = calculate_volume_profile(df, bins=5, method="close")
    assert bin_volumes(out) == pytest.approx([100.0, 0.0, 0.0, 0.0, 0.0])
    assert out["poc_price"] == pytest.approx(1.0)
    assert out["poc_volume"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 4) typical yöntemi
# ---------------------------------------------------------------------------


def test_typical_method_puts_all_volume_in_typical_bin():
    # TP = (0 + 10 + 0) / 3 = 3.333 -> bin1 ([2,4)) -> tüm hacim bin1
    df = make_df([(0.0, 10.0, 0.0, 100.0)])
    out = calculate_volume_profile(df, bins=5, method="typical")
    assert bin_volumes(out) == pytest.approx([0.0, 100.0, 0.0, 0.0, 0.0])
    assert out["poc_price"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 5) Tek kova aralığında üç yöntem aynı
# ---------------------------------------------------------------------------


def test_three_methods_identical_when_each_bar_in_single_bin():
    # Her barın [Low, High] aralığı tek kovada kalır; close ve TP de o kovada.
    # bar0 L=0 H=1.9 C=0.5; bar2 L=4.1 H=5.9 C=5; bar4 L=8.1 H=10 C=9.9
    df = make_df(
        [
            (0.0, 1.9, 0.5, 10.0),
            (4.1, 5.9, 5.0, 30.0),
            (8.1, 10.0, 9.9, 50.0),
        ]
    )
    uniform = calculate_volume_profile(df, bins=5, method="uniform")
    close = calculate_volume_profile(df, bins=5, method="close")
    typical = calculate_volume_profile(df, bins=5, method="typical")
    assert bin_volumes(uniform) == pytest.approx([10.0, 0.0, 30.0, 0.0, 50.0])
    assert bin_volumes(close) == pytest.approx(bin_volumes(uniform))
    assert bin_volumes(typical) == pytest.approx(bin_volumes(uniform))
    assert uniform["poc_price"] == pytest.approx(close["poc_price"])
    assert uniform["poc_price"] == pytest.approx(typical["poc_price"])


# ---------------------------------------------------------------------------
# 6) POC beraberliği -> düşük fiyatlı kova
# ---------------------------------------------------------------------------


def test_poc_tie_lowest_price_wins():
    # bin1=100, bin3=100 berabere; kenarlar 0 ve 10'u kapsamak için 1'er hacim
    df = make_df(
        [
            (0.0, 0.0, 0.0, 1.0),  # bin0
            (2.0, 4.0, 3.0, 100.0),  # bin1 (uniform: tamamı bin1)
            (6.0, 8.0, 7.0, 100.0),  # bin3
            (10.0, 10.0, 10.0, 1.0),  # bin4
        ]
    )
    out = calculate_volume_profile(df, bins=5)
    assert bin_volumes(out)[1] == pytest.approx(100.0)
    assert bin_volumes(out)[3] == pytest.approx(100.0)
    # Beraberlik -> düşük fiyat: bin1 mid 3.0
    assert out["poc_price"] == pytest.approx(3.0)
    assert out["poc_volume"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 7) VA %70 elle hesap
# ---------------------------------------------------------------------------


def test_value_area_70_hand_computed():
    # Hacimler: [10, 20, 40, 20, 10], toplam 100, hedef 70
    # POC = bin2 (40). Komşular bin1=20 / bin3=20 eşit; POC'a yakın (eşit
    # uzaklık -> düşük fiyat) -> bin1. Toplam 60.
    # Sonraki: bin0=10 (sol), bin3=20 (sağ) -> 20 > 10 -> bin3. Toplam 80.
    # 80 >= 70 -> dur. Kapsanan kovalar bin1..bin3.
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0])
    out = calculate_volume_profile(df, bins=5, method="close")
    assert out["poc_price"] == pytest.approx(5.0)
    assert out["va_low"] == pytest.approx(2.0)
    assert out["va_high"] == pytest.approx(8.0)
    assert out["va_volume"] == pytest.approx(80.0)
    assert out["va_pct_actual"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# 8) VA genişleme eşitliği -> POC'a yakın olan
# ---------------------------------------------------------------------------


def test_value_area_tie_prefers_closer_to_poc():
    # Hacimler: [10, 40, 20, 10, 20], toplam 100, hedef 70
    # POC=bin1 (40). bin0=10 vs bin2=20 -> bin2 (20>10). Toplam 60.
    # Sonraki: bin0=10 (mesafe 1) vs bin3=10 (mesafe 2) -> EŞİT hacim,
    # POC'a yakın olan bin0 kazanır. Toplam 70 -> dur.
    # Kapsanan kovalar bin0..bin2 -> va_low=0, va_high=6.
    df = close_bins_df([10.0, 40.0, 20.0, 10.0, 20.0])
    out = calculate_volume_profile(df, bins=5, method="close")
    assert out["poc_price"] == pytest.approx(3.0)
    assert out["va_low"] == pytest.approx(0.0)
    assert out["va_high"] == pytest.approx(6.0)
    assert out["va_volume"] == pytest.approx(70.0)


# ---------------------------------------------------------------------------
# 9) VA tüm kovaları kapsarsa taşmaz
# ---------------------------------------------------------------------------


def test_value_area_full_coverage_does_not_overflow():
    # Hedef %100 -> tüm kovalar eklenir; döngü kova bitince durur.
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0])
    out = calculate_volume_profile(df, bins=5, method="close", value_area_pct=1.0)
    assert out["va_low"] == pytest.approx(0.0)
    assert out["va_high"] == pytest.approx(10.0)
    assert out["va_volume"] == pytest.approx(100.0)
    assert out["va_pct_actual"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 10) HVN yerel maks
# ---------------------------------------------------------------------------


def test_hvn_local_maxima():
    # Hacimler: [10, 40, 10, 30, 10], toplam 100, POC=bin1 (40)
    # hvn eşiği = 0.70 * 40 = 28
    # bin1=40: yerel maks (10, 10) ve 40 >= 28 -> HVN mid 3.0
    # bin3=30: yerel maks (10, 10) ve 30 >= 28 -> HVN mid 7.0
    df = close_bins_df([10.0, 40.0, 10.0, 30.0, 10.0])
    out = calculate_volume_profile(df, bins=5, method="close")
    assert out["hvn"] == pytest.approx((3.0, 7.0))


# ---------------------------------------------------------------------------
# 11) LVN yerel min
# ---------------------------------------------------------------------------


def test_lvn_local_minima():
    # Aynı fixture: lvn eşiği = 0.30 * 40 = 12
    # bin2=10: yerel min (40, 30) ve 10 <= 12 -> LVN mid 5.0
    df = close_bins_df([10.0, 40.0, 10.0, 30.0, 10.0])
    out = calculate_volume_profile(df, bins=5, method="close")
    assert out["lvn"] == pytest.approx((5.0,))


# ---------------------------------------------------------------------------
# 12) Kenar kovalar HVN/LVN değil
# ---------------------------------------------------------------------------


def test_edge_bins_are_not_extrema():
    # Tüm kovalar eşit (20) -> iç kovalarda katı yerel ekstremum yok.
    # Kenar kovalar (bin0/bin4, mid 1.0/9.0) hiçbir listeye giremez.
    df = close_bins_df([20.0, 20.0, 20.0, 20.0, 20.0])
    out = calculate_volume_profile(df, bins=5, method="close")
    assert out["hvn"] == ()
    assert out["lvn"] == ()
    assert 1.0 not in out["hvn"] and 9.0 not in out["hvn"]
    assert 1.0 not in out["lvn"] and 9.0 not in out["lvn"]


# ---------------------------------------------------------------------------
# 13-17) Hata yolları
# ---------------------------------------------------------------------------


def test_bins_below_five_raises():
    df = close_bins_df([20.0] * 5)
    with pytest.raises(ValueError, match="bins"):
        calculate_volume_profile(df, bins=4, method="close")


def test_zero_price_range_raises():
    # Tüm barlar tek fiyatta (Low == High == 100) -> sıfır aralık
    df = make_df([(100.0, 100.0, 100.0, 10.0), (100.0, 100.0, 100.0, 20.0)])
    with pytest.raises(ValueError, match="zero price range"):
        calculate_volume_profile(df, bins=5)


def test_missing_column_raises():
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0]).drop(columns=["Volume"])
    with pytest.raises(ValueError, match="missing required columns"):
        calculate_volume_profile(df, bins=5)


def test_empty_dataframe_raises():
    df = pd.DataFrame(columns=["High", "Low", "Close", "Volume"])
    with pytest.raises(ValueError, match="empty"):
        calculate_volume_profile(df, bins=5)


def test_zero_total_volume_raises():
    df = close_bins_df([0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="total volume"):
        calculate_volume_profile(df, bins=5, method="close")


def test_invalid_method_raises():
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0])
    with pytest.raises(ValueError, match="invalid method"):
        calculate_volume_profile(df, bins=5, method="triangle")


# ---------------------------------------------------------------------------
# 18) NaN satır atlanır ve sayılır
# ---------------------------------------------------------------------------


def test_nan_rows_skipped_and_counted():
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0])
    df.loc[len(df)] = [float("nan")] * 4
    df.loc[len(df)] = [1.0, 2.0, float("nan"), 5.0]
    out = calculate_volume_profile(df, bins=5, method="close")
    assert out["atlanan_bar"] == 2
    assert out["barlar"] == 5
    assert out["total_volume"] == pytest.approx(100.0)
    # Kullanılabilir bar yoksa hata
    only_nan = pd.DataFrame(
        [[float("nan")] * 4, [float("nan")] * 4],
        columns=["High", "Low", "Close", "Volume"],
    )
    with pytest.raises(ValueError, match="no usable bars"):
        calculate_volume_profile(only_nan, bins=5)


# ---------------------------------------------------------------------------
# 19) DataFrame mutasyona uğramaz
# ---------------------------------------------------------------------------


def test_input_dataframe_not_mutated():
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0])
    copy = df.copy(deep=True)
    calculate_volume_profile(df, bins=5)
    assert df.equals(copy)
    assert list(df.columns) == ["Low", "High", "Close", "Volume"]


# ---------------------------------------------------------------------------
# 20) Determinizm
# ---------------------------------------------------------------------------


def test_deterministic():
    df = close_bins_df([10.0, 40.0, 10.0, 30.0, 10.0])
    first = calculate_volume_profile(df, bins=7)
    second = calculate_volume_profile(df, bins=7)
    assert first == second


# ---------------------------------------------------------------------------
# 21) profile uzunluğu ve hacim toplamı
# ---------------------------------------------------------------------------


def test_profile_length_and_volume_conservation():
    df = close_bins_df([10.0, 40.0, 10.0, 30.0, 10.0])
    out = calculate_volume_profile(df, bins=13)
    assert len(out["profile"]) == 13
    assert out["bins"] == 13
    assert out["profile"][0]["low"] == pytest.approx(out["price_low"])
    assert out["profile"][-1]["high"] == pytest.approx(out["price_high"])
    total = sum(b["volume"] for b in out["profile"])
    assert total == pytest.approx(out["total_volume"])
    assert out["poc_price"] >= out["price_low"]
    assert out["poc_price"] <= out["price_high"]
    assert out["va_low"] <= out["va_high"]


def test_uniform_conserves_every_bar_volume():
    df = make_df([(0.0, 4.0, 2.0, 100.0), (6.0, 10.0, 8.0, 100.0)])
    out = calculate_volume_profile(df, bins=17)
    assert sum(b["volume"] for b in out["profile"]) == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# 22) TechnicalAnalyzer sarmalayıcı
# ---------------------------------------------------------------------------


def test_technical_analyzer_wrapper_matches_function():
    df = close_bins_df([10.0, 20.0, 40.0, 20.0, 10.0])
    expected = calculate_volume_profile(df, bins=5, method="close")
    got = TechnicalAnalyzer(df).volume_profile(bins=5, method="close")
    assert got == expected


# ---------------------------------------------------------------------------
# 23) Export
# ---------------------------------------------------------------------------


def test_exported_in_all():
    assert "calculate_volume_profile" in technical.__all__
    assert hasattr(technical, "calculate_volume_profile")


# ---------------------------------------------------------------------------
# 24) Mevcut fonksiyonlar bozulmadı (davranış pinleri)
# ---------------------------------------------------------------------------


def test_existing_vwap_and_avwap_still_work():
    df = make_df([(1.0, 2.0, 1.5, 10.0), (2.0, 3.0, 2.5, 10.0)])
    assert calculate_vwap(df).name == "VWAP"
    avwap = calculate_avwap(df, anchor=1)
    assert pd.isna(avwap.iloc[0])
    assert avwap.iloc[1] == pytest.approx(2.5)
