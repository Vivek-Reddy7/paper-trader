"""Hand-calculated checks of the Indian capital-gains book (taxes.TaxBook)."""
import pandas as pd
import pytest

from research.rigour import taxes
from research.rigour.taxes import TaxBook


def test_stcg_fy2019_with_4pct_cess():
    b = TaxBook(); b.add(2019, "st", 0.15, 100_000)
    assert b.settle(2019) == pytest.approx(100_000 * 0.15 * 1.04)          # 15,600


def test_stcg_fy2016_with_3pct_cess():
    b = TaxBook(); b.add(2016, "st", 0.15, 100_000)
    assert b.settle(2016) == pytest.approx(100_000 * 0.15 * 1.03)          # 15,450


def test_ltcg_exemption_once_per_year():
    b = TaxBook(); b.add(2019, "lt", 0.10, 300_000)
    assert b.settle(2019) == pytest.approx((300_000 - 100_000) * 0.10 * 1.04)   # 20,800


def test_ltcg_from_fy2024_uses_125k_and_new_rate():
    b = TaxBook(); b.add(2025, "lt", 0.125, 300_000)
    assert b.settle(2025) == pytest.approx((300_000 - 125_000) * 0.125 * 1.04)  # 22,750


def test_st_loss_offsets_lt_gain():
    b = TaxBook(); b.add(2019, "st", 0.15, -50_000); b.add(2019, "lt", 0.10, 300_000)
    assert b.settle(2019) == pytest.approx((250_000 - 100_000) * 0.10 * 1.04)   # 15,600


def test_lt_loss_cannot_offset_st_gain_and_carries_forward():
    b = TaxBook(); b.add(2019, "st", 0.15, 100_000); b.add(2019, "lt", 0.10, -40_000)
    assert b.settle(2019) == pytest.approx(100_000 * 0.15 * 1.04)
    b.add(2020, "lt", 0.10, 180_000)                     # 180k - 40k carried = 140k; 40k taxable
    assert b.settle(2020) == pytest.approx(40_000 * 0.10 * 1.04)


def test_carry_forward_expires_after_8_years():
    b = TaxBook(); b.add(2010, "st", 0.15, -50_000); b.settle(2010)
    b.add(2019, "st", 0.15, 100_000)                     # 9 years later: loss has lapsed
    assert b.settle(2019) == pytest.approx(100_000 * 0.15 * 1.04)


def test_pre_2018_ltcg_exempt_and_losses_ignored():
    b = TaxBook(); b.add(2016, "lt", 0.0, 500_000); b.add(2016, "lt", 0.0, -900_000)
    assert b.settle(2016) == 0.0
    assert b.carry_lt == []


def test_dividend_tax_added_with_cess():
    b = TaxBook(); b.add_other_tax(2021, 3_000.0)
    assert b.settle(2021) == pytest.approx(3_000 * 1.04)


def test_holding_period_is_more_than_12_months():
    assert not taxes.is_long_term(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01"))
    assert taxes.is_long_term(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-04"))


def test_grandfathering_uses_31jan2018_high():
    # bought 2015 at 100 (cost incl. charges), FMV high on 31 Jan 2018 = 150, sold 2019 at 180:
    # cost = max(100, min(150, 180)) = 150 -> gain 30 per share
    idx = pd.bdate_range("2015-01-01", "2019-06-28")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}, index=idx)
    df.loc["2018-01-31", "high"] = 150.0
    df.loc[df.index >= "2019-01-01", ["open", "high", "low", "close"]] = 180.0
    sv = taxes.Sleeve("X", df, [1], [len(df) - 1], 0.0, 0.0, 10_000.0)
    sv.div[:] = 0.0
    book = TaxBook()
    for t in range(len(df)):
        sv.step(book, t)
    fy = taxes.fy_of(df.index[-1])
    shares = 10_000.0 / 100.0
    stt = shares * 180.0 * taxes.STT / 100
    # proceeds net of zero commission; STT added back; basis excludes STT
    expected_gain = shares * 180.0 + stt - shares * 150.0
    assert book.lt[fy][0.10] == pytest.approx(expected_gain)


def test_dividend_raises_basis_and_is_taxed_once_as_income():
    idx = pd.bdate_range("2021-04-01", "2021-12-31")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}, index=idx)
    sv = taxes.Sleeve("X", df, [1], [], 0.0, 0.0, 10_000.0)
    sv.div[:] = 0.0
    sv.div[50] = 0.02   # 2% dividend on day 50
    book = TaxBook()
    for t in range(len(df)):
        sv.step(book, t)
    shares = 10_000.0 / 100.0
    assert sv.basis == pytest.approx(shares * 100.0 * (1 - taxes.STT / 100) + 0.02 * shares * 100.0)
    assert book.other[2021] == pytest.approx(taxes.DIVIDEND_RATE * 0.02 * shares * 100.0)


def test_interest_on_idle_cash_is_credited_and_taxed():
    idx = pd.bdate_range("2021-04-01", "2021-04-30")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}, index=idx)
    sv = taxes.Sleeve("X", df, [], [], 0.0, 0.0, 10_000.0)
    import numpy as np
    sv.rf = np.full(len(df), 0.0002)
    book = TaxBook()
    for t in range(len(df)):
        sv.step(book, t)
    earned = 10_000.0 * ((1.0002) ** (len(df) - 1) - 1)
    assert sv.cash == pytest.approx(10_000.0 + earned)
    assert book.other[2021] == pytest.approx(taxes.INTEREST_RATE * earned)
