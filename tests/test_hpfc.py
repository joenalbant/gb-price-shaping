import pytest

from gbpricing.calendar import settlement_index
from gbpricing.hpfc import build_hpfc, check_calibration, implied_offpeak
from gbpricing.shaping import shape_factors_by_year, smooth_shape_factors


def test_implied_offpeak_known_value():
    # 10 periods, 4 peak at 120, base 100 -> offpeak = (1000 - 480) / 6
    assert implied_offpeak(100, 120, 10, 4) == pytest.approx(520 / 6)


@pytest.mark.parametrize("method", ["ratio", "additive"])
def test_hpfc_reproduces_forwards_exactly(hist, forwards, method):
    sh = smooth_shape_factors(shape_factors_by_year(hist, method=method))
    curve = build_hpfc(forwards, sh, method=method)
    chk = check_calibration(curve, forwards)
    assert chk["base_error"].abs().max() < 1e-9
    assert chk["peak_error"].abs().max() < 1e-9
    assert len(curve) == len(settlement_index("2027-01-01", "2027-12-31"))


def test_hpfc_keeps_evening_peak(forwards, shape):
    curve = build_hpfc(forwards, shape)
    jun_wd = curve[(curve["month"] == "2027-06-01") & (curve["day_type"] == "weekday")]
    assert jun_wd.groupby("slot")["price_gbp_mwh"].mean().idxmax() in range(30, 40)