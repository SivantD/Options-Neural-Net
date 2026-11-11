"""
Tests for price_american (baseline models/binomialtree.py).

Run from this folder with either:
    python test_binomialtree.py
    pytest test_binomialtree.py -v

Reference values were computed independently (American CRR tree with 8,000
steps, averaged over 8,000 and 8,001 steps to remove odd/even oscillation) and
are NOT taken from the function under test. Every check is on American pricing.

Conventions assumed: T = (expiry - valuation).days / 365, continuous
compounding for rate and div_yield, vol as a decimal.
"""
from datetime import date

from binomialtree import price_american

TOL = 0.01          # absolute tolerance in dollars at steps=1000 (CRR error here is < 0.003)
STEPS = 1000

D0 = date(2023, 1, 3)
D_1Y = date(2024, 1, 3)       # 365 days  -> T = 1.0
D_182 = date(2023, 7, 4)      # 182 days  -> T = 182/365
D_30 = date(2023, 2, 2)       # 30 days   -> T = 30/365


def price(S, K, expiry, r, v, q=0.0, kind="put", steps=STEPS, start=D0):
    return price_american(spot=S, strike=K, valuation_date=start, expiry_date=expiry,
                          rate=r, vol=v, div_yield=q, steps=steps, option_type=kind)


# --- Known values --------------------------------------------------------------------

def test_atm_american_put():
    # S=K=100, r=5%, vol=20%, T=1, no dividends. Reference 6.0904.
    p = price(100, 100, D_1Y, 0.05, 0.20, kind="put")
    assert abs(p - 6.0904) < TOL, p


def test_itm_american_put_182_days():
    # S=90, K=100, r=4%, vol=35%, T=182/365. Reference 14.1380.
    p = price(90, 100, D_182, 0.04, 0.35, kind="put")
    assert abs(p - 14.1380) < TOL, p


def test_short_dated_otm_put():
    # S=100, K=80, r=5%, vol=45%, T=30/365. Reference 0.18119.
    p = price(100, 80, D_30, 0.05, 0.45, kind="put")
    assert abs(p - 0.18119) < 0.002, p


def test_call_without_dividends():
    # S=K=100, r=5%, vol=20%, T=1, q=0. Reference 10.4506.
    # (With q=0 and r>0 an American call is never exercised early.)
    p = price(100, 100, D_1Y, 0.05, 0.20, kind="call")
    assert abs(p - 10.4506) < TOL, p


def test_call_with_dividend_yield():
    # S=110, K=100, r=3%, q=8%, vol=25%, T=1. Reference 13.5662.
    p = price(110, 100, D_1Y, 0.03, 0.25, q=0.08, kind="call")
    assert abs(p - 13.5662) < TOL, p


# --- Early exercise ------------------------------------------------------------------

def test_deep_itm_put_is_worth_intrinsic():
    # S=50, K=100, r=5%, T=1: exercising immediately (K - S = 50) beats waiting,
    # so the American put equals intrinsic value.
    p = price(50, 100, D_1Y, 0.05, 0.20, kind="put")
    assert abs(p - 50.0) < 1e-6, p


def test_deep_itm_call_with_high_dividend_is_worth_intrinsic():
    # S=150, K=100, r=3%, q=8%: immediate exercise is optimal, so price = S - K = 50.
    p = price(150, 100, D_1Y, 0.03, 0.25, q=0.08, kind="call")
    assert abs(p - 50.0) < 1e-6, p


def test_dividends_lower_call_and_raise_put():
    c0 = price(100, 100, D_1Y, 0.05, 0.20, q=0.0, kind="call")
    c1 = price(100, 100, D_1Y, 0.05, 0.20, q=0.04, kind="call")
    p0 = price(100, 100, D_1Y, 0.05, 0.20, q=0.0, kind="put")
    p1 = price(100, 100, D_1Y, 0.05, 0.20, q=0.04, kind="put")
    assert c1 < c0, (c0, c1)
    assert p1 > p0, (p0, p1)


# --- Expiry on the valuation date ----------------------------------------------------

def test_zero_days_to_expiry_returns_intrinsic():
    assert abs(price(110, 100, D0, 0.05, 0.3, kind="call", start=D0) - 10.0) < 1e-9
    assert abs(price(90, 100, D0, 0.05, 0.3, kind="put", start=D0) - 10.0) < 1e-9
    assert price(90, 100, D0, 0.05, 0.3, kind="call", start=D0) == 0.0
    assert price(110, 100, D0, 0.05, 0.3, kind="put", start=D0) == 0.0


# --- Sanity properties ---------------------------------------------------------------

def test_price_bounds():
    for S, K in [(80, 100), (100, 100), (120, 100)]:
        c = price(S, K, D_182, 0.05, 0.3, kind="call")
        p = price(S, K, D_182, 0.05, 0.3, kind="put")
        assert max(S - K, 0) - 1e-9 <= c <= S + 1e-9, (S, K, c)
        assert max(K - S, 0) - 1e-9 <= p <= K + 1e-9, (S, K, p)


def test_price_increases_with_volatility():
    for kind in ("call", "put"):
        lo = price(100, 100, D_182, 0.05, 0.20, kind=kind)
        hi = price(100, 100, D_182, 0.05, 0.40, kind=kind)
        assert hi > lo, (kind, lo, hi)


def test_call_rises_and_put_falls_with_spot():
    assert price(110, 100, D_182, 0.05, 0.3, kind="call") > price(100, 100, D_182, 0.05, 0.3, kind="call")
    assert price(110, 100, D_182, 0.05, 0.3, kind="put") < price(100, 100, D_182, 0.05, 0.3, kind="put")


def test_converges_as_steps_increase():
    p500 = price(100, 100, D_1Y, 0.05, 0.20, kind="put", steps=500)
    p1000 = price(100, 100, D_1Y, 0.05, 0.20, kind="put", steps=1000)
    p2000 = price(100, 100, D_1Y, 0.05, 0.20, kind="put", steps=2000)
    assert abs(p500 - p2000) < 0.01, (p500, p2000)
    assert abs(p1000 - p2000) < 0.01, (p1000, p2000)


# --- Inputs --------------------------------------------------------------------------

def test_invalid_option_type_raises():
    try:
        price(100, 100, D_1Y, 0.05, 0.2, kind="straddle")
    except ValueError:
        return
    raise AssertionError("expected ValueError for option_type='straddle'")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
