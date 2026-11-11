### Binomial Tree Model
### This .py file is for the binomial tree model and any other helper functions

import QuantLib as ql
from datetime import date

## -- Binomial Tree Options Pricing ----------------------------

def price_american(spot: float, strike: float, valuation_date: date, expiry_date: date,
             rate: float, vol: float, div_yield: float=0.0, steps: int=500, option_type: str='put') -> float:
    """
    Returns the price of an American put or call option (defined by option_type).

    Args:
        spot (float):                stock price at time 0.
        strike (float):              strike or exercise price.
        valuation_date (date):       Date from which the option is valued.
        expiry_date (date):          Expiry date of the option.
        rate (float):                risk-free rate, continuously compounded, as a
                                     decimal (e.g. 0.05 for 5%).
        vol (float):                 annualized volatility of the underlying asset,
                                     as a decimal (e.g. 0.45 for 45%).
        div_yield (float, optional): dividend yield, continuously compounded, as a
                                     decimal. Defaults to 0.
        steps (int, optional):       depth of binomial tree. Defaults to 500.
        option_type (str, optional): 'put' or 'call' option. Defaults to 'put'.

    Returns:
        float: the model price of the option.

    Raises:
        ValueError: if option_type is not 'put' or 'call'.
    """
    # Validation error for the option type
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    
    # When expiry date <= valuation date => option cost is its intrinsic value
    if expiry_date <= valuation_date:
        return max(spot - strike, 0.0) if option_type == 'call' else max(strike - spot, 0.0)
    
    today = ql.Date.from_date(valuation_date)
    ql.Settings.instance().evaluationDate = today
    maturity_date = ql.Date.from_date(expiry_date)
    
    spot_val = ql.SimpleQuote(spot)
    dividend = ql.SimpleQuote(div_yield)
    rf = ql.SimpleQuote(rate)
    volatility = ql.SimpleQuote(vol)
    
    # term structures
    flat_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, ql.QuoteHandle(rf), ql.Actual365Fixed()))
    dividend_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, ql.QuoteHandle(dividend), ql.Actual365Fixed()))
    vol_ts = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), ql.QuoteHandle(volatility), ql.Actual365Fixed()))
    
    # bsm process
    bsm_process = ql.BlackScholesMertonProcess(ql.QuoteHandle(spot_val), dividend_ts, flat_ts, vol_ts)
    
    # Define the option
    payoff = ql.PlainVanillaPayoff(ql.Option.Put, strike) if option_type == "put" else ql.PlainVanillaPayoff(ql.Option.Call, strike)
    exercise = ql.AmericanExercise(today, maturity_date)
    american_option = ql.VanillaOption(payoff, exercise)
    
    # set binomial tree pricing engine
    binomial_engine = ql.BinomialVanillaEngine(bsm_process, "crr", steps=steps)
    american_option.setPricingEngine(binomial_engine)
    
    return american_option.NPV()


