### Binomial Tree Model
### This .py file is for the binomial tree model and any other helper functions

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
    if option_type not in ('call', 'put'):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    