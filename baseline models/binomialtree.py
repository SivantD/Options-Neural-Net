### Binomial Tree Model
### This .py file is for the binomial tree model and any other helper functions

## -- Binomial Tree Options Pricing ----------------------------

def binomial(S0: float, K: float, T: float, r: float, sigma: float, N: int=100, option_type: str='put') -> float:
    """
    Returns the options price of a put or call option (defined by option_type).

    Args:
        S0 (float): stock price at time 0
        K (float): strike or exercise price
        T (float): time to expiry
        r (float): risk-free rate
        sigma (float): volatility of underlying asset
        N (int, optional): depth of binomial tree. Defaults to 100.
        option_type (str, optional): 'put' or 'call' option. Defaults to 'put'.
    """