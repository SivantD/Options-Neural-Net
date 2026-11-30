"""
This it's the base theoretical BSM model for pricing,
which we can use for comparing the ML pricer and mid market price

author: Winston
"""

from pathlib import Path
import pandas as pd
from blackscholes import BlackScholesCall, BlackScholesPut

def bsm_price(row):
    """Return the European BSM price and Greeks using quoted IV."""
    if row['option_type'] == 'call':
        pricer = BlackScholesCall
    elif row['option_type'] == 'put':
        pricer = BlackScholesPut
    else:
        raise ValueError(f"Unknown option type: {row['option_type']}")

    option = pricer(
        S=row['underlying_last'],
        K=row['strike'],
        T=row['dte'] / 365.0,
        r=row['r'],
        sigma=row['iv'],
        q=0.0,  # TSLA paid no dividends during this dataset's sample.
    )
    price = option.price()
    # Keep the library's raw units: time in years, volatility/rates in decimals.
    return pd.Series({
        'bsm_price': price,
        'bsm_delta': option.delta(),
        'bsm_spot_delta': option.spot_delta(),
        'bsm_gamma': option.gamma(),
        'bsm_vega': option.vega(),
        'bsm_theta': option.theta(),
        'bsm_rho': option.rho(),
        'bsm_epsilon': option.epsilon(),
        'bsm_vanna': option.vanna(),
        'bsm_charm': option.charm(),
        'bsm_vomma': option.vomma(),
        'bsm_veta': option.veta(),
        'bsm_phi': option.phi(),
        'bsm_speed': option.speed(),
        'bsm_zomma': option.zomma(),
        'bsm_color': option.color(),
        'bsm_ultima': option.ultima(),
        'bsm_dual_delta': option.dual_delta(),
        'bsm_dual_gamma': option.dual_gamma(),
        'bsm_alpha': option.alpha(),
        # Elasticity is undefined if the model price is zero.
        'bsm_lambda': option.lambda_greek() if price > 0 else float('nan'),
    })


def main():
    root = Path(__file__).resolve().parents[1]
    df = pd.read_parquet(root / 'data' / 'cleaned' / 'tsla_clean.parquet')

    # Each returned Series becomes one row of price and Greek columns.
    results = df.apply(bsm_price, axis=1)
    df[results.columns] = results
    df['bsm_error'] = df['bsm_price'] - df['mid']

    print(df[['quote_date', 'option_type', 'strike', 'dte', 'mid', 'bsm_price', 'bsm_error']].head(10))
    print(df[['bsm_delta', 'bsm_gamma', 'bsm_vega', 'bsm_theta', 'bsm_rho', 'bsm_charm']].head(10))
    print('MAE:', df['bsm_error'].abs().mean())
    print('RMSE:', (df['bsm_error'] ** 2).mean() ** 0.5)

    # Compare calls and puts separately.
    """ the outcome of the model price spicious for now"""
    summary = {}
    for option_type, label in [('call', 'Calls'), ('put', 'Puts')]:
        options = df[df['option_type'] == option_type]
        inside_spread = options['bsm_price'].between(options['bid'], options['ask'])
        summary[label] = {
            'Average signed error': f"${options['bsm_error'].mean():.3f}",
            'Average absolute error': f"${options['bsm_error'].abs().mean():.3f}",
            'Model price inside market bid–ask spread': f"{inside_spread.mean():.1%}",
        }

    print('\nCall and put comparison:')
    print(pd.DataFrame(summary).to_string())

    return df

if __name__ == "__main__":
    main()
