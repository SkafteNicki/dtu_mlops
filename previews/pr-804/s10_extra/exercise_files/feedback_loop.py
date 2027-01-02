"""Simulate a demand forecast that is retrained on the sales it influences itself."""

import numpy as np

N_STORES = 200
N_WEEKS = 26
TRUE_DEMAND = 100  # average number of units customers want per store per day


def simulate(seed: int = 42) -> list[dict[str, float]]:
    """Run the closed loop: forecast -> order -> sales -> retrain -> forecast."""
    rng = np.random.default_rng(seed)
    forecast = float(TRUE_DEMAND)  # the first forecast equals the true average demand
    history = []

    for week in range(N_WEEKS):
        demand = rng.normal(TRUE_DEMAND, 25, size=(N_STORES, 7)).clip(min=0)  # never observed in the real world
        order = np.full((N_STORES, 7), forecast)  # decision: stock exactly what the model says
        sales = np.minimum(demand, order)  # we cannot sell more than we have in stock

        history.append(
            {
                "week": week,
                "forecast": forecast,
                "mae": np.abs(forecast - sales).mean(),  # the error the company can measure
                "lost_sales": 100 * (demand - sales).sum() / demand.sum(),  # only known because we simulate the demand
                "leftover": (order - sales).mean(),
            },
        )

        forecast = float(sales.mean())  # retrain on last week's sales

    return history


if __name__ == "__main__":
    print("week  forecast   MAE  lost sales  leftover units")
    for row in simulate()[::5]:
        print(
            f"{row['week']:4d}  {row['forecast']:8.1f}  {row['mae']:4.1f}  {row['lost_sales']:9.1f}%"
            f"  {row['leftover']:14.1f}",
        )
