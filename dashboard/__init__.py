"""Dashboard package."""
try:
    from dashboard.components import (
        create_cumulative_performance_chart,
        create_equity_curves_chart,
        create_asset_allocation_donut,
        create_candlestick_chart,
        create_drawdown_chart,
        create_regime_distribution_chart,
    )
except ImportError:
    from .components import (
        create_cumulative_performance_chart,
        create_equity_curves_chart,
        create_asset_allocation_donut,
        create_candlestick_chart,
        create_drawdown_chart,
        create_regime_distribution_chart,
    )
