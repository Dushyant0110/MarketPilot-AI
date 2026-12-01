# MarketPilot-AI Project Brief

## Purpose
Research and evaluate systematic trading strategies in a reproducible workflow, beginning with historical research and paper trading.

## Initial scope
- Initial market: To be decided
- Initial asset universe: To be decided
- Decision frequency: To be decided
- Initial execution mode: Backtesting and paper trading only

## First-version capabilities
- Validated and versioned historical market data
- Time-aligned feature generation that avoids look-ahead bias
- A transparent benchmark and at least one explainable strategy
- Backtesting with documented fees, spread, slippage, and fill assumptions
- Portfolio-level position and exposure controls
- Reproducible experiment records and performance reports
- Monitored paper trading with a tested halt procedure

## Later research areas
- Real-time, sourced information about world events, company news, economic releases, and market rules that may affect assets
- A documented library of strategies from books, papers, interviews, and other online sources, translated into testable rules
- Cross-asset context and regime analysis
- Neural-network and other learned strategy research, compared with simple baselines
- Automated trading only after separate validation, operational review, and explicit deployment approval

## Evaluation principles
No strategy is assumed to be profitable. Evaluate results out of sample and after estimated trading costs. Track net expectancy, win rate, average win and loss, drawdown, volatility, exposure, turnover, costs, and benchmark-relative performance together. A higher win rate alone is not sufficient evidence of a sound strategy.

## Day 30 objective
Deliver a reproducible research pipeline and a reviewed, bounded paper-trading prototype. This is not a profit target and does not authorize live trading.

## Safety and operating boundaries
- Research and paper trading are the initial operating scope.
- Learned models may propose signals or portfolio targets; independent risk controls must validate them.
- Hard limits, monitoring, audit logs, and a stop mechanism are required for paper trading.
- Live-capital use requires additional validation, independent review, and explicit approval.
- Never commit API keys, passwords, or account credentials to this repository.

## Open decisions
- Select the initial market and data source.
- Select the initial assets and decision frequency.
- Define prototype risk limits and paper-trading review criteria.
