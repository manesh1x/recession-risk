"""Command line: python -m recession_risk {backtest,now,refresh}"""

import argparse

from . import data
from .backtest import summary, walk_forward, warnings_before
from .features import build_features, build_target
from .model import LogisticRegression


def main(argv=None):
    parser = argparse.ArgumentParser(prog="recession_risk", description=__doc__)
    parser.add_argument("command", choices=["backtest", "now", "refresh"])
    parser.add_argument("--plot", metavar="FILE", help="with backtest: save the chart here")
    parser.add_argument("--latest", action="store_true", help="with backtest: use the refreshed data")
    args = parser.parse_args(argv)

    if args.command == "refresh":
        frame = data.refresh()
        print(f"Saved {len(frame)} quarters, {frame.index[0]} to {frame.index[-1]}")
        return

    use_latest = args.latest or (args.command == "now" and data.LATEST.exists())
    macro = data.load(data.LATEST if use_latest else data.DATA)
    recession = data.recession_quarters(macro.index)
    X = build_features(macro)
    y = build_target(recession)

    if args.command == "now":
        known = y.reindex(X.index).dropna().index
        model = LogisticRegression().fit(X.loc[known], y[known])
        print(f"Data through {X.index[-1]}")
        print(f"Chance of a recession in the next 4 quarters: {model.predict_proba(X.iloc[[-1]])[0]:.0%}")
        print("\nWhat moves the model (standardized weights):")
        for name, weight in sorted(zip(X.columns, model.weights_[1:], strict=True), key=lambda p: -abs(p[1])):
            print(f"  {name:<18} {weight:+.2f}")
        return

    results = walk_forward(X, y)
    s = summary(results)
    print(f"Tested on {s['quarters']} quarters, {results.index[0]} to {results.index[-1]}\n")
    print(f"AUC                 {s['auc']:.2f}   (0.50 is a coin flip)")
    print(f"Brier score         {s['brier']:.3f}  (base rate alone: {s['brier_base_rate']:.3f})")
    print(f"Precision at 50%    {s['precision']:.0%}")
    print(f"Recall at 50%       {s['recall']:.0%}\n")
    print(warnings_before(results, recession).to_string(index=False, formatters={"peak_risk_before": "{:.0%}".format}))
    if args.plot:
        from .plot import draw

        draw(results, recession, args.plot)
        print(f"\nChart saved to {args.plot}")


if __name__ == "__main__":
    main()
