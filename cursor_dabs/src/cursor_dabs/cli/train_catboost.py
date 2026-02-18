import argparse

from cursor_dabs.log_and_register_models import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost churn model")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--run-name", default="cursor_run_cb")
    parser.add_argument("--n-trials", type=int, default=300)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--min-precision", type=float, default=0.60)
    parser.add_argument("--disable-autolog", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        run_name=args.run_name,
        experiment_name=args.experiment_name,
        n_trials=args.n_trials,
        early_stopping_rounds=args.early_stopping_rounds,
        model_type="catboost",
        min_precision=args.min_precision,
        disable_autolog=not args.disable_autolog,
        evaluate=args.evaluate,
    )


if __name__ == "__main__":
    main()

