"""AdverSim IDS — Command-line interface."""

import click
import numpy as np
from pathlib import Path


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """AdverSim IDS — Adversarial attack gym for ML-based intrusion detection."""


DATASET_OPTION = click.option(
    "--dataset",
    type=click.Choice(["nsl-kdd", "cicids2017", "cicids2017-corrected"]),
    required=True,
)
SPLIT_OPTION = click.option(
    "--split",
    type=click.Choice(["random", "official"]),
    default="random",
    show_default=True,
    help="Evaluation protocol. 'official' uses the dataset's shipped test "
         "partition (NSL-KDD KDDTest+); 'random' is the stratified 80/20 split.",
)


@cli.command()
@DATASET_OPTION
@SPLIT_OPTION
def preprocess(dataset: str, split: str):
    """Download and preprocess a dataset."""
    click.echo(f"Preprocessing {dataset} (split={split})...")

    from adversim.data.registry import build_dataset
    ds = build_dataset(dataset, split)

    ds.load_and_preprocess()
    click.echo(f"  X_train: {ds.X_train.shape}  X_test: {ds.X_test.shape}")
    click.echo(f"  Features: {ds.n_features}  Mutable: {ds.n_mutable}")
    click.echo(f"  Train attack ratio: {ds.y_train.mean():.2%}")
    click.echo(f"  Test attack ratio:  {ds.y_test.mean():.2%}")
    click.echo("Done.")


@cli.command()
@DATASET_OPTION
@SPLIT_OPTION
@click.option("--model", type=click.Choice(["rf", "mlp"]), required=True)
@click.option("--seed", type=int, default=0, show_default=True)
def train(dataset: str, split: str, model: str, seed: int):
    """Train an IDS model on a dataset."""
    click.echo(f"Training {model} on {dataset} (split={split}, seed={seed})...")

    from adversim.data.registry import build_dataset, model_path
    ds = build_dataset(dataset, split)
    ds.load_and_preprocess()

    # Create model
    if model == "rf":
        from adversim.models.random_forest import RandomForestIDS
        ids_model = RandomForestIDS(random_state=seed)
        ids_model.fit(ds.X_train, ds.y_train)
    else:
        from adversim.models.mlp import MLPIDS
        ids_model = MLPIDS(n_features=ds.n_features)
        ids_model.fit(ds.X_train, ds.y_train, seed=seed)

    # Evaluate
    result = ids_model.evaluate(ds.X_test, ds.y_test)
    click.echo(f"  Accuracy: {result['accuracy']:.4f}")

    save_path = model_path(dataset, split, model, seed=seed)
    ids_model.save(save_path)
    click.echo(f"  Model saved to {save_path}")


@cli.command()
@DATASET_OPTION
@SPLIT_OPTION
@click.option("--model", type=click.Choice(["rf", "mlp"]), required=True)
@click.option("--attack", type=click.Choice(["fgsm", "pgd", "jsma", "zoo", "nes", "rl_ppo", "rl_dqn"]),
              multiple=True, required=True)
@click.option("--n-samples", type=int, default=500, help="Number of attack samples to use")
@click.option("--seed", type=int, default=0, show_default=True,
              help="Which trained checkpoint to attack")
def benchmark(dataset: str, split: str, model: str, attack: tuple,
              n_samples: int, seed: int):
    """Run adversarial attacks and benchmark results."""
    click.echo(f"Benchmarking on {dataset} (split={split}) with {model}...")

    from adversim.data.registry import build_dataset, model_path
    ds = build_dataset(dataset, split)
    ds.load_and_preprocess()

    from adversim.gym_env.constraints import FeatureConstraints
    constraints = FeatureConstraints(mask=ds.feature_mask)

    # Load model
    if model == "mlp":
        from adversim.models.mlp import MLPIDS
        ids_model = MLPIDS(n_features=ds.n_features)
        ids_model.load(model_path(dataset, split, "mlp", seed=seed))
    else:
        from adversim.models.random_forest import RandomForestIDS
        ids_model = RandomForestIDS()
        ids_model.load(model_path(dataset, split, "rf", seed=seed))

    # Build attack instances
    attacks_list = []
    for atk_name in attack:
        atk = _create_attack(atk_name, ids_model, constraints, ds)
        attacks_list.append(atk)

    # Get attack samples
    attack_mask = ds.y_test == 1
    X_attacks = ds.X_test[attack_mask]

    # Run benchmark
    from adversim.evaluation.evaluator import Evaluator
    evaluator = Evaluator()
    df = evaluator.run_full_benchmark(
        attacks=attacks_list,
        X_test_attacks=X_attacks,
        primary_model=ids_model,
        feature_names=ds.feature_names if hasattr(ds, 'feature_names') else None,
        n_samples=n_samples,
    )

    # Generate plots
    from adversim.evaluation.plots import generate_all_plots
    generate_all_plots(df)

    # Print summary
    from adversim.evaluation.report import print_summary
    print_summary(df)


@cli.command()
@click.option("--results", type=click.Path(exists=True),
              default="results/benchmark_latest.csv")
@click.option("--plot/--no-plot", default=True)
def evaluate(results: str, plot: bool):
    """Load and display results from a previous benchmark run."""
    from adversim.evaluation.report import load_results, print_summary

    df = load_results(results)
    print_summary(df)

    if plot:
        from adversim.evaluation.plots import generate_all_plots
        generate_all_plots(df)


def _create_attack(name: str, ids_model, constraints, dataset):
    """Factory function to create attack instances by name."""
    if name == "fgsm":
        from adversim.attacks.fgsm import FGSMAttack
        return FGSMAttack(ids_model, constraints)
    elif name == "pgd":
        from adversim.attacks.pgd import PGDAttack
        return PGDAttack(ids_model, constraints)
    elif name == "jsma":
        from adversim.attacks.jsma import JSMAAttack
        return JSMAAttack(ids_model, constraints)
    elif name == "zoo":
        from adversim.attacks.zoo import ZOOAttack
        return ZOOAttack(ids_model, constraints, max_iter=50)
    elif name == "nes":
        from adversim.attacks.nes import NESAttack
        return NESAttack(ids_model, constraints, iterations=50)
    elif name == "rl_ppo":
        from adversim.attacks.rl_agent import RLAttack
        return RLAttack(ids_model, constraints, dataset=dataset, algorithm="ppo")
    elif name == "rl_dqn":
        from adversim.attacks.rl_agent import RLAttack
        return RLAttack(ids_model, constraints, dataset=dataset, algorithm="dqn")
    else:
        raise ValueError(f"Unknown attack: {name}")


if __name__ == "__main__":
    cli()
