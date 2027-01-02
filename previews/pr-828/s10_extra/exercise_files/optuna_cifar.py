import optuna
from train_cifar import train


def objective(trial: optuna.Trial) -> float:
    """Objective function for Optuna to optimize."""
    lr = ...  # fill in this
    channels = ...  # fill in this
    return train(lr=lr, channels=channels)
