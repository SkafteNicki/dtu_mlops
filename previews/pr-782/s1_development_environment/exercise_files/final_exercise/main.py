import torch
import typer
from data_solution import rock_paper_scissors
from model import MyAwesomeModel

app = typer.Typer()


@app.command()
def train(lr: float = 1e-3) -> None:
    """Train a model on Rock-Paper-Scissors."""
    print("Training day and night")
    print(lr)

    # TODO: Implement training loop here
    model = MyAwesomeModel()
    train_set, _ = rock_paper_scissors()


@app.command()
def evaluate(model_checkpoint: str) -> None:
    """Evaluate a trained model."""
    print("Evaluating like my life depends on it")
    print(model_checkpoint)

    # TODO: Implement evaluation logic here
    model = torch.load(model_checkpoint)
    _, test_set = rock_paper_scissors()


if __name__ == "__main__":
    app()
