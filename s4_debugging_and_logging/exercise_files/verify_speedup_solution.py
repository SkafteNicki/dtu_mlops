"""Check the claims in agent_optimizations.py: repeated, interleaved timings together with the quality of the model."""

import statistics
import time
from collections.abc import Callable

import torch
from agent_optimizations import CHANGES, DEVICE, baseline, load_tensors
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook

REPEATS = 5


def synchronize() -> None:
    """Wait for all work that is queued on the accelerator, so that it is included in the timing."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def timed(function: Callable[[], nn.Module]) -> tuple[nn.Module, float]:
    """Run a function and return its result together with the elapsed time in seconds."""
    synchronize()
    start = time.perf_counter()
    result = function()
    synchronize()
    return result, time.perf_counter() - start


def count_steps(function: Callable[[], nn.Module]) -> int:
    """Count how many optimizer steps a function takes."""
    steps = 0

    def hook(*_: object) -> None:
        nonlocal steps
        steps += 1

    handle = register_optimizer_step_post_hook(hook)
    function()
    handle.remove()
    return steps


@torch.no_grad()
def accuracy(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute the accuracy on the test set."""
    return (model(images.to(DEVICE)).argmax(dim=1).cpu() == labels).float().mean().item()


def main() -> None:
    """Compare all changes against the baseline."""
    test_images, test_labels = load_tensors(train=False)
    variants = {"baseline": baseline, **CHANGES}

    # This untimed pass doubles as the warm-up
    steps = {name: count_steps(function) for name, function in variants.items()}

    times: dict[str, list[float]] = {name: [] for name in variants}
    accuracies: dict[str, list[float]] = {name: [] for name in variants}
    for seed in range(REPEATS):
        # Running all variants in every round spreads slow drift, such as a laptop heating up, over all of them
        for name, function in variants.items():
            torch.manual_seed(seed)
            model, elapsed = timed(function)
            times[name].append(elapsed)
            accuracies[name].append(accuracy(model, test_images, test_labels))

    reference = statistics.median(times["baseline"])
    print(f"{'variant':<10}{'median':>9}{'min':>9}{'max':>9}{'speedup':>9}{'steps':>7}{'accuracy':>18}")
    for name in variants:
        median = statistics.median(times[name])
        mean, std = statistics.mean(accuracies[name]), statistics.stdev(accuracies[name])
        print(
            f"{name:<10}{median:>8.2f}s{min(times[name]):>8.2f}s{max(times[name]):>8.2f}s{reference / median:>8.1f}x"
            f"{steps[name]:>7}{mean:>10.3f} ± {std:.3f}",
        )


if __name__ == "__main__":
    main()
