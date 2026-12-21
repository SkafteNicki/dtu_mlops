import torch


def rock_paper_scissors():
    """Return train and test datasets for Rock-Paper-Scissors."""
    # exchange with the Rock-Paper-Scissors dataset
    train = torch.randn(2370, 3, 64, 64)
    test = torch.randn(372, 3, 64, 64)
    return train, test
