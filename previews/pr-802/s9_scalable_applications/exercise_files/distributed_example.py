import os
from argparse import ArgumentParser

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import BertForMaskedLM

SEED = 42
BATCH_SIZE = 8
NUM_EPOCHS = 3


class YourDataset(Dataset):
    """Implement your dataset here."""

    def __init__(self) -> None:
        pass


def main() -> None:
    """Main function for running the distributed example."""
    parser = ArgumentParser("DDP usage example")
    args = parser.parse_args()

    # `torchrun` sets the local rank of the process as an environment variable
    args.local_rank = int(os.environ["LOCAL_RANK"])

    # keep track of whether the current process is the `master` process
    # (totally optional, but I find it useful for data loading, logging, etc.)
    args.is_master = args.local_rank == 0

    # set the device
    args.device = torch.device("cuda", args.local_rank)

    # initialize PyTorch distributed using environment variables (you could also do this more explicitly by specifying
    # `rank` and `world_size`, but I find using environment variables makes it so that you can easily use the same
    # script on different machines)
    dist.init_process_group(backend="nccl", init_method="env://")
    torch.cuda.set_device(args.local_rank)

    # set the seed for all GPUs (also make sure to set the seed for random, numpy, etc.)
    torch.cuda.manual_seed_all(SEED)

    # initialize your model (BERT in this example)
    model = BertForMaskedLM.from_pretrained("bert-base-uncased")

    # send your model to GPU
    model = model.to(args.device)

    # initialize distributed data parallel (DDP)
    model = DistributedDataParallel(model, device_ids=[args.local_rank], output_device=args.local_rank)

    # initialize your dataset
    dataset = YourDataset()

    # initialize the DistributedSampler
    sampler = DistributedSampler(dataset)

    # initialize the dataloader
    dataloader = DataLoader(dataset=dataset, sampler=sampler, batch_size=BATCH_SIZE)

    # start your training!
    for epoch in range(NUM_EPOCHS):
        # reshuffle differently every epoch (otherwise every epoch sees the same order)
        sampler.set_epoch(epoch)

        # put model in train mode
        model.train()

        # optional: let all processes sync up before starting a new epoch (DDP already syncs in every backward pass)
        dist.barrier()

        for _, batch in enumerate(dataloader):
            # send batch to device
            batch = tuple(t.to(args.device) for t in batch)

            # forward pass
            outputs = model(*batch)

            # compute loss
            loss = outputs[0]

            # etc.


if __name__ == "__main__":
    main()
