import argparse
import torch
import time

parser = argparse.ArgumentParser()
parser.add_argument("--scale",
    type=int,
    default=1)
parser.add_argument("--gpuid",
    type=int,
    default=0)
args = parser.parse_args()

torch.cuda.set_device(args.gpuid)
device = torch.device(f'cuda:{args.gpuid}')

a = torch.rand(40*args.scale, 1*args.scale, device=device)
b = torch.rand(40*args.scale, 1*args.scale, device=device)

while 1:
    a * b
    time.sleep(0.0016)