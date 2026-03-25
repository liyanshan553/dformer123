import argparse
from models.builder import EncoderDecoder as segmodel
import torch
import torch.nn as nn
from importlib import import_module
from thop import profile

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="train config file path")
    parser.add_argument("--height", type=int, default=480, help="input image height")
    parser.add_argument("--width", type=int, default=640, help="input image width")
    args = parser.parse_args()

    config = getattr(import_module(args.config), "C")
    criterion = nn.CrossEntropyLoss(reduction="mean", ignore_index=config.background)
    BatchNorm2d = nn.BatchNorm2d
    model = segmodel(cfg=config, criterion=criterion, norm_layer=BatchNorm2d)
    device = torch.device("cuda:0")
    model.eval()
    model.to(device)

    rgb = torch.ones(1, 3, args.height, args.width).to(device)
    depth = torch.ones(1, 1, args.height, args.width).to(device)

    flops, params = profile(model, inputs=(rgb, depth))
    print("Params: {:.2f}M".format(params / (10**6)))
    print("FLOPs: {:.2f}G".format(flops / (10**9)))
