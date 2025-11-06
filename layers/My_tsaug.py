# from statsmodels.tsa.stattools import adfuller
import math
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import numpy as np
from tsaug import TimeWarp, Crop, Quantize, Drift, Reverse
import tsaug
from tsaug.visualization import plot
import matplotlib.pyplot as plt

def adp_aug(tensor, drift_min=0.1, drift_max=0.5, drift_probability=0.5, reverse_probability=0.5):
    device = tensor.device
    B,T,N = tensor.shape
    x = tensor.cpu().numpy()
    y = np.random.rand(B, T, 2)
    my_augmenter = (
            TimeWarp() * 1  # random time warping 5 times in parallel
            + Crop(size=T)  # random crop subsequences with length size
            # + Quantize(n_levels=[10, 20, 30])  # random quantize to 10-, 20-, or 30- level sets
            + Drift(max_drift=(drift_min, drift_max)) @ drift_probability  # with 50% probability, random drift the signal up to 10% - 20%
            + Reverse() @ reverse_probability  # with 50% probability, reverse the sequence
            #  下面两个随便加的
            + tsaug.AddNoise(scale=0.01)
            + tsaug.Convolve(window="flattop", size=11)
            + tsaug.Crop(size=300)
            + tsaug.Pool(size=2)
            + tsaug.TimeWarp(n_speed_change=5, max_speed_ratio=3)
    )
    x, y = my_augmenter.augment(x, y)
    tensor = torch.from_numpy(x).to(device).to(tensor.dtype)
    return tensor
