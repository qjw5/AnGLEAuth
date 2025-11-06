# from statsmodels.tsa.stattools import adfuller
import math
import random

import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import numpy as np
from tsaug import TimeWarp, Crop, Quantize, Drift, Reverse
import tsaug
from tsaug.visualization import plot
import matplotlib.pyplot as plt
import torch
import numpy as np
from scipy.interpolate import CubicSpline
from typing import Union, Tuple, List, Optional, Callable

import torch
import numpy as np
from scipy.interpolate import CubicSpline
from typing import Union, Tuple, List, Optional, Callable

import torch
import numpy as np
from scipy.interpolate import CubicSpline
from typing import Union, Tuple, List, Optional, Callable



# 抽样对比
def find_non_neighbors(tensor):
    bt, n, m = tensor.shape
    new_tensor = tensor.clone()

    # 逐个遍历每个 batch 的数据
    for i in range(bt):
        # 随机选择一个不同的 batch 数据
        # 这里我们排除当前索引 i，选择一个随机的非邻域 batch
        non_neighbor_indices = list(range(bt))
        non_neighbor_indices.remove(i)  # 排除当前 batch
        random_index = torch.randint(0, len(non_neighbor_indices), (1,)).item()
        non_neighbor_idx = non_neighbor_indices[random_index]

        # 用非邻域 batch 的数据替换当前 batch 数据
        new_tensor[i, :, :] = tensor[non_neighbor_idx, :, :]

    return new_tensor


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
            + tsaug.Quantize(n_levels=20)
            + tsaug.TimeWarp(n_speed_change=5, max_speed_ratio=3)
    )
    x, y = my_augmenter.augment(x, y)
    tensor = torch.from_numpy(x).to(device).to(tensor.dtype)
    return tensor



def drift_augmentation(
        X: torch.Tensor,  # 输入的 PyTorch tensor，形状为 (batch_size, time_steps, channels)
        max_drift: Union[float, Tuple[float, float]] = 0.1,  # 漂移的最大幅度
        n_drift_points: Union[int, List[int]] = 3,  # 漂移的点数
        kind: str = "additive",  # 漂移类型，'additive' 或 'multiplicative'
        per_channel: bool = True,  # 是否为每个通道应用独立漂移
        normalize: bool = True,  # 是否先归一化时间序列
        prob: float = 1.0,  # 漂移的概率
        seed: Optional[int] = 1  # 随机种子
) -> torch.Tensor:
    """
    Drift the value of time series using PyTorch.

    Parameters:
    ----------
    X : torch.Tensor
        The input time series tensor with shape (batch_size, time_steps, channels).

    max_drift : float or tuple, optional
        The maximal drift to be applied. If float, all series (and all channels if `per_channel` is True)
        will be drifted by the same amount. If tuple, a random value will be chosen from this interval. Default: 0.5.

    n_drift_points : int or list, optional
        The number of drift points to define a drift trend in the series. Default: 3.

    kind : str, optional
        The type of drift, either 'additive' or 'multiplicative'. Default: 'additive'.

    per_channel : bool, optional
        Whether to apply independent drifting trends for each channel. Default: True.

    normalize : bool, optional
        Whether to normalize the series before applying the drift. Default: True.

    prob : float, optional
        The probability that the drift will be applied. Default: 1.0.

    seed : int, optional
        Random seed for reproducibility.

    Returns:
    -------
    torch.Tensor
        The augmented time series tensor.
    """
    # Set the random seed if provided
    if seed is not None:
        torch.manual_seed(seed)

    N, T, C = X.shape  # N: batch size, T: time steps, C: channels
    device = X.device

    # Probability check
    if prob != 1.0:
        if torch.rand(1).item() > prob:
            return X  # If probability check fails, return the original tensor

    # Determine the number of drift points
    if isinstance(n_drift_points, int):
        n_drift_points = [n_drift_points]

    # Create a tensor to hold the drift for each series
    drift = torch.zeros((N, T, C), dtype=X.dtype).to(device)

    # Generate drift for each series and channel
    rand = torch.random.manual_seed(seed)
    for i in range(N):
        for c in range(C if per_channel else 1):
            n_drift = torch.randint(0, len(n_drift_points), size=(1,)).item()  # 使用 torch.randint 随机选择漂移点数
            n_drift = n_drift_points[n_drift]  # 获取选中的漂移点数

            # Generate random drift anchors (start, middle, end)
            # 正态分布的均值是0，标准差是1
            anchors = torch.cumsum(torch.normal(mean=torch.zeros(n_drift + 2), std=torch.ones(n_drift + 2)), dim=0)

            # Interpolation function
            spline = CubicSpline(np.linspace(0, T, n_drift + 2), anchors.numpy())
            drift_curve = torch.tensor(spline(np.arange(T)))

            drift[i, :, c] = drift_curve  # Apply drift to the series or channel

    # Normalize the drift if specified
    if normalize:
        X_min, X_max = X.min(dim=1, keepdim=True)[0], X.max(dim=1, keepdim=True)[0]
        X_range = X_max - X_min
        drift = drift * (X_range / drift.abs().max(dim=1, keepdim=True)[0])  # Normalize drift

    # Apply the max drift
    if isinstance(max_drift, (float, int)):
        drift = drift * max_drift
    else:
        # 假设 max_drift 是一个元组，例如 (0.1, 0.5)
        drift = drift * (max_drift[0] + (max_drift[1] - max_drift[0]) * torch.rand(N, 1, C if per_channel else 1))

    # Apply drift (additive or multiplicative)
    if kind == 'additive':
        X_aug = X + drift
    elif kind == 'multiplicative':
        X_aug = X * (1 + drift)

    return X_aug

def reverse_augmentation(X: torch.Tensor, theta = 0.1, prob: float = 1.0, seed: Optional[int] = None) -> torch.Tensor:
    """
    Reverse the time line of the series with a given probability.

    Parameters
    ----------
    X : torch.Tensor
        The input tensor with shape (batch_size, time_steps, channels).
    prob : float, optional
        The probability of reversing the series. Default is 1.0.
    seed : int, optional
        The random seed. Default is None.

    Returns
    -------
    torch.Tensor
        The augmented tensor, with the time axis reversed with probability `prob`.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Randomly decide whether to reverse the sequence
    if torch.rand(1).item() < prob:
        B, T, C = X.shape
        # 选取长度
        theta_length = int(T * theta)
        start = torch.randint(0, T - theta_length + 1, (1,))
        end = start + theta_length
        X_aug = X
        X_aug[:, start:end, :] = X[:, start:end, :].flip(dims=[1])
    else:
        X_aug = X

    return X_aug

def add_noise_augmentation(
        X: torch.Tensor,
        loc: Union[float, Tuple[float, float], List[float]] = 0.0,
        scale: Union[float, Tuple[float, float], List[float]] = 0.01,
        distr: str = "gaussian",
        kind: str = "additive",
        per_channel: bool = True,
        normalize: bool = True,
        prob: float = 1.0,
        seed: Optional[int] = None
) -> torch.Tensor:
    """
    Add random noise to the time series.

    Parameters
    ----------
    X : torch.Tensor
        The input tensor with shape (batch_size, time_steps, channels).
    loc : float, list, or tuple, optional
        Mean of the random noise.
    scale : float, list, or tuple, optional
        Standard deviation of the random noise.
    distr : str, optional
        Distribution of the random noise. 'gaussian', 'laplace', or 'uniform'.
    kind : str, optional
        How the noise is added: 'additive' or 'multiplicative'.
    per_channel : bool, optional
        Whether to sample independent noise for each channel.
    normalize : bool, optional
        Whether to normalize the series before adding noise.
    prob : float, optional
        The probability of augmenting a series with noise.
    seed : int, optional
        The random seed for reproducibility.

    Returns
    -------
    torch.Tensor
        The augmented tensor with added noise.
    """
    device = X.device
    if seed is not None:
        torch.manual_seed(seed)

    # Check distribution type and create corresponding noise generator
    if distr == "gaussian":
        gen_noise = lambda size: torch.normal(mean=0.0, std=1.0, size=size)
    elif distr == "laplace":
        gen_noise = lambda size: torch.laplace(mean=0.0, std=1.0, size=size)
    else:  # uniform distribution
        gen_noise = lambda size: torch.uniform(low=-(3 ** 0.5), high=3 ** 0.5, size=size)

    # Handling location (mean) of the noise
    if isinstance(loc, (float, int)):
        loc_tensor = torch.full((X.shape[0],), loc)
    elif isinstance(loc, tuple):
        loc_tensor = torch.uniform(low=loc[0], high=loc[1], size=(X.shape[0],))
    else:
        loc_tensor = torch.tensor(loc)

    # Handling scale (standard deviation) of the noise
    if isinstance(scale, (float, int)):
        scale_tensor = torch.full((X.shape[0],), scale)
    elif isinstance(scale, tuple):
        scale_tensor = torch.uniform(low=scale[0], high=scale[1], size=(X.shape[0],))
    else:
        scale_tensor = torch.tensor(scale)

    # Generate noise
    if per_channel:
        noise = gen_noise(X.shape)  # (batch_size, time_steps, channels)
    else:
        noise = gen_noise((X.shape[0], X.shape[1], 1))  # (batch_size, time_steps, 1)
        noise = noise.expand(-1, -1, X.shape[2])  # Expand to match channels

    # Scale and shift the noise by the loc and scale
    noise = noise * scale_tensor.view(-1, 1, 1) + loc_tensor.view(-1, 1, 1)

    # Apply the noise to the input series
    noise = noise.to(device)
    if kind == "additive":
        if normalize:
            X_aug = X + noise * (X.max(dim=1, keepdim=True)[0] - X.min(dim=1, keepdim=True)[0])
        else:
            X_aug = X + noise
    else:  # multiplicative
        X_aug = X * (1.0 + noise)

    return X_aug


if __name__ == "__main__":
    import torch
    import matplotlib.pyplot as plt

    # 生成从 0 到 2pi 的 200 个点
    x = torch.linspace(0, 2 * torch.pi, 200)

    # 对每个点计算正弦值
    y = torch.sin(x)
    y2 = y.clone()  # 保留原始的正弦波

    # 假设 drift_augmentation 是一个增强方法，应用到 y 上
    # y = add_noise_augmentation(y.reshape(1, 200, 1), seed=random.randint(1, 1000)).reshape(200, )
    y = add_noise_augmentation(y.reshape(1, 200, 1), seed=random.randint(1, 1000)).reshape(200, )

    # 绘制结果
    plt.plot(x.numpy(), y.numpy(), label='Augmented Sine', color='blue')  # 绘制增强后的正弦波
    plt.plot(x.numpy(), y2.numpy(), label='Original Sine', color='red', linestyle='--')  # 绘制原始正弦波

    # 添加标题和标签
    plt.title('Sine of values from 0 to 2pi')
    plt.xlabel('x')
    plt.ylabel('sin(x)')
    plt.grid(True)

    # 添加图例
    plt.legend()

    # 显示图形
    plt.show()

    print(x.shape)

