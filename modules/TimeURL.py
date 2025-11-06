import math
import sys
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import globals
import layers.time_augmented
import modules.ModernTCN
from augmentor.time_dp_augmentor import TimeDPAugmentor
from augmentor.time_gan_augmentor import TimeGANConfig, TimeGAN
from augmentor.time_vae_augmentor import TimeVAEConfig, TimeVAE
from augmentor.time_vqvae_prior_augmentor import (
    VQPriorAugConfig,
    TimeVQVAEPriorAugmentor,
)
from augmentor.ts_diffusion_augmentor import DiffusionModel1D
from layers.Cnn_layers import *
from layers.time_augmented import *
from wqjUtil.agmData import AGMDataset


def hierarchical_contrastive_loss(z1, z2, alpha=0.8, temporal_unit=0, temp=1.0):
    loss = torch.tensor(0.0, device=z1.device)
    d = 0

    while z1.size(1) > 1:
        if alpha != 0:
            if d == 0:
                loss += alpha * instance_contrastive_loss_mixup(z1, z2, temp)
            else:
                loss += alpha * instance_contrastive_loss_mixup(z1, z2, temp)

        if d >= temporal_unit:
            if 1 - alpha != 0:
                if d == 0:
                    loss += (1 - alpha) * temporal_contrastive_loss_mixup(z1, z2, temp)
                else:
                    loss += (1 - alpha) * temporal_contrastive_loss_mixup(z1, z2, temp)

        d += 1

        # temporal downsampling for multi-scale hierarchy
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss_mixup(z1, z2, temp)
            d += 1

    return loss / d


def temporal_contrastive_loss_mixup(z1, z2, temp=1.0):
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2
    beta = 0.2

    if T == 1:
        return z1.new_tensor(0.0)

    # mix along time axis
    uni_z1 = alpha * z1 + (1 - alpha) * z1[:, torch.randperm(z1.shape[1]), :].view(z1.size())
    uni_z2 = beta * z2 + (1 - beta) * z2[:, torch.randperm(z1.shape[1]), :].view(z2.size())

    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=1)

    sim = torch.matmul(z[:, : 2 * T, :], z.transpose(1, 2)) / temp  # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]

    if T > 1500:
        z, sim = z.cpu(), sim.cpu()
        torch.cuda.empty_cache()

    logits = -F.log_softmax(logits, dim=-1)
    logits = logits[:, : 2 * T, : (2 * T - 1)]

    t = torch.arange(T, device=z1.device)
    loss = (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2
    return loss


def instance_contrastive_loss_mixup(z1, z2, temp=1.0):
    B, T = z1.size(0), z1.size(1)
    alpha = 0.2
    beta = 0.2

    if B == 1:
        return z1.new_tensor(0.0)

    # mix along instance (batch) axis
    uni_z1 = alpha * z1 + (1 - alpha) * z1[torch.randperm(z1.shape[0]), :, :].view(z1.size())
    uni_z2 = beta * z2 + (1 - beta) * z2[torch.randperm(z2.shape[0]), :, :].view(z2.size())

    z = torch.cat([z1, z2, uni_z1, uni_z2], dim=0)
    z = z.transpose(0, 1)  # T x 2B x C
    sim = torch.matmul(z[:, : 2 * B, :], z.transpose(1, 2)) / temp  # T x 2B x 2B

    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]  # T x 2B x (2B-1)
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    logits = logits[:, : 2 * B, : (2 * B - 1)]

    i = torch.arange(B, device=z1.device)
    loss = (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2
    return loss


def freq_mix(x, rate=0.5, dim=1):
    """Frequency-domain mixup: drop some dominant frequencies from x
    and replace them with those from a shuffled batch.
    """
    device = x.device
    x_f = torch.fft.fft(x, dim=dim)

    # random mask determining which positions to modify
    m = torch.FloatTensor(x_f.shape).uniform_().to(device)
    m = m < rate

    amp = abs(x_f)
    _, index = amp.sort(dim=dim, descending=True)
    # mark less dominant magnitudes as True (keep top-2 as dominant)
    dominant_mask = index > 2
    m = torch.bitwise_and(m, dominant_mask)

    freal = x_f.real.masked_fill(m, 0)
    fimag = x_f.imag.masked_fill(m, 0)

    # shuffle along batch dimension to source replacement frequencies
    b_idx = np.arange(x.shape[0])
    np.random.shuffle(b_idx)
    x2 = x[b_idx]
    x2_f = torch.fft.fft(x2, dim=dim)

    m = torch.bitwise_not(m)
    freal2 = x2_f.real.masked_fill(m, 0)
    fimag2 = x2_f.imag.masked_fill(m, 0)

    freal += freal2
    fimag += fimag2

    x_f = torch.complex(freal, fimag)
    x = torch.abs(torch.fft.ifft(x_f, dim=dim))
    return x


class TimeURL(nn.Module):
    def __init__(self, seconds=200, device=None):
        super(TimeURL, self).__init__()  # patch_len indicates length per patch
        self.padding_patch_layer = nn.ReplicationPad1d((0, 8))
        self.part = globals.MODEL_PART
        self.data_dim = globals.DATA_DIM
        self.device = device
        self.seconds = seconds

        """
        part=1: CNN model
        part=2: Transformer-based self-attention model
        """
        if self.part == 1:
            # TimeSeriesCNN(nvars=9, patch_num=25, patch_len=16, num_filters=512, kernel_size=16, out_dim=96 * 9)
            self.cnn_model = modules.ModernTCN.Model(
                modules.ModernTCN.modelTcn_config(gpu_index=globals.GPU_INDEX)
            )
        if self.part == 2:
            # Ablation study hyperparameters
            self.is_connect = False
            self.is_mask = globals.IS_MASKING
            d_model = 32  # output feature size
            nhead = 1  # originally 8 heads
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=128,  # 256, 128 (64 is insufficient)
                dropout=0.1,
                activation="relu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
            self.adaptor = nn.Linear(self.data_dim, d_model)
            self.decoder_adaptor = nn.Linear(d_model, self.data_dim)

        # Learnable coefficients for augmentation mixture
        theta = globals.ADP_THETA
        self.freq_theta = nn.Parameter(torch.tensor(random.random()))
        self.neighbors_theta = nn.Parameter(torch.tensor(random.random()))
        self.drift_theta = nn.Parameter(torch.tensor(random.random()))
        self.reverse_theta = nn.Parameter(torch.tensor(random.random()))  # 1
        self.noise_theta = nn.Parameter(torch.tensor(random.random()))

        # If using a single method, force its weight to 1.0
        if globals.SINGLE_METHOD == "freq_theta":
            self.freq_theta = nn.Parameter(torch.tensor(1.0))
        if globals.SINGLE_METHOD == "neighbors_theta":
            self.neighbors_theta = nn.Parameter(torch.tensor(1.0))
        if globals.SINGLE_METHOD == "drift_theta":
            self.drift_theta = nn.Parameter(torch.tensor(1.0))
        if globals.SINGLE_METHOD == "reverse_theta":
            self.reverse_theta = nn.Parameter(torch.tensor(1.0))
        if globals.SINGLE_METHOD == "noise_theta":
            self.noise_theta = nn.Parameter(torch.tensor(1.0))

        # ADF: produce mixture coefficients from input via a linear layer
        self.ADF = nn.Linear(self.seconds * self.data_dim, 5)

        self.act_class = F.gelu
        self.class_dropout = nn.Dropout(0.05)
        if self.part == 1:
            self.head_class = MLPClassifier(864, 128, 2)  # 864, 1800
        elif self.part == 2:
            # hidden size was 128 before; 2 or 4 does not work well
            self.head_class = MLPClassifier(self.seconds * d_model, 8, 2)

        self.decoder = MLPClassifier(96 * self.data_dim, 1024, self.seconds * self.data_dim)
        # self.init_model(train=False, test=True)

        if globals.CENTER_LOCAL_LOSS:
            self.center_encoder = TimeSeriesCNN(
                nvars=self.data_dim,
                patch_num=1,
                patch_len=self.seconds,
                num_filters=64,
                kernel_size=15,
                out_dim=self.seconds * d_model,
            )
            self.center_head_class = MLPClassifier(self.seconds * d_model * 2, 128, 2)

        # Other augmentation backbones (optional, loaded from checkpoints)
        if globals.augmentor:
            if globals.augmentor_model == "vae":
                print("augmentor: VAE")
                cfg = TimeVAEConfig(
                    in_channels=self.data_dim,
                    latent_channels=32,
                    base_channels=8,
                    layers=8,
                    beta=1e-3,
                )
                self.augmentor = TimeVAE(cfg).to(device)

                vae_save_path = r"/home/wqj/studyLiterature/JF-main/time_vae_trained.pt"
                checkpoint = torch.load(vae_save_path, map_location=device)
                cfg_loaded = TimeVAEConfig(**checkpoint["config"])
                self.augmentor = TimeVAE(cfg_loaded).to(device)
                self.augmentor.load_state_dict(checkpoint["state_dict"])
                self.augmentor.eval()

            elif globals.augmentor_model == "diffusion":
                print("augmentor: diffusion")
                diffusion_save_path = r"/home/wqj/studyLiterature/JF-main/diffusion_trained.pt"
                checkpoint = torch.load(diffusion_save_path, map_location=device)
                self.augmentor = DiffusionModel1D(
                    in_channels=checkpoint["config"]["in_channels"],
                    base_channels=checkpoint["config"]["base_channels"],
                    num_layers=checkpoint["config"]["num_layers"],
                    num_steps=checkpoint["config"]["num_steps"],
                ).to(device)
                self.augmentor.load_state_dict(checkpoint["state_dict"])
                self.augmentor.eval()

            elif globals.augmentor_model == "gan":
                print("augmentor: GAN")
                gan_save_path = r"/home/wqj/studyLiterature/JF-main/timegan_trained.pt"
                ckpt = torch.load(gan_save_path, map_location=device)
                # rebuild with saved config
                cfg = TimeGANConfig(**ckpt["config"])
                self.augmentor = TimeGAN(cfg).to(device)
                self.augmentor.load_state_dict(ckpt["state_dict"])
                self.augmentor.eval()

            elif globals.augmentor_model == "time_dp":
                time_dp_save_path = r"/home/wqj/studyLiterature/JF-main/time_dp_trained.pt"
                ckpt = torch.load(time_dp_save_path, map_location=device)
                self.augmentor = TimeDPAugmentor(**ckpt["config"]).to(device)
                self.augmentor.load_state_dict(ckpt["state_dict"])
                self.augmentor.eval()

            elif globals.augmentor_model == "time_vqprior":
                time_vqprior_save_path = r"/home/wqj/studyLiterature/JF-main/time_vqprior_trained.pt"
                ckpt = torch.load(time_vqprior_save_path, map_location=device)
                cfg_loaded = VQPriorAugConfig(**ckpt["config"])
                self.augmentor = TimeVQVAEPriorAugmentor(cfg_loaded).to(device)
                self.augmentor.load_state_dict(ckpt["state_dict"])
                self.augmentor.eval()

        # self.augmentor = DiffusionModel1D(in_channels=self.data_dim, base_channels=64, num_layers=8, num_steps=1000).to(device)
        # self.mlp_center = nn.Linear(4, 2)



    def forward(self, x):  # input shape: [B, 200, 9]
        # Optional: use external learned augmentors
        if globals.augmentor:
            if globals.augmentor_model == "vae":
                x_aug = self.augmentor.augment(x, sigma=0.4)
            elif globals.augmentor_model == "diffusion":
                x_aug = self.augmentor.augment(x, strength=0.5, steps=100)
            elif globals.augmentor_model == "gan":
                x_aug = self.augmentor.augment(x, strength=0.5)
            elif globals.augmentor_model == "time_dp":
                x_aug = self.augmentor.augment(x, strength=0.5, steps=100)
            elif globals.augmentor_model == "time_vqprior":
                x_aug = self.augmentor.augment(x, strength=0.5, topk=5, temperature=1.0)

        # Use a linear layer to produce mixture weights (ADF)
        elif globals.IS_ADF_LINEAR:
            theta = self.ADF(x.clone().reshape(x.shape[0], -1))
            x_aug = (
                theta[:, 0].unsqueeze(1).unsqueeze(1) * freq_mix(x.clone(), rate=0.5, dim=1)
                + theta[:, 1].unsqueeze(1).unsqueeze(1) * find_non_neighbors(x.clone())
                + theta[:, 2].unsqueeze(1).unsqueeze(1) * drift_augmentation(x.clone())
                + theta[:, 3].unsqueeze(1).unsqueeze(1) * reverse_augmentation(x.clone())
                + theta[:, 4].unsqueeze(1).unsqueeze(1) * add_noise_augmentation(x.clone())
            )

        # Evaluate a single augmentation method only (for ablations)
        elif globals.SINGLE_METHOD == "freq_theta":
            x_aug = self.freq_theta * freq_mix(x.clone(), rate=0.5, dim=1)
        elif globals.SINGLE_METHOD == "neighbors_theta":
            x_aug = self.neighbors_theta * find_non_neighbors(x.clone())
        elif globals.SINGLE_METHOD == "drift_theta":
            x_aug = self.drift_theta * drift_augmentation(x.clone())
        elif globals.SINGLE_METHOD == "reverse_theta":
            x_aug = self.reverse_theta * reverse_augmentation(x.clone())
        elif globals.SINGLE_METHOD == "noise_theta":
            x_aug = self.noise_theta * add_noise_augmentation(x.clone())

        # Default: learnable linear combination of all augmentations
        else:
            x_aug = (
                self.freq_theta * freq_mix(x.clone(), rate=0.5, dim=1)
                + self.neighbors_theta * find_non_neighbors(x.clone())
                + self.drift_theta * drift_augmentation(x.clone())
                + self.reverse_theta * reverse_augmentation(x.clone())
                + self.noise_theta * add_noise_augmentation(x.clone())
            )

        x = x.permute(0, 2, 1)
        x_aug = x_aug.permute(0, 2, 1)

        # Set masking ratio (e.g., 20%)
        mask_ratio = globals.MASK_RATIO
        device = x.device

        # Number of elements to mask along the last dimension
        num_elements_to_mask = int(x.size(2) * mask_ratio)

        # Randomly sample mask indices
        mask_indices = torch.randint(low=0, high=x.size(2), size=(num_elements_to_mask,))
        mask = torch.ones(x.size(2), dtype=torch.bool, device=device)
        mask[mask_indices] = False
        self.mask = mask

        # Apply mask on the last dimension
        masked_x = x.clone().detach()
        masked_x[:, :, ~mask] = 0
        ori_x = x.detach()

        if self.part == 1:
            x = x.permute(0, 2, 1)
            x_aug = x_aug.permute(0, 2, 1)
            masked_x = masked_x.permute(0, 2, 1)

            x_feature = self.cnn_model(x)
            x_feature = x_feature.reshape(x.shape[0], 16, -1)  # [B, 96, 9]

            x_aug_feature = self.cnn_model(x_aug).reshape(x.shape[0], 16, -1)

            masked_x = self.cnn_model(masked_x)
            masked_x = self.decoder(masked_x).reshape(x.shape[0], self.data_dim, self.seconds)
            mask_expanded = mask.unsqueeze(0).unsqueeze(0).expand(ori_x.shape[0], self.data_dim, -1)

        elif self.part == 2:
            x = x.permute(0, 2, 1)
            x_aug = x_aug.permute(0, 2, 1)
            if self.is_mask:
                masked_x = masked_x.permute(0, 2, 1)

            # project to feature space
            x_ = self.adaptor(x)
            x_aug_ = self.adaptor(x_aug)
            if self.is_mask:
                masked_x_ = self.adaptor(masked_x)

            if not self.is_connect:
                x_feature = self.encoder(x_)
                x_aug_feature = self.encoder(x_aug_)
                if self.is_mask:
                    masked_x = self.encoder(masked_x_)
            else:
                if self.is_mask:
                    x_connect = torch.cat((x_, x_aug_, masked_x_), dim=1)
                else:
                    x_connect = torch.cat((x_, x_aug_), dim=1)
                x_connect_feature = self.encoder(x_connect)
                x_feature = x_connect_feature[:, : self.seconds, :]
                x_aug_feature = x_connect_feature[:, self.seconds : self.seconds + self.seconds, :]
                if self.is_mask:
                    masked_x = x_connect_feature[:, self.seconds : self.seconds + self.seconds, :]

            if globals.CENTER_LOCAL_LOSS:
                # input shape: [B, 200, 9]
                x_center_feature = self.center_encoder(x.reshape(x.shape[0], x.shape[-1], -1, 1))  # [B, 6400]
                # reshape to [B, 200, 32]
                x_center_feature = x_center_feature.reshape(x_center_feature.shape[0], -1, 32)
                x_aug_center_feature = self.center_encoder(
                    x_aug.reshape(x_aug.shape[0], x_aug.shape[-1], -1, 1)
                )
                x_aug_center_feature = x_aug_center_feature.reshape(x_center_feature.shape[0], -1, 32)

                self.center_local_loss = hierarchical_contrastive_loss(
                    x_center_feature, x_aug_center_feature
                )

            if self.is_mask:
                masked_x = self.decoder_adaptor(masked_x)

            ori_x = ori_x.permute(0, 2, 1)
            if self.is_mask:
                mask_expanded = mask.unsqueeze(0).unsqueeze(-1).expand(
                    ori_x.shape[0], self.seconds, self.data_dim
                )

        # Reconstruction loss (only on masked positions)
        if self.is_mask:
            self.reconstruction_loss = F.mse_loss(ori_x[mask_expanded], masked_x[mask_expanded])

        # Hierarchical contrastive loss
        self.h_loss = hierarchical_contrastive_loss(x_feature, x_aug_feature)

        if globals.CENTER_LOCAL_LOSS:
            feature_center_local = torch.cat((x_center_feature, x_feature), dim=1)
            feature_center_local = feature_center_local.permute(0, 2, 1)  # move channel to the middle
            feature_center_local = self.act_class(feature_center_local)
            feature_center_local = self.class_dropout(feature_center_local)
            feature_center_local = feature_center_local.reshape(
                feature_center_local.shape[0], -1
            )  # z_cnn = [B, 864]
            x_result = self.center_head_class(feature_center_local)
            return x_result

        x_feature = x_feature.permute(0, 2, 1)  # move channel to the middle
        x_feature = self.act_class(x_feature)
        x_feature = self.class_dropout(x_feature)
        x_feature = x_feature.reshape(x_feature.shape[0], -1)  # z_cnn = [B, 864]
        x_result = self.head_class(x_feature)
        return x_result


if __name__ == "__main__":
    pass
