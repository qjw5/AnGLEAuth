import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Cnn_layers import (
    TimeSeriesMamba,
    TimeSeriesCNN,
    TimeSeriesTransformer,
    MLPClassifier,
    AE,
)
from layers.RevIN import RevIN
from modules.ModernTCN import ModernTCN
from modules.PatchTST import Model as TST
from modules.PatchTST import configParser
from modules.TimeURL import TimeURL
from modules.m3dmcnn import FeatureFusionBlock
from torchvision.models.densenet import DenseNet
# from kan import KAN
import modules.TimeLLM
from timm.models.vision_transformer import Mlp
import globals


class TCN(nn.Module):
    def __init__(self, patch=4, dim=9, device=None, seconds=800, configs=None):
        super().__init__()
        self.patch = patch
        self.seconds = seconds
        self.dim = dim  # input dimension (default 9)

        self.tcn = ModernTCN(
            task_name="classification",
            patch_size=4,
            patch_stride=4,
            stem_ratio=6,
            downsample_ratio=2,
            ffn_ratio=2,
            num_blocks=[1, 1, 1, 1],
            large_size=[31, 29, 27, 13],
            small_size=[5, 5, 5, 5],
            dims=[256, 256, 256, 512],
            dw_dims=[256, 256, 256, 256],
            nvars=self.patch,
            c_in=self.patch,
            seq_len=self.patch,
            class_num=2,
        )

        self.tst = TST(configs=configs)

        # there are in total (seconds * 9) values
        self.conv = nn.Conv2d(self.seconds * 9 // self.patch, 512, kernel_size=(1, 1), stride=(1, 1))

        self.act_class = F.gelu
        self.class_dropout = nn.Dropout(0.05)

        # self.kan = KAN(width=[256*2, 2], grid=10, k=3, device=device)
        self.head_class = nn.Linear(256 * 2, 2)  # TST 3 e_layers seconds=1200 ~41s/epoch; 1 e_layer ~17s/epoch
        self.ba_normal = nn.BatchNorm1d(256 * 2)
        self.revIn = RevIN(num_features=256 * 2)

        # learnable weights
        self.a = nn.Parameter(torch.zeros((1,)), requires_grad=True)
        self.b = nn.Parameter(torch.zeros((1,)), requires_grad=True)

        # learnable input mask (optional)
        # self.input_mask = nn.Parameter(torch.ones((self.seconds, )), requires_grad=True)

        # initialize
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.constant_(self.a, 1.0301)  # 1.0283
        nn.init.constant_(self.b, 1.0943)  # 1.0904


    def changeDimensions(self, x, conv: nn.Conv2d):
        x = x.permute(0, 2, 1)
        x = torch.unsqueeze(x, -1)
        x = conv(x)
        x = torch.squeeze(x, -1)
        x = x.permute(0, 2, 1)
        return x

    def forward(self, x):
        # self.patch must be consistent with model args: nvars=self.patch, c_in=self.patch, seq_len=self.patch
        # x = self.input_mask.unsqueeze(0).unsqueeze(-1) * x
        # [B, 200, 9]
        xTST = self.tst(x)  # ~0.0017s

        # feature from the model
        # self.feature = x

        x = x.reshape(x.shape[0], self.patch, -1)
        x = self.changeDimensions(x, self.conv)
        x = self.tcn(x)  # ~0.0056s

        x = x * self.a
        xTST = xTST * self.b

        # fuse features from two models
        x = torch.cat((xTST, x), dim=1)

        self.feature = x

        # RevIN temporal normalization
        x = self.revIn(x, "norm")
        # x = self.ba_normal(x)  # [B, 1, 512]
        x = self.act_class(x)
        x = self.class_dropout(x)
        x = x.reshape(x.shape[0], -1)
        x = self.head_class(x)
        # x = self.kan(x)

        return x


class TCN2(nn.Module):
    def __init__(self, patch=4, dim=9, device=None, seconds=200, configs=None):
        super().__init__()
        self.dim = dim  # input dimension (default 9)
        self.seconds = seconds

        # there are in total (seconds * 9) values
        self.act_class = F.gelu
        self.class_dropout = nn.Dropout(0.05)

        # CNN: torch.Tensor.unfold along a specific dimension
        # patch_num becomes (size_dim - size) / step + 1
        self.cnn_patch_len = 16  # 16
        self.unfold_step = 8
        self.padding_patch_layer = nn.ReplicationPad1d((0, 8))  # right-padding 8 -> formula below adds 8
        self.patch_num = (seconds + 8 - self.cnn_patch_len) // self.unfold_step + 1

        # initialize switches
        # self.initialize_weights()
        self.part = 5
        self.is_recon = False

        if self.part == 1 or self.part == 4:  # Transformer-based
            self.time_transformer = TimeSeriesTransformer(
                nvars=9, in_features=16, d_model=512, num_encoder_layers=3, num_decoder_layers=3
            )
            self.time_transformer2 = TimeSeriesTransformer(
                nvars=9, in_features=16, d_model=512, num_encoder_layers=3, num_decoder_layers=3
            )

        if self.part == 2 or self.part == 4:  # CNN-based
            out_dim = 96 * 9
            self.cnn_model = TimeSeriesCNN(
                nvars=9,
                patch_num=self.patch_num,
                patch_len=self.cnn_patch_len,
                num_filters=128,
                kernel_size=16,
                out_dim=out_dim,
            )
            self.cnn_model2 = TimeSeriesCNN(
                nvars=9, patch_num=1, patch_len=200, num_filters=512, kernel_size=31, out_dim=out_dim
            )
            self.head_class = nn.Linear(1728, 2)

        if self.part == 3:  # Mamba
            self.mamba = TimeSeriesMamba()
            self.mamba_fc = nn.Linear(3600, 2)

        if self.part == 4:  # CNN + Transformer
            self.cnn_trans_fc = MLPClassifier(512 + 96 * 9, 128, 2)

        if self.part == 5:  # TimeURL only
            self.timeURL = TimeURL(seconds=self.seconds, device=device)

        if self.part == 6:  # TimeLLM
            self.is_recon = False
            self.timeLLM = modules.TimeLLM.Model(modules.TimeLLM.timeLLM_config())
            if not self.is_recon:
                if self.timeLLM.construction == 1:
                    self.llm_fc = nn.Linear((200 + self.timeLLM.d_llm + 504 // 9) * 9, 2)
                elif self.timeLLM.construction == 2:
                    self.llm_fc = nn.Linear(self.timeLLM.d_llm, 2)
                # self.llm_fc = nn.Linear((200)*9, 2)
                # self.llm_fc = nn.Linear((768)*9, 2)
            else:
                self.llm_fc = Mlp((200 + self.timeLLM.d_llm + 504 // 9) * 9, 4096, 200 * 9)  # 4096

        if self.part == 7:  # AE-based reconstruction
            self.is_recon = True  # declare reconstruction mode
            self.AE = AE(3, nn.GELU())

    def forward(self, x):
        # self.patch must match model args: nvars=self.patch, c_in=self.patch, seq_len=self.patch
        identity = x
        x_aug = freq_mix(x, rate=0.5, dim=1)

        x = x.permute(0, 2, 1)
        x_aug = x_aug.permute(0, 2, 1)

        # ([B, 9, 16, 25])
        x = self.padding_patch_layer(x)
        x_aug = self.padding_patch_layer(x_aug)

        # unfold output size: (size_dim - size) / step + 1, where size_dim is the target dimension length
        x = x.unfold(dimension=-1, size=self.cnn_patch_len, step=self.unfold_step)
        x_aug = x_aug.unfold(dimension=-1, size=self.cnn_patch_len, step=self.unfold_step)

        x = x.permute(0, 1, 3, 2)
        x_aug = x_aug.permute(0, 1, 3, 2)

        if self.part == 1:  # Transformer-based
            trans_feature = self.time_transformer(x)
            # [B, 2]
            # trans_feature2 = self.time_transformer2(x)
            return trans_feature  # + trans_feature2

        elif self.part == 2:  # CNN-based
            identity = identity.unsqueeze(-1)
            identity = identity.permute(0, 2, 1, 3)
            aug_x_feature = self.cnn_model2(identity)

            x_feature = self.cnn_model(x)  # [B, 96, 9]

            x_feature = x_feature.reshape(x_feature.shape[0], -1)
            aug_x_feature = aug_x_feature.reshape(aug_x_feature.shape[0], -1)
            x_feature = torch.cat((x_feature, aug_x_feature), dim=1)

            # x = x.permute(0, 2, 1)  # move channel to the middle
            x_feature = self.act_class(x_feature)
            x_feature = self.class_dropout(x_feature)
            # x = x.reshape(x.shape[0], -1)  # z_cnn = [B, 864]
            y = self.head_class(x_feature)
            return y

        elif self.part == 3:  # Mamba
            x = self.mamba(identity)
            x_aug = self.mamba(freq_mix(identity))

            x = x.reshape(x.shape[0], -1)
            x_aug = x_aug.reshape(x_aug.shape[0], -1)
            x = torch.cat((x, x_aug), dim=1)
            x = self.act_class(x)
            x = self.class_dropout(x)
            x = self.mamba_fc(x)
            return x

        elif self.part == 4:  # Transformer + CNN
            trans_feature = self.time_transformer2(x)
            trans_feature = self.time_transformer2.combined_transformer

            x_feature = self.cnn_model(x)
            x_feature = x_feature.reshape(x_feature.shape[0], -1)

            x_feature = torch.cat((x_feature, trans_feature), dim=1)
            x_feature = self.act_class(x_feature)
            x_feature = self.class_dropout(x_feature)
            return self.cnn_trans_fc(x_feature)

        elif self.part == 5:  # TimeURL only
            x = self.timeURL(identity)
            self.h_loss = self.timeURL.h_loss
            if globals.CENTER_LOCAL_LOSS:
                self.center_local_loss = self.timeURL.center_local_loss
            if globals.IS_MASKING:
                self.reconstruction_loss = self.timeURL.reconstruction_loss
            return x

        elif self.part == 6:  # LLM-based
            y = self.timeLLM(identity, identity, identity, identity)
            y = y.reshape(y.shape[0], -1)
            identity = identity.reshape(identity.shape[0], -1)

            if self.is_recon:
                y = self.llm_fc(y)
                loss = F.mse_loss(identity, y)
                y = y.reshape(y.shape[0], self.seconds, self.dim)
                return loss, y

            return self.llm_fc(y)

        elif self.part == 7:  # AE reconstruction
            identity = identity.reshape(identity.shape[0], 3, 3, 200)
            y = self.AE(identity)
            loss = F.mse_loss(identity, y)
            y = y.reshape(y.shape[0], 200, 9)
            return loss, y

    def initialize_weights(self):
        pass

    def changeDimensions(self, x, conv: nn.Conv2d):
        x = x.permute(0, 2, 1)
        x = torch.unsqueeze(x, -1)
        x = conv(x)
        x = torch.squeeze(x, -1)
        x = x.permute(0, 2, 1)
        return x


def freq_mix(x, rate=0.5, dim=1):
    device = x.device
    x_f = torch.fft.fft(x, dim=dim)

    # m = torch.FloatTensor(x_f.shape).uniform_().cuda(device=device) < rate
    m = torch.FloatTensor(x_f.shape).uniform_()
    m = m.to(device)
    m = m < rate
    amp = abs(x_f)
    _, index = amp.sort(dim=dim, descending=True)
    dominant_mask = index > 2
    m = torch.bitwise_and(m, dominant_mask)
    freal = x_f.real.masked_fill(m, 0)
    fimag = x_f.imag.masked_fill(m, 0)

    x_f = torch.complex(freal, fimag)
    return torch.abs(torch.fft.ifft(x_f, dim=dim))


if __name__ == "__main__":
    pass
