import math

import torch

import torch.nn as nn
import torch.nn.functional as F
from layers.PatchTST_layers import *
# from mamba_ssm import Mamba


# 定义MLP模型
class MLPClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLPClassifier, self).__init__()
        # 定义第一个隐藏层
        self.fc1 = nn.Linear(input_size, hidden_size)
        # 定义第二个隐藏层
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        # 定义输出层
        self.fc3 = nn.Linear(hidden_size, num_classes)

        # 可以选择添加激活函数，例如ReLU
        self.gelu = F.gelu

        self.class_dropout = nn.Dropout(0.05)

        self.part = 1
        self.is_recon = False



    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        # 通过第一个隐藏层
        x = self.gelu(self.fc1(x))
        x = self.class_dropout(x)
        # 通过第二个隐藏层
        x = self.gelu(self.fc2(x))
        x = self.class_dropout(x)
        # 通过输出层，通常不添加激活函数，因为最后的输出用于分类
        x = self.fc3(x)
        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, stride=1):
        '''
            输出大小 = (输入大小 - 卷积核大小 + 2 * padding) / stride + 1
        '''
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 13) # kernel_size=16
        # self.bn1 = nn.BatchNorm1d(out_channels)
        self.gelu = nn.GELU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,  padding=padding, bias=False)
        # self.bn2 = nn.BatchNorm1d(out_channels)

        # 如果输入和输出的通道数不同，使用1x1卷积进行调整
        self.conv_shortcut = nn.Sequential()

        if in_channels != out_channels:
            self.conv_shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        # identity = x

        out = self.conv1(x)
        identity = out
        # out = self.bn1(out)
        out = self.gelu(out)

        out = self.conv2(out)
        # out = self.bn2(out)

        # 将特征进行残差连接
        out = out + identity
        out = self.gelu(out)

        return out

class TimeSeriesCNN(nn.Module):
    '''
    nvars=9, patch_num=1, patch_len=200, num_filters=64, kernel_size=15,out_dim=200 * d_model
    '''
    def __init__(self, nvars, patch_num, patch_len, num_filters, kernel_size, out_dim, feature_layer=False):
        super(TimeSeriesCNN, self).__init__()

        # 卷积层参数
        self.nvars = nvars #9
        self.patch_len = patch_len  # 每个小patch的长度为16
        self.patch_num = patch_num
        self.num_filters = num_filters  # 64
        self.kernel_size = kernel_size  # 15
        self.feature_layer = feature_layer
        self.out_dim = out_dim

        # 卷积层，每个变量有num_filters个滤波器 --nn.BatchNorm1d(dims[i]),
        self.convs = nn.ModuleList()
        self.convs_dim = self.num_filters * ((self.patch_len - self.kernel_size + 2 * 0) // 1 + 1) * self.patch_num
        for i in range(self.patch_num):
            cnn_layer = nn.Sequential(
                nn.Conv1d(self.nvars, self.num_filters, self.kernel_size),
                nn.GELU(),
            )
            self.convs.append(cnn_layer)

        self.convs2 = nn.ModuleList()
        self.convs_dim2 = 256 * ((self.patch_len - 7 + 2 * 0) // 1 + 1) * self.patch_num
        for i in range(self.patch_num):
            cnn_layer = nn.Sequential(
                nn.Conv1d(self.nvars, 256, 7),
                nn.GELU(),
            )
            self.convs2.append(cnn_layer)

        # 全连接层，将卷积层的输出转换为最终的类别预测
        # self.fc = nn.Linear(self.patch_num * self.num_filters * (patch_len - kernel_size + 1)*4, 512)
        # 卷积核输出大小 = (输入大小 - 卷积核大小 + 2 * padding) / stride + 1
        self.act_class = F.gelu
        self.class_dropout = nn.Dropout(0.05)
        pool_windows_size = 49
        pool_stride_size = 5
        # self.fc = nn.Linear(self.convs_dim + self.convs_dim2, out_dim)
        self.fc = nn.Linear(2048, out_dim)
        # self.pool = nn.MaxPool2d(pool_windows_size, stride=pool_stride_size)

        self.pool = nn.AdaptiveAvgPool2d((32, 32), )
        self.pool2 = nn.AdaptiveAvgPool2d((32, 32), )
        # self.pool = nn.AdaptiveAvgPool2d((pool_windows_size, pool_windows_size//2), )


        # MLP分类器
        # self.mlp = MLPClassifier(input_size=self.convs_dim + self.convs_dim2, hidden_size=512, num_classes=out_dim)

        if self.feature_layer:
            if out_dim >= 4068:
                self.conv1x1 = nn.Conv2d(self.convs_dim + self.convs_dim2, out_dim * 9, kernel_size=1)
            else:
                self.fc = nn.Linear(self.convs_dim + self.convs_dim2, out_dim*9*1)

    def forward(self, x): # x.shape [bt, 9, 200, 1]
        # x的维度为 [batch_size, nvars, patch_len, patch_num]
        # 首先，我们需要对每个变量的每个patch进行卷积操作

        # 初始化一个列表来存储nvars个变量的卷积结果,
        conv_results = []
        # 遍历每个patch_num
        for i in range(x.shape[-1]):
            # 选择当前变量的数据，维度变为 [batch_size,  nvars, patch_len]
            var_x = x[:, :, :, i]  # [bt, 9, 200]
            # 应用卷积
            conv = self.convs[i](var_x)  #
            conv = self.act_class(conv)  # [bt, 64, 186]
            conv = self.pool(conv)       # [bt, 4, 28]
            # 将卷积结果添加到列表中
            conv_results.append(conv)

        conv_results2 = []
        for i in range(x.shape[-1]):  # self.path_number
            var_x = x[:, :, :, i]
            conv = self.convs2[i](var_x)
            conv = self.act_class(conv)  # [bt, 256, 194]
            conv = self.pool2(conv)       # [bt, 42, 30]
            conv_results2.append(conv)

            # 需要将conv经过一个池化层来减小参数
        combined_conv2 = torch.cat(conv_results2, dim=1)
        combined_conv2 = combined_conv2.view(combined_conv2.size(0), -1)

        # 将所有变量的卷积结果合并
        combined_conv = torch.cat(conv_results, dim=1)  # [4, 320, 9])

        # 展平卷积结果，准备全连接层
        combined_conv = combined_conv.view(combined_conv.size(0), -1)

        # 将两次卷积结果平均
        # [bt, 25*26*162]
        combined_conv = torch.cat((combined_conv, combined_conv2), dim=1)

        if self.feature_layer:  # 如果作为中间特征层
            if self.out_dim >= 4068:
                combined_conv = combined_conv.unsqueeze(-1).unsqueeze(-1)
                out = self.conv1x1(combined_conv)
                out = out.squeeze(-1).squeeze(-1)
                return out
            else:
                return self.fc(combined_conv)

        out = self.fc(combined_conv)  # [bt, 7892]

        # # 应用全连接层
        # out = self.fc(combined_conv)
        # out = self.act_class(out)
        # out = self.class_dropout(out)
        #
        # out = self.fc2(out)
        #
        # out = out.reshape(out.shape[0], 96, 9)


        return out



class TimeSeriesMamba(nn.Module):
    def __init__(self, feature_dim=9):
        super(TimeSeriesMamba, self).__init__()
        self.feature_dim = feature_dim
        self.mamba = None

    def forward(self, x):
        x = x.reshape(x.shape[0], 200, 9)
        x = self.mamba(x)
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # 初始化位置编码矩阵
        self.pos_encoding = torch.zeros(max_len, d_model)

        # 计算每个维度的编码值
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 使用正弦和余弦函数为每个位置和每个维度编码
        self.pos_encoding[:, 0::2] = torch.sin(position * div_term)
        self.pos_encoding[:, 1::2] = torch.cos(position * div_term)

        # 调整位置编码矩阵的形状为 [1, d_model, max_len]
        # 以确保batch_size在第一个维度时能够正确广播
        self.pos_encoding = self.pos_encoding.unsqueeze(0)#.transpose(0, 2)

        self.register_buffer('pos_encoding2', self.pos_encoding)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        device = x.device  # 获取 x 的设备
        self.pos_encoding = self.pos_encoding.to(device)
        # 根据x的seq_len截取相应长度的位置编码
        x = x + self.pos_encoding[:, :, :].requires_grad_(False)
        return x

class TimeSeriesTransformer(nn.Module):
    def __init__(self, nvars=9, patch_num=25, in_features=16, d_model=512, num_encoder_layers=3, num_decoder_layers=3, feature_layer=False):
        super(TimeSeriesTransformer, self).__init__()

        self.nvars = nvars
        # self.pos = PositionalEncoding(d_model=d_model, max_len=patch_num)
        # Positional encoding
        self.W_pos = positional_encoding(pe='sincos', learn_pe=True, q_len=patch_num, d_model=d_model)  # pe = None and learn_pe = False can be used to measure impact of pe

        self.transformer = nn.Transformer(batch_first=True, num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers)
        self.linear_projection = nn.Linear(nvars * in_features, d_model)

        self.embedding = nn.Embedding(patch_num, 512)
        self.act_class = F.gelu
        self.dropout = nn.Dropout(0.2)
        self.class_dropout = nn.Dropout(0.05)

        self.fc = nn.Linear(d_model, 2)

        self.feature_layer = feature_layer

    def forward(self, x): # x: ([200, 9, 16, 25])
        x = x.permute(0, 1, 3, 2)  # [bs x nvars x patch_num x patch_feature]
        trans_results = []

        # 选择当前变量的数据，维度变为 [batch_size,  patch_num, nvars * patch_feature]
        var_x = x.reshape(x.shape[0], x.shape[2], -1)
        device = x.device  # 获取 x 的设备

        # # 将列表中的模型放入cuda中
        # self.linear_projection_list[i].to(device)
        # self.transformer_list[i].to(device)

        # 将patch_len投射到d_model维度上去
        var_x = self.linear_projection(var_x)
        var_x = self.act_class(var_x)
        # 添加位置编码

        # 应用transformer
        temp_res = self.transformer(var_x, var_x)[:, 0, :]  # ([200, 512])

        # 将transformer结果添加到列表中
        trans_results.append(temp_res)
        # 将所有变量的结果合并
        combined_transformer = torch.cat(trans_results, dim=1)  # [4, 320, 9])
        combined_transformer = self.act_class(combined_transformer)
        combined_transformer = self.class_dropout(combined_transformer) # [200, 512]

        # 中间特征[200, 512]
        self.combined_transformer = combined_transformer
        if self.feature_layer:
            return self.combined_transformer

        return self.fc(combined_transformer)
        # ([200, 512])
        # return combined_transformer


# [bt, 9, 32, 25]
class LLMEnDecoder(nn.Module):
    def __init__(self, sensor_dim=9, in_dim=9):
        super(LLMEnDecoder, self).__init__()
        self.act = nn.GELU()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_dim, 32, (9, 7), stride=(1, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(32),
            self.act,
            nn.Conv2d(32, 64, (9, 7), stride=(1, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(64),
            self.act,
            nn.Conv2d(64, 128, (9, 7), stride=(1, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(128),
            self.act,
            nn.Conv2d(128, 200, (8, 7), stride=(1, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(200),
            self.act,
            nn.Conv2d(200, 200, (1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(200),
            self.act,
        )
        self.reencoder = nn.Sequential(
            nn.Conv2d(200, 512, (1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(512),
            self.act,
            nn.Conv2d(512, 512, (1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(512),
            self.act,
            nn.Conv2d(512, 200, (1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(200),
            self.act,
        )

        # self.decoder = nn.Sequential(
        #     nn.ConvTranspose2d(128, 128, (3, 1), stride=(1, 1), padding=(3 // 2, 0), output_padding=(0, 0)),
        #     nn.BatchNorm2d(128),
        #     self.act,
        #     nn.ConvTranspose2d(128, 64, (3, 1), stride=(2, 1), padding=(3 // 2, 0), output_padding=(1, 0)),
        #     nn.BatchNorm2d(64),
        #     self.act,
        #     nn.ConvTranspose2d(64, 32, (3, 1), stride=(2, 1), padding=(3 // 2, 0), output_padding=(1, 0)),
        #     nn.BatchNorm2d(32),
        #     self.act,
        #     nn.ConvTranspose2d(32, sensor_dim, (4, 1), stride=(2, 1), padding=(3 // 2, 0)),
        # )

    def forward(self, x, indenty):
        x = self.encoder(x)
        # print(f'encoder : {x.shape}')
        # x = self.decoder(x)
        x = x.squeeze(-1)
        x = x + indenty
        x = x.unsqueeze(-1)
        x = self.reencoder(x)


        return x


class AE(nn.Module):

    def __init__(self, sensor_num, act):
        super(AE, self).__init__()
        self.act = act
        self.encoder = nn.Sequential(
            nn.Conv2d(sensor_num, 32, (3, 1), stride=(1, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(32),
            self.act,
            nn.Conv2d(32, 64, (3, 1), stride=(2, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(64),
            self.act,
            nn.Conv2d(64, 128, (3, 1), stride=(2, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(128),
            self.act,
            nn.Conv2d(128, 128, (3, 1), stride=(2, 1), padding=(3 // 2, 0)),
            nn.BatchNorm2d(128),
            self.act,
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, (2, 1), stride=(2, 1), padding=(3 // 2, 0), output_padding=(1, 0)),
            nn.BatchNorm2d(128),
            self.act,
            nn.ConvTranspose2d(128, 64, (3, 1), stride=(2, 1), padding=(3 // 2, 0), output_padding=(1, 0)),
            nn.BatchNorm2d(64),
            self.act,
            nn.ConvTranspose2d(64, 32, (3, 1), stride=(2, 1), padding=(3 // 2, 0), output_padding=(1, 0)),
            nn.BatchNorm2d(32),
            self.act,
            nn.ConvTranspose2d(32, sensor_num, (2, 1), stride=(1, 1), padding=(3 // 2, 0)),
        )

    def forward(self, input):
        x = self.encoder(input)
        x = self.decoder(x)
        return x


if __name__ == '__main__':
    # 模型参数示例
    nvars = 9  # 变量数量-维度
    patch_num = 25
    patch_len = 16  # 时间序列片段长度
    num_filters = 32  # 滤波器数量
    kernel_size = 16  # 卷积核大小
    num_classes = 2  # 类别数量

    x = torch.randn((2, 3, 3, 200))
    model = AE(3, nn.GELU())
    y = model(x)
    print(y.shape)

    # model = LLMEnDecoder(sensor_dim=9)
    # x = torch.randn((4, 9, 32, 25))
    # identy = torch.randn((4, 200, 9))
    # y = model(x, identy)
    # print(f'y: {y.shape}')


    # # TimeSeriesCNN实例化模型
    # model = TimeSeriesCNN(nvars, patch_num, patch_len, num_filters, kernel_size, num_classes)
    # x = torch.randn((4, nvars, patch_len, patch_num))
    # print(x.shape)
    # y = model(x)
    # print(f'y.shape: {y.shape}')

    # x = torch.randn((4, nvars, patch_len, patch_num))
    # model = TimeSeriesMamba()
    # y = model(x)

    # ResidualBlock示例使用
    # res_block = ResidualBlock(in_channels=9, out_channels=128, kernel_size=7, padding=3, stride=1)
    # input_tensor = torch.randn(4, 9, 16)  # 假设输入是1个batch，64个通道，32x32的空间维度
    # output_tensor = res_block(input_tensor)
    # print(output_tensor.size())

