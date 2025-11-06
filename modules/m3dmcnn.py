import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from layers.RevIN import RevIN
from wqjUtil.agmData import ContrastiveDataset, AGMDataset
from wqjUtil.tools import ContrastiveLoss


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class FeatureFusionBlock(nn.Module):
    def __init__(self, xyz_dim, rgb_dim, mlp_ratio=4., cudeIndex=0):
        super().__init__()

        self.cudaIndex = cudeIndex
        self.xyz_dim = xyz_dim
        self.rgb_dim = rgb_dim

        self.xyz_norm = nn.LayerNorm(xyz_dim)
        self.xyz_mlp = Mlp(in_features=xyz_dim, hidden_features=int(xyz_dim * mlp_ratio), act_layer=nn.GELU, drop=0.)

        self.rgb_norm = nn.LayerNorm(rgb_dim)
        self.rgb_mlp = Mlp(in_features=rgb_dim, hidden_features=int(rgb_dim * mlp_ratio), act_layer=nn.GELU, drop=0.)

        self.rgb_head = nn.Linear(rgb_dim, 256)
        self.xyz_head = nn.Linear(xyz_dim, 256)

        self.T = 1

    def feature_fusion(self, xyz_feature, rgb_feature):

        xyz_feature = self.xyz_mlp(self.xyz_norm(xyz_feature))
        rgb_feature = self.rgb_mlp(self.rgb_norm(rgb_feature))
        feature = torch.cat([xyz_feature, rgb_feature], dim=2)

        return feature

    def contrastive_loss(self, q, k):
        # normalize
        q = nn.functional.normalize(q, dim=1)
        k = nn.functional.normalize(k, dim=1)
        # gather all targets
        # Einstein sum is more intuitive
        logits = torch.einsum('nc,mc->nm', [q, k]) / self.T
        N = logits.shape[0]  # batch size per GPU
        labels = (torch.arange(N, dtype=torch.long)).cuda(self.cudaIndex)
        return nn.CrossEntropyLoss()(logits, labels) * (2 * self.T)

    def reparameterize(self, mu, logvar):
        """
        Will a single z be enough ti compute the expectation
        for the loss??
        :param mu: (Tensor) Mean of the latent Gaussian
        :param logvar: (Tensor) Standard deviation of the latent Gaussian
        :return:
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, xyz_feature, rgb_feature):  # xyz_feature 加速度, rgb_feature 陀螺仪
        feature = self.feature_fusion(xyz_feature, rgb_feature)

        feature_xyz = feature[:, :, :self.xyz_dim]
        feature_rgb = feature[:, :, self.xyz_dim:]

        q = self.rgb_head(feature_rgb.view(-1, feature_rgb.shape[2]))
        k = self.xyz_head(feature_xyz.view(-1, feature_xyz.shape[2]))

        xyz_feature = xyz_feature.view(-1, xyz_feature.shape[2])
        rgb_feature = rgb_feature.view(-1, rgb_feature.shape[2])

        patch_no_zeros_indices = torch.nonzero(torch.all(xyz_feature != 0, dim=1))


        loss = self.contrastive_loss(q[patch_no_zeros_indices, :].squeeze(), k[patch_no_zeros_indices, :].squeeze())

        return loss, feature_xyz + 0.5*feature_rgb  # 0.5：陀螺仪特征给个系数效果更好



class M3DM(nn.Module):
    '''
    单个传感器的特征提取器
    '''
    def __init__(self, sliceLength=200, patch=4, cudeIndex=0):
        super().__init__()
        # 一次验证数据长度
        self.sliceLength = sliceLength
        # 切成几片
        self.patch = patch

        # cuda
        self.device = torch.device(f'cuda:{cudeIndex}' if torch.cuda.is_available() else 'cpu')

        # 位置嵌入
        self.embedding = nn.Embedding(patch, 128)

        assert self.sliceLength % self.patch == 0, "slice length 必须是 patch 的整数倍"
        # 切片后每个片上的数据多少
        self.initChannel = 3 * self.sliceLength // self.patch # 3表示有x，y，z三个轴上的数据
        # 用卷积将数据升维
        self.convto128 = nn.Conv2d(self.initChannel, 128, kernel_size=(1,1), stride=(1, 1))
        self.convto256 = nn.Conv2d(128, 256, kernel_size=(1,1), stride=(1,1))
        self.convto512 = nn.Conv2d(256, 512, kernel_size=(1, 1), stride=(1, 1))

        # 加速度提取特征 [self.patch, 512]
        self.accelerometer128 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=128, nhead=8, batch_first=True), num_layers=1)
        self.accelerometer256 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=256, nhead=8, batch_first=True), num_layers=1)
        self.accelerometer512 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True), num_layers=1)
        # 陀螺仪提取特征
        self.gyroscope128 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=128, nhead=8, batch_first=True), num_layers=1)
        self.gyroscope256 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=256, nhead=8, batch_first=True), num_layers=1)
        self.gyroscope512 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True), num_layers=1)

        # 解码器
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model=512, nhead=8, batch_first=True), num_layers=6)
        # 特征融合
        self.featureFusionBlock = FeatureFusionBlock(xyz_dim=512, rgb_dim=512, mlp_ratio=4, cudeIndex=cudeIndex)
        # 将融合的特征送入分类层
        self.fc = nn.Linear(512, 2) # 2:两个模态，512特征的维度

    def changeDimensions(self, x, conv:nn.Conv2d):
        x = x.permute(0, 2, 1)
        x = torch.unsqueeze(x, -1)
        x = conv(x)
        x = torch.squeeze(x, -1)
        x = x.permute(0,2,1)
        return x


    def forward(self, x, y):
        batch_size = x.shape[0] # [128, 200, 3]

        positionalEncoding = self.embedding(torch.LongTensor([[0,1,2,3]]).to(self.device))
        positionalEncoding = positionalEncoding.repeat([batch_size, 1, 1])
        positionalEncoding = positionalEncoding.to(self.device)

        x = x.reshape(batch_size, self.patch, self.initChannel)
        x = self.changeDimensions(x, self.convto128)
        # 加入位置编码
        x = x + positionalEncoding
        
        y = y.reshape(batch_size, self.patch, self.initChannel)
        y = self.changeDimensions(y, self.convto128)
        # 加入位置编码
        y = y + positionalEncoding

        print(f'y.shape: {y.shape}')

        # encoder编码1次
        xAccelerometer128 = self.accelerometer128(x) # [batch_size, patch, 128]
        yGyroscope128 = self.gyroscope128(y)

        # encoder编码第2次
        xAccelerometer256 = self.changeDimensions(xAccelerometer128, self.convto256)
        xAccelerometer256 = self.accelerometer256(xAccelerometer256)
        # encoder编码第3次
        xAccelerometer512 = self.changeDimensions(xAccelerometer256, self.convto512)
        xAccelerometer512 = self.accelerometer512(xAccelerometer512)

        # encoder编码第2次
        yGyroscope256 = self.changeDimensions(yGyroscope128, self.convto256)
        yGyroscope256 = self.gyroscope256(yGyroscope256)
        # encoder编码第3次
        yGyroscope512 = self.changeDimensions(yGyroscope256, self.convto512)
        yGyroscope512 = self.gyroscope512(yGyroscope512)

        # 解码器
        xAccelerometer = self.decoder(xAccelerometer512, xAccelerometer512)
        yGyroscope = self.decoder(yGyroscope512, yGyroscope512)

        # xAccelerometer = self.decoder(yGyroscope, xAccelerometer)
        # yGyroscope = self.decoder(xAccelerometer, yGyroscope)

        lossCon, features = self.featureFusionBlock(xAccelerometer, yGyroscope) # features.shape: [128, 4, 512])
        features = features[:, 0, :].reshape(batch_size, -1)
        prediction = self.fc(features)

        return lossCon, prediction,features


class ContrastiveM3(nn.Module):
    def __init__(self, sliceLength=200, patch=4, cudeIndex=0):
        super().__init__()
        self.m3 = M3DM(sliceLength=sliceLength, patch=patch, cudeIndex=cudeIndex)


    def forward(self, x):
        lossCon, prediction, featureX = self.m3(x[:, :, :3], x[:, :, 3:6])

        return lossCon, prediction



if __name__ == '__main__':

    if sys.platform == 'linux':
        data_path = r'/home/wqj/A_G_M'
        print('In linux')
    else:
        data_path = r'E:\All Files\eDesktop\A_G_M'
        print('In win')

    # 加载数据集
    train_setContrastive = ContrastiveDataset(file_path=data_path, train_illegal_user=[1, 2, 3, 0], user=0,
                                              normalize_min_max=True, normalize_mean_std=False)
    train_dataloaderContrastive = DataLoader(train_setContrastive, batch_size=16, shuffle=True)

    train_set2 = AGMDataset(file_path=data_path, user=0, train=True, train_illegal_user=[],
                            unseen_users=[4, 5, 6], normalize_min_max=True, normalize_mean_std=False)
    train_dataloader2 = DataLoader(train_set2, batch_size=16, shuffle=True)
    device = torch.device('cuda:0')

    model = ContrastiveM3()
    model.to(device)
    x = torch.randn((4,200,9))
    x = x.to(device)
    label = torch.tensor([1,1,1,1])
    lossCon, prediction= model(x)


