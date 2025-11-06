import torch
import torch.nn as nn
from modules.m3dmcnn import M3DM
import torch.nn.functional as F
import os

def init_weight(m):

    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
    elif isinstance(m, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight)


class Discriminator(torch.nn.Module):
    def __init__(self, in_planes, n_layers=1, hidden=None):
        super(Discriminator, self).__init__()

        _hidden = in_planes if hidden is None else hidden
        self.body = torch.nn.Sequential()
        for i in range(n_layers-1):
            _in = in_planes if i == 0 else _hidden
            _hidden = int(_hidden // 1.5) if hidden is None else hidden
            self.body.add_module('block%d'%(i+1),
                                 torch.nn.Sequential(
                                     torch.nn.Linear(_in, _hidden),
                                     torch.nn.BatchNorm1d(_hidden),
                                     torch.nn.LeakyReLU(0.2)
                                 ))
        self.tail = torch.nn.Linear(_hidden, 2, bias=False)
        self.apply(init_weight)

    def forward(self,x):
        x = self.body(x)
        x = self.tail(x)
        return x
class SimpleNet(nn.Module):
    def __init__(self, patch=4, cudaIndex=0, train=True):
        super().__init__()
        self.train = train
        self.cudaIndex = cudaIndex
        self.patch = patch
        # 特征提取器
        self.featureExtractor = M3DM(cudeIndex=self.cudaIndex)
        # 特征适配器
        self.featureAdaptor = nn.Linear(self.patch * 512, self.patch * 512)
        # 分类器
        self.discriminator = Discriminator(self.patch * 512, n_layers=2, hidden=None)

    def forward(self, x, y):
        batchSize = x.shape[0]
        # 提取特征
        lossCon, feature = self.featureExtractor(x,y)
        feature = feature.reshape(batchSize, -1)
        # 将特征映射到特征空间
        feature = self.featureAdaptor(feature)
        sigma = 0.015  # 方差的平方根
        # 在特征上添加噪声
        anomalousFeature = feature + sigma * torch.randn(feature.shape).cuda(self.cudaIndex)
        # 异常检测器进行检测
        scores = self.discriminator(torch.cat([feature, anomalousFeature]))
        trueScores = scores[:batchSize]
        fakeScores = scores[batchSize:]
        return lossCon,trueScores,fakeScores # true_scores,fake_scores

if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    cudaIndex = 1
    x = torch.rand((4, 200, 3)).cuda(cudaIndex)
    model = SimpleNet(cudaIndex=cudaIndex,train=False)

    device = torch.device(f'cuda:{cudaIndex}')
    model.to(device)
    lossCon, trueScores, fakeScores = model(x,x)
    trueLabel = torch.ones((4,), dtype=torch.int64).cuda(cudaIndex)
    print('trueLabel: ', trueLabel)
    fakeLabel = torch.zeros((4,), dtype=torch.int64).cuda(cudaIndex)
    print('fakeLabel: ', fakeLabel)
    print('trueScores: ', trueScores)
    loss1 = F.cross_entropy(trueScores, trueLabel)
    loss2 = F.cross_entropy(fakeScores, trueLabel)
    print(loss1)
    print(loss2)
    target = torch.randint(5, (4,), dtype=torch.int64)
    print(target)
