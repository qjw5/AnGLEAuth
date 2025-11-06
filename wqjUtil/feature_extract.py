import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from modules.PatchTST import configParser
from modules.TCN import TCN
from wqjUtil.agmData import AGMDataset
import logging

def extract(inp, model_pth):
    model = TCN(patch=4, dim=3, device=None, seconds=200, configs=configParser(enc_in=3, seq_len=200, pred_len=96))
    inp = inp.unsqueeze(0)
    model.load_state_dict(torch.load(model_pth, map_location=torch.device('cpu')))
    model.eval()
    with torch.no_grad():
        oup = model(inp)
        return model.feature


# 提取特征
def get_features(model_path, datas, labels, model_type='A'):
    model = TCN(patch=4, dim=3, device=None, seconds=200, configs=configParser(enc_in=3, seq_len=200, pred_len=96))
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    user_features = []
    device = torch.device('cuda:1')
    model.to(device)
    with torch.no_grad():
        for i in range(datas.shape[0]):
            if i % 50 == 0:
                print(i)
            x = datas[i]
            x = x.to(device)
            y = labels[i]
            x = x.unsqueeze(0)
            if model_type=='A':
                x = x[:, :, :3]
            elif model_type == 'G':
                x = x[:, :, 3:6]
            elif model_type == 'M':
                x = x[:, :, 6:]
            else:
                sys.exit(1)

            with torch.no_grad():
                _ = model(x)
            feature = model.feature
            feature = feature.to('cpu')
            user_features.append((feature.reshape(-1), y))

    return user_features


def get_data(data_path, user, data_type='train'):
    if data_type == 'train':
        data_set = AGMDataset(file_path=data_path, user=user, train=True, train_illegal_user=[i for i in range(60, 70)],
                              unseen_users=[], normalize_min_max=False, normalize_mean_std=False)
    elif data_type == 'test':
        data_set = AGMDataset(file_path=data_path, user=user, test=True, train_illegal_user=[],
                   unseen_users=[i for i in range(50, 60)], normalize_min_max=False, normalize_mean_std=False)
    else:
        sys.exit(1)
    return data_set.datas, data_set.labels

if __name__ == '__main__':
    pass
