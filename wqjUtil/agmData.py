import os
import pickle

from torch.utils.data import Dataset
import numpy as np
import torch
import itertools
import random
import wqjUtil.tools as tools


def getData(file_path, user_index, seconds, label, data_dim=9, normalize_min_max=False, normalize_mean_std=False):
    '''
    :param label: 用户的标签 0 or 1
    :param seconds: 多少个数据为一小段
    :param file_path: AGM数据集文件夹路径
    :param user_index: 用户编号
    :return: datas[-1, self.seconds, 9], labels[data.shape[0]]
    :eg: datas, labels = getData('/home/wqj/A_G_M', 0, seconds=200, label=0)
    '''
    data_dim = data_dim
    datas = torch.load(os.path.join(file_path, f'{user_index}.pth')).to(torch.float32)[:, :data_dim]
    datas = data_normalization(datas, normalize_min_max, normalize_mean_std)
    # 保留整数
    count = (datas.shape[0] // seconds) * seconds
    datas = datas[:count].reshape(-1, seconds, data_dim)
    labels = [label for _ in range(datas.shape[0])]

    return datas, labels


def getData2(file_path, user_index, seconds, label, data_dim=9, window_size=800, stride=100,
             normalize_min_max=False, normalize_mean_std=False):
    data_dim = data_dim
    datas = torch.load(os.path.join(file_path, f'{user_index}.pth')).to(torch.float32)[:, :data_dim]

    # 滑动窗口的参数
    window_size = seconds
    stride = stride
    # 初始化存储切片结果的list
    sliced_tensors = []
    # 遍历并切片
    for i in range(0, datas.size(0) - window_size + 1, stride):
        sliced_tensors.append(datas[i:i + window_size])
    # 合并切片
    datas = torch.stack(sliced_tensors, dim=0)
    datas = data_normalization(datas, normalize_min_max, normalize_mean_std)
    labels = [label for _ in range(datas.shape[0])]

    return datas, labels

# 获取非法以用户组成的向量
def get_illegal_user(file_path, illegal_users, amount=1200, seconds=200, is_random=False):
    datas, labels = [], []
    signal_user_amount = amount // len(illegal_users)
    # 将(unseen)非法用户添加至datas和labels中
    for path in illegal_users:
        temp_datas, temp_labels = getData(file_path=file_path, user_index=path, seconds=seconds, label=0,
                                          normalize_min_max=False,
                                          normalize_mean_std=False)  # 非法用户标签是0

        if is_random:  #随机选取illegal用户的数据
            indices = random.sample(range(0, len(temp_datas)), signal_user_amount)
            temp_datas = temp_datas.numpy()
            datas.append(torch.Tensor([temp_datas[i] for i in indices]))
            labels.append(([temp_labels[i] for i in indices]))
        else: #顺序选取illegal用户的数据
            datas.append(temp_datas[0:signal_user_amount])
            labels.append(temp_labels[0:signal_user_amount])

    # 将datas数据合并成tensor
    datas = torch.cat(datas, dim=0)

    # 将label数据整合成一个列表
    labels = list(itertools.chain.from_iterable(labels))
    return datas, labels


# datas, labels = getData('/home/wqj/A_G_M', 0, seconds=200, label=0)
class ContrastiveDataset(Dataset):
    def __init__(self, file_path, user=0, data_dim=9, train=True, test=False, train_illegal_user=[], unseen_users=[], seconds=200, normalize_min_max=False, normalize_mean_std=False):
        '''

        :param file_path: 数据文件路径
        :param user: 用户编号
        :param train: 是否为训练集
        :param test: 是否为测试集
        :param train_illegal_user: 非法用户编号列表
        :param unseen_users: 测试集没见过的用户编号
        :param seconds: 数据划分的长度默认200
        :param normalize_min_max: 正则化的方式
        '''
        self.datas, self.labels = [], []
        user_datas, user_labels = getData(file_path=file_path, user_index=user, seconds=seconds, label=1, data_dim=data_dim,
                                          normalize_min_max=normalize_min_max,
                                          normalize_mean_std=normalize_mean_std)
        # 合法用户在数据库中的总数
        self.user_datas_amount = user_datas.shape[0]

        # 非法用户
        self.illegalDatas, self.illegalLabels = [], []

        user_join_datas_amount = 0
        illegal_user = []
        if train:
            print("训练集构建")
            # 加入数据库的合法用户数量
            user_join_datas_amount = int(self.user_datas_amount * 0.8)
            illegal_user = train_illegal_user
            # 将合法用户的80%信息添加至datas和labels
            self.datas.append(user_datas[:user_join_datas_amount])
            self.labels.append(user_labels[:user_join_datas_amount])

        elif test:
            print('构建测试集')
            user_join_datas_amount = int(self.user_datas_amount * 0.2)
            illegal_user = unseen_users

            # 将合法用户的20%信息添加至datas和labels
            self.datas.append(user_datas[-user_join_datas_amount:])
            self.labels.append(user_labels[-user_join_datas_amount:])

        # 合法 ： 非法 = 1 : 1
        # 每个(unseen)非法用户的数目
        if len(illegal_user) > 0:
            self.illegal_user_amount = int( user_join_datas_amount / (len(illegal_user)) )
        else:
            self.illegal_user_amount = 0

        # 将(unseen)非法用户添加至datas和labels中
        for path in illegal_user:
            if path == user:
                label = 1
            else:
                label = 0
            temp_datas, temp_labels = getData(file_path=file_path, user_index=path, seconds=seconds, label=label, data_dim=data_dim,
                                              normalize_min_max=normalize_min_max,
                                              normalize_mean_std=normalize_mean_std) # 非法用户标签是0
            self.illegalDatas.append(temp_datas[0:self.illegal_user_amount])
            self.illegalLabels.append(temp_labels[0:self.illegal_user_amount])

        # 将datas数据合并成tensor
        self.datas = torch.cat(self.datas, dim=0)
        self.illegalDatas = torch.cat(self.illegalDatas, dim=0)

        # 将label数据整合成一个列表
        self.labels = list(itertools.chain.from_iterable(self.labels))
        self.illegalLabels = list(itertools.chain.from_iterable(self.illegalLabels))

        # 数据的总数
        self.amount = self.datas.shape[0]
        assert self.datas.shape[0] == self.illegalDatas.shape[0], '数据长度必须相等'

        # 打印数据信息
        print(f'对比学习数据库：{self.amount}份')
        if normalize_min_max:
            print('已对数据进行MinMaxScaler归一化')
        elif normalize_mean_std:
            print("已对数据集进行Mean-Std标准化")

    def __getitem__(self, item):
        temp_item = (self.datas[item], self.illegalDatas[item])
        if self.labels[item] == self.illegalLabels[item]:
            label = 0  # 同一个类别
        else:
            label = 1  # 不同一个类别
        return temp_item, label

    def __len__(self):
        return self.amount


class AGMDataset(Dataset):
    '''
    测试集的Dataset
    '''
    def __init__(self, file_path, user=2, data_dim = 9, train=False, test=False, train_illegal_user=[], unseen_users=[],train_index_list=[], illegal_user_rate=1, seconds=200, normalize_min_max=False, normalize_mean_std=False):
        '''

        :param file_path: 数据文件路径
        :param user: 用户编号
        :param train: 是否为训练集
        :param test: 是否为测试集
        :param train_illegal_user: 非法用户编号列表
        :param unseen_users: 测试集没见过的用户编号
        :param seconds: 数据划分的长度默认200
        :param normalize_min_max: 正则化的方式
        '''
        random.seed(user)
        data_dim = data_dim
        self.datas, self.labels = [], []
        if seconds != 200: # 用getData2取数据
            user_datas, user_labels = getData2(file_path=file_path, user_index=user, seconds=seconds, label=1, data_dim=data_dim,
                                               normalize_min_max=normalize_min_max,
                                               normalize_mean_std=normalize_mean_std
                                               )
        else:
            user_datas, user_labels = getData(file_path=file_path, user_index=user, seconds=seconds, label=1, data_dim=data_dim,
                                              normalize_min_max=normalize_min_max, normalize_mean_std=normalize_mean_std
                                              )
        # 合法用户在数据库中的总数
        self.user_datas_amount = user_datas.shape[0]

        user_join_datas_amount = 0
        illegal_user = []
        self.train_index_list = random.sample(range(0, user_datas.shape[0]), int(self.user_datas_amount * 0.8))
        if train:
            print("训练集构建")
            # 加入数据库的合法用户数量
            user_join_datas_amount = int(self.user_datas_amount * 0.8)
            illegal_user = train_illegal_user
            # 将合法用户的80%信息添加至datas和labels
            self.datas.append(user_datas[self.train_index_list])
            self.labels.append(user_labels[:user_join_datas_amount])

        elif test:
            print('构建测试集')
            user_join_datas_amount = int(self.user_datas_amount * 0.2)
            illegal_user = unseen_users
            # 将合法用户的20%信息添加至datas和labels
            test_index_list = list(set(range(user_datas.shape[0])) - set(self.train_index_list))
            self.datas.append(user_datas[test_index_list])
            # 总数的20%可能不是整数 所以用len(test_index_list)
            self.labels.append(user_labels[-(len(test_index_list)):])

        # 合法 ： 非法 = 1 : illegal_user_rate = 0.5
        # 每个(unseen)非法用户的数目
        if len(illegal_user) > 0:
            if train: # 训练集尝试增加负样本数
                self.illegal_user_amount = int( user_join_datas_amount * 1 / (len(illegal_user)) ) # 1.2
            if test:
                self.illegal_user_amount = int((user_join_datas_amount * illegal_user_rate) / (len(illegal_user)))
        else:
            self.illegal_user_amount = 0

        # 将(unseen)非法用户添加至datas和labels中
        for path in illegal_user:
            if seconds != 200:
                temp_datas, temp_labels = getData2(file_path=file_path, user_index=path, seconds=seconds, label=0, data_dim=data_dim,
                                                   normalize_min_max=normalize_min_max,
                                                   normalize_mean_std=normalize_mean_std)  # 非法用户标签是0
            else:
                temp_datas, temp_labels = getData(file_path=file_path, user_index=path, seconds=seconds, label=0, data_dim=data_dim,
                                                  normalize_min_max=normalize_min_max,
                                                  normalize_mean_std=normalize_mean_std
                                                  )  # 非法用户标签是0

            unseen_index_list = random.sample(range(0, temp_datas.shape[0]), self.illegal_user_amount)
            self.datas.append(temp_datas[unseen_index_list])
            self.labels.append(temp_labels[0:self.illegal_user_amount])

        # 将datas数据合并成tensor
        self.datas = torch.cat(self.datas, dim=0)

        # 将label数据整合成一个列表
        self.labels = list(itertools.chain.from_iterable(self.labels))

        # 数据的总数
        self.amount = self.datas.shape[0]



        # 打印数据信息
        print(f'数据集共有数据：{self.amount}份, impostor：{self.illegal_user_amount * len(illegal_user)}个')
        print(f'user数据：{user_join_datas_amount}, 每个imposter数据：{self.illegal_user_amount}')

        if normalize_min_max:
            print('已对数据进行MinMaxScaler归一化')
        elif normalize_mean_std:
            print("已对数据集进行Mean-Std标准化")

    def __getitem__(self, item):
        return self.datas[item], self.labels[item]

    def __len__(self):
        return self.amount


def data_normalization(data, normalize_min_max, normalize_mean_std):
    if normalize_min_max:
        datas = tools.min_max_scale(data)
        # print('已对数据进行MinMaxScaler归一化')
    elif normalize_mean_std:
        datas = tools.mean_std(data)
        # print("已对数据集进行Mean-Std标准化")
    else:
        return data
    return datas


class PickleData(Dataset):
    '''
    测试集的Dataset
    '''
    def __init__(self, path):
        self.datas = []
        with open(path, 'rb') as file:
            self.datas = pickle.load(file)
        self.amount = len(self.datas)

    def __getitem__(self, item):

        if isinstance(self.datas[item][1], int):
            return self.datas[item][0], self.datas[item][1] # int类型没有.item()s

        return self.datas[item][0], self.datas[item][1].item()

    def __len__(self):
        return self.amount


class FeatureData(Dataset):
    def __init__(self, user=2, data_type='train'):
        self.datas = []
        with open(f'./datas/feature_extractor/feature_extractor_{user}_{data_type}.pkl', 'rb') as file:
            # temp_datas.append(pickle.load(file))
            temp_datas = pickle.load(file)
        for i in range(len(temp_datas)):
            self.datas.append((temp_datas[i][0], temp_datas[i][1]))
        self.amount = len(self.datas)

    def __getitem__(self, index):

        return self.datas[index][0], self.datas[index][1]

    def __len__(self):
        return self.amount



if __name__ == '__main__':
    pass