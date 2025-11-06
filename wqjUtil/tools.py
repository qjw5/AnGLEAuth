import torch
import math
import torch.nn as nn
import pandas as pd
import os
import json


def save_param_log(new_data, file_path='param_json/data3.json'):
    # 检查文件是否存在
    if not os.path.exists(file_path):
        # 如果文件不存在，创建一个新的 JSON 文件并初始化空字典
        with open(file_path, 'w') as json_file:
            json.dump(new_data, json_file, indent=4)
        print(f"文件 {file_path} 不存在，已创建新文件并写入数据。")
    else:
        # 如果文件存在，读取现有的数据
        with open(file_path, 'r') as json_file:
            existing_data = json.load(json_file)

        # 合并新的数据和原有的数据
        existing_data.update(new_data)

        # 将合并后的字典写回 JSON 文件
        with open(file_path, 'w') as json_file:
            json.dump(existing_data, json_file, indent=4)

        print("文件已更新，新的数据已成功合并并写入！")


def add_excel_result_log(file_path, data):
    # 检查文件是否存在
    if not os.path.exists(file_path):
        # 如果文件不存在，创建一个新的空 Excel 文件并初始化列名
        df = pd.DataFrame(columns=['id', 'max_acc_list', 'save_far1_list', 'save_frr1_list', 'save_F_1_list'])
        df.to_excel(file_path, index=False, engine='openpyxl')
        print(f"文件 {file_path} 不存在，已创建新文件。")

    df = pd.read_excel(file_path, sheet_name = 0)
    # 追加数据的逻辑
    df.loc[len(df)] = [ data[0], data[1], data[2], data[3], data[4] ]  # 追加数据
    df.to_excel(file_path, index=False)
    print("数据已成功追加到Excel文件！")


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = nn.functional.pairwise_distance(output1, output2)
        if output2.shape[0] != 128:
            # print('euclidean_distance: ', euclidean_distance)
            pass
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        return loss_contrastive
def min_max_scale(data):
    '''
    :param data: 训练数据
    :return: 归一化后的data数据
    '''

    min_values, _ = torch.min(data, dim=0)
    max_values, _ = torch.max(data, dim=0)
    #
    min_values = min_values.unsqueeze(0)
    max_values = max_values.unsqueeze(0)
    # 定义最小-最大范围
    min_range = 0.0
    max_range = 1.0
    # 使用 Min-Max 标准化缩放数据
    scaled_data = (data - min_values) / (max_values - min_values) * (max_range - min_range) + min_range
    return scaled_data


def mean_std(data):
    '''
    :param data: 训练数据[samples, 200, 9]
    :return: 归一化后的data数据
    '''
    mean = torch.mean(data, dim=0)
    std = torch.std(data, dim=0)
    mean = mean.unsqueeze(0)
    std = std.unsqueeze(0)
    normalized_data = (data - mean) / (std + 1e-8)
    return normalized_data


def positionalencoding1d(d_model, length):
    """
    :param d_model: dimension of the model
    :param length: length of positions
    :return: length*d_model position matrix
    """
    if d_model % 2 != 0:
        raise ValueError("Cannot use sin/cos positional encoding with "
                         "odd dim (got dim={:d})".format(d_model))
    pe = torch.zeros(length, d_model)
    position = torch.arange(0, length).unsqueeze(1)
    div_term = torch.exp((torch.arange(0, d_model, 2, dtype=torch.float) *
                         -(math.log(10000.0) / d_model)))
    pe[:, 0::2] = torch.sin(position.float() * div_term)
    pe[:, 1::2] = torch.cos(position.float() * div_term)

    return pe.unsqueeze(0)


def positionalencoding2d(d_model, height, width):
    """
    :param d_model: dimension of the model
    :param height: height of the positions
    :param width: width of the positions
    :return: d_model*height*width position matrix
    """
    if d_model % 4 != 0:
        raise ValueError("Cannot use sin/cos positional encoding with "
                         "odd dimension (got dim={:d})".format(d_model))
    pe = torch.zeros(d_model, height, width)
    # Each dimension use half of d_model
    d_model = int(d_model / 2)
    div_term = torch.exp(torch.arange(0., d_model, 2) *
                         -(math.log(10000.0) / d_model))
    pos_w = torch.arange(0., width).unsqueeze(1)
    pos_h = torch.arange(0., height).unsqueeze(1)
    pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)

    return pe