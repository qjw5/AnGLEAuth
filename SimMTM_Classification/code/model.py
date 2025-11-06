import os

from torch import nn
import torch

from SimMTM_Classification.code.config_files.SleepEEG_Configs import Config
from SimMTM_Classification.code.loss import ContrastiveWeight, AggregationRebuild, AutomaticWeightedLoss
import argparse
import torch.nn.functional as F


class TFC(nn.Module):
    def __init__(self, configs, args):
        super(TFC, self).__init__()
        self.training_mode = args.training_mode

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(configs.input_channels, 32, kernel_size=configs.kernel_size,
                      stride=configs.stride, bias=False, padding=(configs.kernel_size // 2)),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(configs.dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(64, configs.final_out_channels, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(configs.final_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

        self.dense = nn.Sequential(
            nn.Linear(configs.CNNoutput_channel * configs.final_out_channels, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

        if self.training_mode == 'pre_train':
            self.awl = AutomaticWeightedLoss(2)
            self.contrastive = ContrastiveWeight(args)
            self.aggregation = AggregationRebuild(args)
            self.head = nn.Linear(1280, 600) #178
            self.mse = torch.nn.MSELoss()

        self.act_class = F.gelu
        self.class_dropout = nn.Dropout(0.05)
        self.head_class = nn.Linear(600, 2)
        self.ba_normal = nn.BatchNorm1d(600)

    def forward(self, x_in_t, pretrain=False):

        x_in_t = x_in_t.permute(0, 2, 1)


        if pretrain:
            x = self.conv_block1(x_in_t)
            x = self.conv_block2(x)
            x = self.conv_block3(x)

            h = x.reshape(x.shape[0], -1)
            z = self.dense(h)

            loss_cl, similarity_matrix, logits, positives_mask = self.contrastive(z)
            rebuild_weight_matrix, agg_x = self.aggregation(similarity_matrix, x)
            pred_x = self.head(agg_x.reshape(agg_x.size(0), -1))
            reconstruction = pred_x

            loss_rb = self.mse(pred_x, x_in_t.reshape(x_in_t.size(0), -1).detach())
            loss = self.awl(loss_cl, loss_rb)

            pred_x = self.ba_normal(pred_x)  # [4, 1, 512]
            pred_x = self.act_class(pred_x)
            pred_x = self.class_dropout(pred_x)
            pred_x = self.head_class(pred_x)

            return loss, loss_cl, loss_rb, reconstruction
        else:
            x = self.conv_block1(x_in_t)
            x = self.conv_block2(x)
            x = self.conv_block3(x)

            h = x.reshape(x.shape[0], -1)
            z = self.dense(h)

            return h, z


class target_classifier(nn.Module):  # Classification head
    def __init__(self, configs):
        super(target_classifier, self).__init__()
        self.logits = nn.Linear(1280, 64)
        self.logits_simple = nn.Linear(64, configs.num_classes_target)

    def forward(self, emb):
        """2-layer MLP"""
        emb_flat = emb.reshape(emb.shape[0], -1)
        emb = torch.sigmoid(self.logits(emb_flat))
        pred = self.logits_simple(emb)
        return pred


def config_parser():
    home_dir = os.getcwd()
    parser = argparse.ArgumentParser('模型参数')

    parser.add_argument('--run_description', default='run1', type=str, help='Experiment Description')
    parser.add_argument('--seed', default=2024, type=int, help='seed value')
    parser.add_argument('--training_mode', default='pre_train', type=str, help='pre_train, fine_tune')
    parser.add_argument('--pretrain_dataset', default='SleepEEG', type=str,
                        help='Dataset of choice: SleepEEG, FD_A, HAR, ECG')
    parser.add_argument('--target_dataset', default='Epilepsy', type=str,
                        help='Dataset of choice: Epilepsy, FD_B, Gesture, EMG')

    parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
    parser.add_argument('--device', default='cuda', type=str, help='cpu or cuda')
    parser.add_argument('--home_path', default=home_dir, type=str, help='Project home directory')
    parser.add_argument('--subset', action='store_true', default=False, help='use the subset of datasets')
    parser.add_argument('--log_epoch', default=5, type=int, help='print loss and metrix')
    parser.add_argument('--draw_similar_matrix', default=10, type=int, help='draw similarity matrix')
    parser.add_argument('--pretrain_lr', default=0.0001, type=float, help='pretrain learning rate')
    parser.add_argument('--lr', default=0.0001, type=float, help='learning rate')
    parser.add_argument('--use_pretrain_epoch_dir', default=None, type=str,
                        help='choose the pretrain checkpoint to finetune')
    parser.add_argument('--pretrain_epoch', default=10, type=int, help='pretrain epochs')
    parser.add_argument('--finetune_epoch', default=300, type=int, help='finetune epochs')

    parser.add_argument('--masking_ratio', default=0.5, type=float, help='masking ratio')
    parser.add_argument('--positive_nums', default=3, type=int, help='positive series numbers')
    parser.add_argument('--lm', default=3, type=int, help='average masked lenght')

    parser.add_argument('--finetune_result_file_name', default="finetune_result.json", type=str,
                        help='finetune result json name')
    parser.add_argument('--temperature', type=float, default=0.2, help='temperature')

    # 分析参数
    args = parser.parse_args()

    return args


if __name__ == '__main__':

    home_dir = os.getcwd()
    parser = argparse.ArgumentParser('模型参数')

    parser.add_argument('--run_description', default='run1', type=str, help='Experiment Description')
    parser.add_argument('--seed', default=2024, type=int, help='seed value')
    parser.add_argument('--training_mode', default='pre_train', type=str, help='pre_train, fine_tune')
    parser.add_argument('--pretrain_dataset', default='SleepEEG', type=str,
                        help='Dataset of choice: SleepEEG, FD_A, HAR, ECG')
    parser.add_argument('--target_dataset', default='Epilepsy', type=str,
                        help='Dataset of choice: Epilepsy, FD_B, Gesture, EMG')

    parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
    parser.add_argument('--device', default='cuda', type=str, help='cpu or cuda')
    parser.add_argument('--home_path', default=home_dir, type=str, help='Project home directory')
    parser.add_argument('--subset', action='store_true', default=False, help='use the subset of datasets')
    parser.add_argument('--log_epoch', default=5, type=int, help='print loss and metrix')
    parser.add_argument('--draw_similar_matrix', default=10, type=int, help='draw similarity matrix')
    parser.add_argument('--pretrain_lr', default=0.0001, type=float, help='pretrain learning rate')
    parser.add_argument('--lr', default=0.0001, type=float, help='learning rate')
    parser.add_argument('--use_pretrain_epoch_dir', default=None, type=str,
                        help='choose the pretrain checkpoint to finetune')
    parser.add_argument('--pretrain_epoch', default=10, type=int, help='pretrain epochs')
    parser.add_argument('--finetune_epoch', default=300, type=int, help='finetune epochs')

    parser.add_argument('--masking_ratio', default=0.5, type=float, help='masking ratio')
    parser.add_argument('--positive_nums', default=3, type=int, help='positive series numbers')
    parser.add_argument('--lm', default=3, type=int, help='average masked lenght')

    parser.add_argument('--finetune_result_file_name', default="finetune_result.json", type=str,
                        help='finetune result json name')
    parser.add_argument('--temperature', type=float, default=0.2, help='temperature')

    # 分析参数
    args = parser.parse_args()
    configs = Config()

    x = torch.randn((4, 200, 3))

    model = TFC(configs, args)

    y = model(x, True)
    cosine_similarities = torch.cosine_similarity(x.reshape(4, -1), y[3], dim=1)
    print(f'cosine_similarities: {cosine_similarities}')
    print(f'y.size: {len(y)}')
    print(y[0].shape)
    print(y[1].shape)

