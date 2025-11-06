import os

from torch.utils.data import DataLoader

from layers.Cnn_layers import TimeSeriesCNN, LLMEnDecoder, TimeSeriesTransformer
from wqjUtil.agmData import AGMDataset

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import time
from math import sqrt

import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize
import argparse
import time
transformers.logging.set_verbosity_error()


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x) #[bt, 9, 32],  # [bt, 9, 800]
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride

        if configs.llm_model == 'LLAMA':
            # file_llama_7B_path = ".././huggyllama-llama-7b/"
            file_llama_7B_path = "/home/wqj/studyLiterature/JF-main/huggyllama-llama-7b/"
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = LlamaConfig.from_pretrained(file_llama_7B_path)
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = True
            self.llama_config.output_hidden_states = True
            try:
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    file_llama_7B_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    file_llama_7B_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    file_llama_7B_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    "huggyllama/llama-7b",
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'GPT2':
            # self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2')
            file_gpt2_path = "/home/wqj/studyLiterature/JF-main/openai-community-gpt2/"
            # file_gpt2_path = "./openai-community-gpt2/"
            self.gpt2_config = GPT2Config.from_pretrained(file_gpt2_path)

            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True
            try:
                self.llm_model = GPT2Model.from_pretrained(
                    file_gpt2_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    file_gpt2_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    file_gpt2_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    file_gpt2_path,
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'BERT':
            self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased')

            self.bert_config.num_hidden_layers = configs.llm_layers
            self.bert_config.output_attentions = True
            self.bert_config.output_hidden_states = True
            try:
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.bert_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.bert_config,
                )

            try:
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False
                )
        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        # 是否冻结LLM模型的参数
        for param in self.llm_model.parameters():
            param.requires_grad = False


        if configs.prompt_domain:
            self.description = configs.content
        else:
            self.description = 'The continuous certification data is obtained by the accelerometer gyroscope magnetometer built into the phone.'

        self.dropout = nn.Dropout(configs.dropout)

        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)

        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        # self.reprogramming_layer = ReprogrammingLayer(configs.d_model, configs.n_heads, self.d_ff, self.d_llm)

        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = 32 #self.d_ff * self.patch_nums

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.output_projection = FlattenHead(configs.enc_in, self.head_nf, self.pred_len,
                                                 head_dropout=configs.dropout)
        else:
            raise NotImplementedError

        self.normalize_layers = Normalize(configs.enc_in, affine=False)

        #######   时间序列相关参数   ##########
        self.time_dim = 9
        # CNN做ReprogrammingLayer
        self.cnn_model = TimeSeriesCNN(nvars=self.time_dim, patch_num=25, patch_len=16,
                                       num_filters=128, kernel_size=16, out_dim=configs.llm_dim, feature_layer=True)
        # self.llmEnDecoder = LLMEnDecoder(sensor_dim=9, in_dim=9)
        self.act_class = nn.GELU()
        self.time_transformer = TimeSeriesTransformer(nvars=self.time_dim, in_features=16, d_model=512, num_encoder_layers=1,
                                                      num_decoder_layers=1, feature_layer=True) # 原来num_encoder_layers=3， num_decoder_layers=3

        self.construction = 2
        if self.construction == 2:
            # self.cnn2trans = nn.Linear(self.d_llm * self.time_dim, self.time_dim * 25 * 16)
            self.cnn2trans = nn.Linear(self.d_llm * self.time_dim, 512)
            self.trans2llm = nn.Linear(512, self.d_llm)
            self.cnn2llm = nn.Linear(self.d_llm * self.time_dim, self.d_llm)
            self.transformer = nn.Transformer(batch_first=True, d_model=512, num_encoder_layers=3,
                                              num_decoder_layers=3)
            self.llm2output = nn.Linear(768, 768)


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast2(x_enc,)
            # return dec_out[:, -self.pred_len:, :]
            return dec_out
        return None

    def forecast2(self, x_enc, ):
        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous()
        # patch_embedding
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = enc_out.reshape(B, N, 25, 16).permute(0, 1, 3, 2)
        # cnn 提取特征
        cnn_feature = self.cnn_model(enc_out)  # cnn_feature : [bt, 768*9]
        cnn2llm_feature = self.cnn2llm(cnn_feature)
        # cnn_feature = cnn_feature.reshape(B, -1, self.d_llm)
        # Linear将cnn特征映射至合适大小
        # cnn2trans_feature = self.cnn2trans(cnn_feature)
        # tran_feature = self.transformer(cnn2trans_feature, cnn2trans_feature)
        # cnn2trans_feature = self.act_class(cnn2trans_feature)
        #
        # cnn2trans_feature = cnn2trans_feature.reshape(B, N, 25, 16).permute(0, 1, 3, 2)
        # # ([200, 9, 16, 25])
        # # 由Transformer自注意力
        # tran_feature = self.time_transformer(cnn2trans_feature)  # [bt, 512]
        # trans2llm_feature = self.trans2llm(tran_feature)
        # trans2llm_feature = self.act_class(trans2llm_feature)
        # llama_enc_out只要最后一维是llm_dim就可以
        dec_out = self.llm_model(inputs_embeds=cnn2llm_feature).last_hidden_state
        dec_out = dec_out.reshape(B, -1)
        return self.llm2output(dec_out)


    def forecast(self, x_enc, ):
        indenty = x_enc

        # x_enc = self.normalize_layers(x_enc, 'norm')

        B, T, N = x_enc.size()
        # x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
        '''
        
        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        lags = self.calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        prompt = []
        for b in range(x_enc.shape[0]):
            min_values_str = str(min_values[b].tolist()[0])
            max_values_str = str(max_values[b].tolist()[0])
            median_values_str = str(medians[b].tolist()[0])
            lags_values_str = str(lags[b].tolist())
            prompt_ = (
                f"{lags_values_str}" #self.description   # Dataset description: {lags_values_str}
                # f"Task description:  Determine whether the input sequence is a legitimate user or an illegal user"
                # "Input statistics: "
                f"min value {min_values_str}, "
                f"max value {max_values_str}, "
                f"median value {median_values_str}, "
                # f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                # f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
            )

            prompt.append(prompt_)

        '''
        # x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()
        # 图中的embedder中的tokenization
        # prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        # prompt_embeddings = self.llm_model.get_input_embeddings()(prompt.to(x_enc.device))  # (batch, prompt_token, dim)
        # [1000, llm_dim]
        # source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)
        x_enc = x_enc.permute(0, 2, 1).contiguous()
        # enc_out, n_vars = self.patch_embedding(x_enc.to(torch.bfloat16))  报错：input类型和权重参数类型不一致
        enc_out, n_vars = self.patch_embedding(x_enc)
        
        # 改动reprogramming_layer   <-> ([128, 9, 16, 25]) -> [bt, llm_dim]
        # enc_out=[bt*9, 25, 16]
        # enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        enc_out = enc_out.reshape(B, N, 25, 16).permute(0, 1, 3, 2)
        tran_feature = self.time_transformer(enc_out)
        tran_feature = tran_feature[:, :504].reshape(B, -1, N)
        enc_out = self.cnn_model(enc_out)
        # enc_out.shape [128, 6912]
        cnn_feature = enc_out
        enc_out = enc_out.reshape(B*N, -1, self.d_llm)
        # enc_out=[bt*9, 25, llm_dim] LLama7b:4096; GPT2-small:768;
        #[2304, 34, 768]
        # llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
        llama_enc_out = enc_out
        # llama_enc_out[bt*9, 115, 768]
        enc_out = nn.functional.normalize(enc_out, dim=1)
        dec_out = self.llm_model(inputs_embeds=llama_enc_out[:, -25:, :]).last_hidden_state  # -25 最小填25
        dec_out = dec_out[:, :, :self.d_ff]
        dec_out = torch.reshape(
            dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        # [bt, 9, 32, 25]
        
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:]) #[bt, 9, 200]
        
        dec_out = dec_out.permute(0, 2, 1).contiguous()
        # dec_out = self.llmEnDecoder(dec_out[:, :, :, -self.patch_nums:], indenty)
        # [bt, 200, 9]
        cnn_feature = cnn_feature.reshape(B, -1, N)
        # cnn_feature : [bt, 768, 9]
        # dec_out: [bt, 200, 9]
        # tran_feature: [bt, 56, 9]
        dec_out = torch.cat((cnn_feature, dec_out, tran_feature), dim=1)
        # dec_out = torch.cat((dec_out, ), dim=1)
        dec_out = self.act_class(dec_out)

        # dec_out = self.normalize_layers(dec_out, 'denorm')
        return dec_out
        '''
        self.tokenizer: 0.11638832092285156
        self.llm_model.get_input_embeddings(): 0.00026416778564453125
        self.mapping_layer: 0.00015544891357421875
        self.patch_embedding: 0.00037598609924316406
        self.time_transformer: 0.006388425827026367
        self.cnn_model: 0.00491786003112793
        self.llm_model: 0.001093149185180664
        self.output_projection: 0.00013637542724609375
        '''

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding


def timeLLM_config():
    parser = argparse.ArgumentParser(description='Time-LLM')
    parser.add_argument('--task_name', type=str, required=False, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=False, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=False, default='test', help='model id')
    parser.add_argument('--model_comment', type=str, required=False, default='none',
                        help='prefix when saving test results')
    parser.add_argument('--model', type=str, required=False, default='Autoformer',
                        help='model name, options: [Autoformer, DLinear]')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')
    # forecasting task
    parser.add_argument('--seq_len', type=int, default=200, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=200, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size') # 7
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=16, help='dimension of model') # 16
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=1, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--prompt_domain', type=int, default=0, help='')
    parser.add_argument('--llm_model', type=str, default='GPT2', help='LLM model')  # LLAMA, GPT2, BERT
    parser.add_argument('--llm_dim', type=int, default='768',
                        help='LLM model dimension')  # LLama7b:4096; GPT2-small:768; BERT-base:768

    # optimization
    parser.add_argument('--llm_layers', type=int, default=1)  # 6

    parser.add_argument('--user', type=int, default=0, help='')
    parser.add_argument('--seconds', type=int, default=200, help='')
    parser.add_argument('--normalize_min_max', type=bool, default=False, help='')
    parser.add_argument('--normalize_mean_std', type=bool, default=True, help='均值方差标准化')
    parser.add_argument('--batch_size', type=int, default=4, help='batch_size')
    args = parser.parse_args()

    return args

from sklearn.metrics import roc_curve, confusion_matrix
import numpy as np
def validate_recon(test_dataloader, model, device):

    recon_list = []
    label_list = []
    with torch.no_grad():
        for i, (inputs1, labels1) in enumerate(test_dataloader):
            inputs1 = inputs1.to(device)
            loss, y = model(inputs1)
            distance_temp = inputs1 - y
            distance_temp = distance_temp.to('cpu')
            distance_temp = distance_temp.reshape(distance_temp.shape[0], -1)
            recon = torch.sum(distance_temp ** 2, dim=1, keepdim=True) ** 0.5
            recon = recon.detach().numpy()
            for j in range(recon.shape[0]):
                recon_list.append(recon[j])
            for j in range(labels1.shape[0]):
                label_list.append(labels1[j].item())

    recon_list = np.array(recon_list)
    print(f'{recon_list[0]}, {recon_list[1]}, {recon_list[2]}, {recon_list[3]}, {recon_list[-2]}, {recon_list[-1]}')
    print(f'{label_list[0]}, {label_list[1]}, {label_list[2]}, {label_list[3]}, {label_list[-2]}, {label_list[-1]}')

    label_list = np.array(label_list)

    norm = recon_list - recon_list.min()
    recon_norm = 1 - norm / norm.max()

    fpr, tpr, thresholds = roc_curve(label_list, recon_norm, pos_label=1)

    far = fpr
    frr = 1 - tpr
    minimum = np.min(np.abs(far - frr))
    eer = -1
    thre = None
    for i in range(len(thresholds)):
        if minimum == np.abs(far[i] - frr[i]):
            print(f'选中的阈值: fpr: {fpr[i]}, tpr: {tpr[i]}, thresholds: {thresholds[i]}')
            eer = np.abs(far[i] + frr[i]) / 2
            thre = thresholds[i]
    if eer == -1:
        print("error in counting eer")

    recon_label = np.array(recon_norm)

    for i in range(len(recon_label)):
        if recon_label[i] < thre:
            recon_label[i] = 0
        else:
            recon_label[i] = 1
    tn, fp, fn, tp = confusion_matrix(label_list, recon_label).ravel()

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    F_1 = (2 * precision * recall) / (precision + recall)
    far1 = fp / (fp + tn)
    frr1 = fn / (fn + tp)

    return far1, frr1, eer, accuracy, F_1



import pandas as pd
import torch
import numpy as np
# from model import AE
from sklearn.metrics import roc_curve, confusion_matrix
import torch.nn as nn


def eval(legal_user, imposer, user, positive_num):
    legal_user = torch.tensor(legal_user).type(torch.FloatTensor)
    imposer = torch.tensor(imposer).type(torch.FloatTensor)

    model = Model(timeLLM_config())
    #
    # model.load_state_dict(torch.load(r'./no_mem_model/model_{}.pth'.format(user),
    #                                  map_location=lambda storage, loc: storage.cuda(0)))

    legal_distance = model(legal_user,legal_user,legal_user,legal_user) - legal_user
    imposer_distance = model(imposer,imposer,imposer,imposer) - imposer

    legal_distance = legal_distance.view(legal_distance.shape[0], -1)
    imposer_distance = imposer_distance.view(imposer_distance.shape[0], -1)

    legal_recon = torch.sum(legal_distance ** 2, dim=1, keepdim=True) ** 0.5
    imposer_recon = torch.sum(imposer_distance ** 2, dim=1, keepdim=True) ** 0.5

    recon = np.concatenate([legal_recon.detach().numpy(), imposer_recon.detach().numpy()], axis=0)
    # scale recon error (small recon become large score, big recon become small score)
    norm = recon - recon.min()
    recon_norm = 1 - norm / norm.max()

    label = np.full((positive_num + imposer.shape[0],), 1)
    label[positive_num:] = -1

    fpr, tpr, thresholds = roc_curve(label, recon_norm, pos_label=1)
    far = fpr
    frr = 1 - tpr
    minimum = np.min(np.abs(far - frr))
    eer = -1
    thre = None
    for i in range(len(thresholds)):
        if minimum == np.abs(far[i] - frr[i]):
            eer = np.abs(far[i] + frr[i]) / 2
            thre = thresholds[i]
    if eer == -1:
        print("error in counting eer")

    recon_label = np.array(recon_norm)
    for i in range(len(recon_label)):
        if recon_label[i] < thre:
            recon_label[i] = -1
        else:
            recon_label[i] = 1
    tn, fp, fn, tp = confusion_matrix(label, recon_label).ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    F_1 = (2 * precision * recall) / (precision + recall)
    far1 = fp / (fp + tn)
    frr1 = fn / (fn + tp)
    return far1, frr1, eer, accuracy, F_1



if __name__ == "__main__":

    args = timeLLM_config()
    device = torch.device(f'cuda:3' if torch.cuda.is_available() else 'cpu')
    model = Model(args)
    model = model.to(device)
    # x = torch.rand((4, 200, 9)).to(device)
    # x2 = torch.rand((4, 200, 9)).to(device)
    # y = model(x, x, x, x)
    # y2 = model(x2, x2, x2, x2)

    # print(eval(y, y2, 0, 4)) # far1, frr1, eer, accuracy, F_1

    # 加载测试集
    data_path = r'/home/wqj/A_G_M'
    import random
    # 加载训练集
    unseen_users = random.sample(range(0, 88), 10)
    while args.user in unseen_users:  # 如果user在列表中则重新选择10个用户
        unseen_users = random.sample(range(0, 88), 10)

    train_illegal_user = [i for i in range(0, 88)]
    # 训练集为88个用户移除测试用户和user
    train_illegal_user = list(set(train_illegal_user) - set(unseen_users))
    if args.user in train_illegal_user:
        train_illegal_user.remove(args.user)

    train_set = AGMDataset(file_path=data_path, user=args.user, train=True, train_illegal_user=[],  # 60, 70
                           seconds=args.seconds, unseen_users=[], normalize_min_max=args.normalize_min_max,
                           normalize_mean_std=args.normalize_mean_std)
    train_dataloader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    test_set = AGMDataset(file_path=data_path, user=args.user, test=True, train_illegal_user=[], train_index_list=train_set.train_index_list,
                          seconds=args.seconds, unseen_users=unseen_users, normalize_min_max=args.normalize_min_max, normalize_mean_std=args.normalize_mean_std)
    test_dataloader = DataLoader(test_set, batch_size=args.batch_size, shuffle=True)

    print(validate_recon(test_dataloader, model, device=device))

    print('ok')
