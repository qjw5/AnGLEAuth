import numpy as np
import pandas as pd
import torch
import torch.nn as nn
# from chronos import ChronosPipeline


class ChronosNet(nn.Module):
    def __init__(self):
        super(ChronosNet, self).__init__()
        # self.pipeline = ChronosPipeline.from_pretrained("./model/chronos-t5-small",device_map="cuda", torch_dtype=torch.float,)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=512, nhead=8, batch_first=True),num_layers=1)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            d_model=512, nhead=8, batch_first=True),num_layers=6)
        self.fc = nn.Linear(512, 2)

    def forward(self, x):
        # x  must be either a 1D tensor, a list of 1D tensors,
        # or a left-padded 2D tensor with batch as the first dimension
        x = self.encoder(x)
        x = self.decoder(x, x)
        # [4, 201, 512]
        x = self.fc(x[:, 0, :])
        return x


if __name__ == '__main__':
    model = ChronosNet()
    x = torch.randn((4,200,9))
    y = model(x)
    print(f'y.shape: {y.shape}')
