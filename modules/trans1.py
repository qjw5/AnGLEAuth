import torch
import torch.nn as nn


class TranT1(nn.Module):
    def __init__(self, seq_len=200):
        super().__init__()

        self.trans = nn.Transformer(batch_first=True)
        self.fc = nn.Linear(512, 2)

    def forward(self, src, tat):
        batch_size = src.shape[0]
        x = self.trans(src, tat)
        print(f'x.shape: {x.shape}')
        x = x[:,0,:].reshape(batch_size,-1)
        x = self.fc(x)

        return x

model = TranT1()
src = torch.rand((10, 200, 512)) # the feature number of src and tgt must be equal to d_model
tgt = torch.rand((10, 200, 512))
res = model(src, tgt)
print(res.shape)

