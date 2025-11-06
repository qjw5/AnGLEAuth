import torch
import torch.nn as nn
class JF(nn.Module):
    def __init__(self, seq_len=200, f_model=1):
        super().__init__()
        # self.conv1 = nn.Conv1d(f_model, 64, 7)
        self.sequential1 = nn.Sequential(
            nn.Conv2d(f_model, 64, (3, 3), padding=(3//2, 3//2)),
            nn.LeakyReLU(),
            # nn.MaxPool2d(2),
            nn.Dropout(0.45),
        )

        self.sequential2 = nn.Sequential(
            nn.Conv2d(64, 128, (3,3), padding=(1, 1)),
            nn.LeakyReLU(),
            # nn.MaxPool2d(2),
            nn.Dropout(0.45),
        )

        self.sequential3 = nn.Sequential(
            nn.Conv2d(128, 512, (3, 3), padding=(1, 1)),
            nn.LeakyReLU(),
            # nn.MaxPool2d(2),
            nn.Dropout(0.45),
        )

        self.maxPooling = nn.MaxPool2d(kernel_size=2)

        self.globalMaxPooling = nn.MaxPool2d(kernel_size=(7, 3))
        self.fc = nn.Linear(512, 2)


    def forward(self, x):
        batch_size = x.shape[0]
        x = x.reshape(batch_size, 60, 30)
        x = x.unsqueeze(dim=1)
        # print('x.shape: ', x.shape)
        x = x + self.sequential1(x)
        x = self.maxPooling(x) #torch.Size([128, 64, 30, 15])

        # tensor_repeated = tensor.repeat_interleave(repeats, dim=dim)
        x = x.repeat_interleave(2, dim=1) + self.sequential2(x)
        x = self.maxPooling(x)  # torch.Size([128, 128, 15, 7])

        x = x.repeat_interleave(4, dim=1) + self.sequential3(x)
        x = self.maxPooling(x) # torch.Size([128, 512, 7, 3])
        x = self.globalMaxPooling(x)
        features = x.reshape(batch_size, -1)

        x = self.fc(features)

        return x
