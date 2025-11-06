import argparse
import logging
import os
import random
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

import globals
from modules.PatchTST import configParser
from modules.TCN import TCN, TCN2  # TCN is imported although not used
from modules.TimeLLM import validate_recon
from wqjUtil.agmData import AGMDataset
from wqjUtil.tools import add_excel_result_log, save_param_log


# Define hyperparameters
parser = argparse.ArgumentParser("Program-related parameters")
parser.add_argument("--CUDA_INDEX", type=int, default=globals.GPU_INDEX, help="Which GPU to use")
parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")  # 1e-3
parser.add_argument("--batch_size", type=int, default=globals.BATCH_SIZE, help="Batch size")  # 28
parser.add_argument("--epochs", type=int, default=globals.EPOCHS, help="Epochs")
parser.add_argument("--normalize_min_max", type=bool, default=True, help="Min-max normalization")
parser.add_argument(
    "--normalize_mean_std", type=bool, default=False, help="Mean-std standardization"
)
parser.add_argument("--lossConRate", type=float, default=0.5, help="Coefficient for lossCon")
parser.add_argument("--patch", type=int, default=4, help="Number of segments for time series split")
parser.add_argument("--user", type=int, default=2, help="Index of the legitimate user")
parser.add_argument("--seconds", type=int, default=globals.seconds)
parser.add_argument("--begin_user", type=int, default=globals.BEGIN_USER, help="User index to start")
parser.add_argument("--end_user", type=int, default=globals.END_USER, help="User index to end")
parser.add_argument("--layers", type=int, default=1, help="Number of Transformer layers in TST")
parser.add_argument(
    "--optimizer_step_size", type=int, default=20, help="Epoch step size for LR scheduler"
)

# Parse arguments
args = parser.parse_args()

# Create a logger instance
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)  # DEBUG/INFO/WARNING/ERROR/CRITICAL
log_name = globals.LOG_FILE_NAME
num_unseen = 10

# File handler
fh = logging.FileHandler(log_name)

# Console handler (defaults to stderr)
ch = logging.StreamHandler()

# Formatter
formatter = logging.Formatter("%(message)s")
fh.setFormatter(formatter)
ch.setFormatter(formatter)

# Attach handlers
logger.addHandler(fh)
logger.addHandler(ch)

logger.info(f"pid: {os.getpid()}, seconds: {args.seconds}")
if os.path.exists("./globals.py"):
    with open("./globals.py", "r", encoding="utf-8") as file:
        content = file.read()
        logger.info(content)
logger.info(globals.REMIND_SELF)


def validate(model: torch.nn.Module, data_loader: Iterable, device: torch.device, status: str = ""):
    with torch.no_grad():
        correct = 0
        total = 0
        y_true = []
        y_pred = []

        for inputs1, labels in data_loader:
            if inputs1.size(0) <= 1:
                continue

            inputs1 = inputs1.to(device)
            labels = labels.to(device)
            prediction = model(inputs1)

            _, predicted = torch.max(prediction.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            y_true += list(labels.cpu().numpy())
            y_pred += list(predicted.cpu().numpy())

        target_names = ["imposter", "user"]
        cla_report = classification_report(y_true, y_pred, target_names=target_names)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        precision = tp / (tp + fp) * 100
        recall = tp / (tp + fn) * 100
        accuracy = (tp + tn) / (tn + fp + fn + tp) * 100
        F_1 = (2 * precision * recall) / (precision + recall)
        far1 = fp / (fp + tn) * 100
        frr1 = fn / (fn + tp) * 100

    return far1, frr1, accuracy, F_1


# Custom loss function
def custom_loss(output, target, legal_flag, illegal_weight: float = 10.0):
    output = output.reshape(output.shape[0], -1)
    target = target.reshape(target.shape[0], -1)

    # Reconstruction error
    reconstruction_loss = nn.functional.mse_loss(output, target, reduction="none")
    reconstruction_loss = torch.mean(reconstruction_loss, dim=1)  # average per sample

    # Compute losses for legal and illegal data separately
    legal_loss = reconstruction_loss * legal_flag

    illegal_flag = 1 - legal_flag
    # 1000000
    illegal_loss = (1 / (reconstruction_loss + 0.000001)) * illegal_flag

    # Combine losses
    total_loss = legal_loss + 0.8 * illegal_loss
    return torch.mean(total_loss)


def train(
    model: torch.nn.Module,
    train_dataloader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
):
    for i, (inputs1, labels1) in enumerate(train_dataloader):
        if inputs1.size(0) <= 1:
            continue

        # Zero gradients
        optimizer.zero_grad()

        labels1 = labels1.to(device)
        inputs1 = inputs1.to(device)

        if model.part == 6 or model.part == 7:
            if model.is_recon:
                loss, y = model(inputs1)
                loss = custom_loss(y, inputs1, labels1)
            else:
                prediction = model(inputs1)
                loss = F.cross_entropy(prediction, labels1)
        elif model.part == 5:
            # Contrastive loss and prediction results
            prediction = model(inputs1)
            # Prediction loss
            loss = F.cross_entropy(prediction, labels1)
            if globals.IS_h_loss:
                loss += model.h_loss
            if globals.IS_MASKING:  # Masking ablation
                loss += model.reconstruction_loss
            if globals.CENTER_LOCAL_LOSS:  # CNN feature ablation
                loss += model.center_local_loss
        else:
            # Contrastive loss and prediction results
            prediction = model(inputs1)
            # Prediction loss
            loss = F.cross_entropy(prediction, labels1)

        loss.backward()
        # Update parameters
        optimizer.step()



if sys.platform == "linux":
    data_path = globals.DATA_PATH
else:
    data_path = r".\A_G_M"


# Define CUDA
device = torch.device(f"cuda:{args.CUDA_INDEX}" if torch.cuda.is_available() else "cpu")
# device = torch.device('cpu')

max_acc_list = []  # Compute the overall average
save_far1_list = []
save_frr1_list = []
save_F_1_list = []

for user in range(args.begin_user, args.end_user):
    # random.seed(user)
    args.user = user

    # model = TimeURL()
    model = TCN2(patch=4, dim=globals.DATA_DIM, device=device, seconds=args.seconds, configs=configParser())
    model_name = "TCN2"
    model.to(device)

    # Load training set
    unseen_users = random.sample(range(0, globals.END_USER), num_unseen)
    while args.user in unseen_users:  # If the current user is in the list, resample 10 users
        unseen_users = random.sample(range(0, globals.END_USER), num_unseen)

    train_illegal_user = [i for i in range(0, globals.END_USER)]
    # The training set imposters are users excluding the test user and the 'user' from the 88 users
    train_illegal_user = list(set(train_illegal_user) - set(unseen_users))
    if args.user in train_illegal_user:
        train_illegal_user.remove(args.user)
    # if model.part == 6 and model.is_recon:
    #     train_illegal_user = []
    train_set = AGMDataset(
        file_path=data_path,
        user=args.user,
        data_dim=globals.DATA_DIM,
        train=True,
        train_illegal_user=train_illegal_user,  # 60, 70
        seconds=args.seconds,
        unseen_users=[],
        normalize_min_max=args.normalize_min_max,
        normalize_mean_std=args.normalize_mean_std,
    )
    train_dataloader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)

    # Load test set
    test_set = AGMDataset(
        file_path=data_path,
        user=args.user,
        data_dim=globals.DATA_DIM,
        test=True,
        train_illegal_user=[],
        train_index_list=train_set.train_index_list,
        seconds=args.seconds,
        unseen_users=unseen_users,
        normalize_min_max=args.normalize_min_max,
        normalize_mean_std=args.normalize_mean_std,
    )
    test_dataloader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    # Define optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=args.optimizer_step_size, gamma=0.1)

    # Track maximum accuracy
    max_acc = 0
    save_far1 = 0
    save_frr1 = 0
    save_F_1 = 0
    # Epoch index at which max accuracy occurs
    max_acc_index = 0

    for epoch in range(args.epochs):
        # logger.info(model.timeURL.print_params())
        start_time = time.time()

        train(model=model, train_dataloader=train_dataloader, optimizer=optimizer, device=device)

        if model.part <= 6 and (not model.is_recon):
            if epoch % 15 == 0:
                validate(model, train_dataloader, device, status="Train: ")
            far1, frr1, accuracy, F_1 = validate(model, test_dataloader, device, status="Test: ")
            if accuracy > max_acc:
                max_acc = accuracy
                max_acc_index = epoch
                save_far1 = far1
                save_frr1 = frr1
                save_F_1 = F_1

        elif (model.part == 6 or model.part == 7) and model.is_recon:
            if epoch % 50 == 0:
                far1, frr1, eer, accuracy, F_1 = validate_recon(train_dataloader, model, device=device)

            far1, frr1, eer, accuracy, F_1 = validate_recon(test_dataloader, model, device=device)
            if accuracy > max_acc:
                max_acc = accuracy

        scheduler.step()
        end_time = time.time()
        execution_time = end_time - start_time

    max_acc_list.append(max_acc)
    save_far1_list.append(save_far1)
    save_frr1_list.append(save_frr1)
    save_F_1_list.append(save_F_1)

    # Save intermediate logs to prevent loss
    add_excel_result_log(globals.EXCEL_LOG_NAME, [user, max_acc, save_far1, save_frr1, save_F_1])

    # Save adaptive parameters
    save_param_log(
        {
            user: [
                model.timeURL.freq_theta.item(),
                model.timeURL.neighbors_theta.item(),
                model.timeURL.drift_theta.item(),
                model.timeURL.reverse_theta.item(),
                model.timeURL.noise_theta.item(),
            ]
        }
    )

max_acc_list = np.array(max_acc_list)
save_far1_list = np.array(save_far1_list)
save_frr1_list = np.array(save_frr1_list)
save_F_1_list = np.array(save_F_1_list)

acc_std = f"{np.std(max_acc_list):5.2f}".replace(" ", "")
far_std = f"{np.std(save_far1_list):5.2f}".replace(" ", "")
frr_std = f"{np.std(save_frr1_list):5.2f}".replace(" ", "")
f1_std = f" {np.std(save_F_1_list):5.2f}".replace(" ", "")


# Build a dict: keys are column names, values are the corresponding arrays
data = {
    "max_acc_list": np.append(max_acc_list, f"{np.mean(max_acc_list):5.2f} ({acc_std})"),
    "save_far1_list": np.append(save_far1_list, f"{np.mean(save_far1_list):5.2f} ({far_std})"),
    "save_frr1_list": np.append(save_frr1_list, f"{np.mean(save_frr1_list):5.2f} ({frr_std})"),
    "save_F_1_list": np.append(save_F_1_list, f"{np.mean(save_F_1_list):5.2f} ({f1_std})"),
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Add an index column starting from 0
df.insert(0, "number", range(len(df)))

# Change the last row's index label to "average"
df.at[len(df) - 1, "number"] = "average"

# Write the DataFrame to an Excel file
df.to_excel(f"{globals.EXCEL_FILE_NAME}", index=False, engine="openpyxl")
