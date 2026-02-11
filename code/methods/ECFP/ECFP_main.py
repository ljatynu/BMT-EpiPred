"""
Main script for training and evaluating the Multi-task model using ECFP features.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import args
from dataset import ECFPDataset, SmilesDataset
from mtask_model import Mtask_model


def log_results(log_path, epoch, metrics, best_metrics, is_full_data_log=False):
    """Helper function to log metrics to a file."""
    with open(log_path, "a") as f:
        if is_full_data_log:
            log_items = [f"epoch: {epoch}"] + [f"{key}: {val}" for key, val in metrics.items()]
            f.write(', '.join(log_items) + '\n')
        else:
            f.write(f"{'*'*20} epoch: {epoch} {'*'*20}\n")
            current_line = "valid set: " + "\t".join([f"{key.upper()} = {val}" for key, val in metrics.items()])
            best_line = "best:      " + "\t".join([f"{key.upper()} = {val}" for key, val in best_metrics.items()])
            f.write(current_line + "\n")
            f.write(best_line + "\n\n")


def log_dataset_stats(log_path, split_idx, task_ids, train_labels, train_weights, valid_stats):
    """Logs detailed dataset statistics for training and validation."""
    train_labels_arr = np.array(train_labels)
    train_weights_arr = np.array(train_weights)

    train_total = int(train_weights_arr.sum())
    train_unique = int(train_labels_arr.shape[0])

    with open(log_path, "a") as f:
        f.write(f"{'='*20} split: {split_idx} dataset stats {'='*20}\n")
        f.write(f"train_unique_smiles: {train_unique}\n")
        f.write(f"train_total_labels: {train_total}\n")
        f.write("train_by_task: task_id\tlabels\tpos\tneg\n")

        for idx, task_id in enumerate(task_ids):
            task_mask = train_weights_arr[:, idx] == 1
            labels = train_labels_arr[task_mask, idx]
            total = int(task_mask.sum())
            pos = int((labels == 1).sum())
            neg = int((labels == 0).sum())
            f.write(f"{task_id}\t{total}\t{pos}\t{neg}\n")

        f.write("valid_by_task: task_id\tsmiles\tpos\tneg\n")
        for task_id, stats in valid_stats.items():
            f.write(f"{task_id}\t{stats['total']}\t{stats['pos']}\t{stats['neg']}\n")
        f.write("\n")


def main(split_idx: int):
    """Main training and evaluation function for a single data split."""
    warnings.filterwarnings("ignore", message="DEPRECATION WARNING: please use MorganGenerator")
    args.split_idx = split_idx

    torch.manual_seed(args.runseed)
    np.random.seed(args.runseed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.runseed)

    train_percent = args.train_percent
    path_head = Path(args.path_head)
    dataset_root = path_head.parent

    param_dir = Path(f"params/{args.dataset}_param/")
    result_dir = Path(f"result/{args.dataset}_res/")
    param_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = param_dir / f"parameter_train_{train_percent}_{split_idx}_best_valid_auc.pkl"
    result_log_path = result_dir / f"{args.dataset}_train_{train_percent}_{split_idx}_valid.txt"
    full_data_log_path = result_dir / f"{args.dataset}_train_{train_percent}_{split_idx}_fulldata.txt"

    penalty_path = dataset_root / f"train_{train_percent}_{split_idx}_penalty.txt"
    with open(penalty_path, "r") as f:
        all_penalties = list(map(float, f.readline().split()))
    if len(all_penalties) >= max(args.task_no) + 1:
        args.penalty_coefficients = [all_penalties[idx] for idx in args.task_no]
    else:
        args.penalty_coefficients = all_penalties

    smiles_to_data = {}
    for task_idx in range(args.num_tasks):
        task_id = args.task_no[task_idx]
        train_file = path_head / str(task_id) / f"train_{train_percent}_{split_idx}.txt"

        with open(train_file, 'r') as f:
            for line in f:
                smiles, label_str = line.split()
                label = int(label_str)

                if smiles not in smiles_to_data:
                    labels = np.zeros(args.num_tasks, dtype=int)
                    weights = np.zeros(args.num_tasks, dtype=int)
                    smiles_to_data[smiles] = [labels, weights]

                smiles_to_data[smiles][0][task_idx] = label
                smiles_to_data[smiles][1][task_idx] = 1

    s_train = list(smiles_to_data.keys())
    l_train = [data[0] for data in smiles_to_data.values()]
    weights = [data[1] for data in smiles_to_data.values()]

    train_loader = DataLoader(
        SmilesDataset(s_train, l_train, weights),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True
    )

    valid_data_list = []
    valid_data_taskID = []
    valid_stats = {}
    for task_id in args.task_no:
        valid_file = path_head / str(task_id) / f"valid_{train_percent}_{split_idx}.txt"
        s_valid, l_valid = [], []
        with open(valid_file, 'r') as f:
            for line in f:
                smiles, label = line.split()
                s_valid.append(smiles)
                l_valid.append(int(label))

        valid_stats[task_id] = {
            'total': len(l_valid),
            'pos': int(np.sum(np.array(l_valid) == 1)),
            'neg': int(np.sum(np.array(l_valid) == 0))
        }

        task_valid_set = ECFPDataset(s_valid, l_valid, task_id)
        valid_data_list.append(DataLoader(task_valid_set, batch_size=args.batch_size_eval))
        valid_data_taskID.append(task_valid_set.get_task_id())

    log_dataset_stats(result_log_path, split_idx, args.task_no, l_train, weights, valid_stats)

    model = Mtask_model(args, s_train).to(device)

    if getattr(args, 'metric_keys', ''):
        metric_keys = [key.strip() for key in args.metric_keys.split(',') if key.strip()]
    else:
        metric_keys = ['acc', 'auc', 'aupr', 'f1', 'ba', 'mcc', 'precision', 'recall']
    best_metrics = {key: 0.0 for key in metric_keys}

    for epoch in range(args.epoch + 1):
        torch.cuda.empty_cache()
        model.train_epoch(train_loader)

        if epoch % 10 == 0:
            eval_results = model.test_for_comp(valid_data_list, valid_data_taskID, metric_keys)
            current_metrics = dict(zip(metric_keys, eval_results))

            if current_metrics['auc'] > best_metrics['auc']:
                best_metrics = current_metrics.copy()
                torch.save(model.state_dict(), model_save_path)

            log_results(result_log_path, epoch, current_metrics, best_metrics)
            log_results(full_data_log_path, epoch, current_metrics, None, is_full_data_log=True)


if __name__ == "__main__":
    for split_idx in [0, 1, 2]:
        print(f"\n===== Starting training for split index: {split_idx} =====\n")
        main(split_idx)
        print(f"\n===== Finished training for split index: {split_idx} =====\n")
