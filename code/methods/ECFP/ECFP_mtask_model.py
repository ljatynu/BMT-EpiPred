"""
Controller class for the Multi-task ECFP model.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import tqdm
from rdkit import Chem
from sklearn import metrics
from torch.utils.data import DataLoader
from torchmetrics.functional import calibration_error

from model import MT_DNN
from dataset import OODDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_ood_data():
    """Helper function to load and prepare OOD datasets."""
    try:
        davis_path = Path('./dataset/Davis/davis-filter-smiles.txt')
        with open(davis_path, 'r') as f:
            davis_smi = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Warning: Davis dataset not found at {davis_path}. OOD evaluation will be impacted.")
        davis_smi = []

    qm9_val_size = 34000 - len(davis_smi)
    qm9_smi = []
    try:
        from torch_geometric.datasets import QM9
        qm9_path = Path('./dataset/QM9')
        qm9_dataset = QM9(str(qm9_path)).shuffle()
        for qm9_data in tqdm.tqdm(qm9_dataset, desc="Processing QM9 for OOD", leave=False):
            if Chem.MolFromSmiles(qm9_data.smiles):
                qm9_smi.append(qm9_data.smiles)
                if len(qm9_smi) >= qm9_val_size:
                    break
    except (ImportError, FileNotFoundError):
        print("Warning: QM9 dataset not found or torch_geometric not installed. OOD evaluation will be impacted.")

    return davis_smi + qm9_smi


class Mtask_model(nn.Module):
    """Wrapper class for training and evaluating the multi-task model."""
    def __init__(self, args, s_train, NN_heads=False):
        super(Mtask_model, self).__init__()

        self.args = args
        self.NN_heads = NN_heads

        self.mtask_model = MT_DNN(
            in_fdim=args.emb_dim,
            task_ids=args.task_no,
            layer_size=args.layer_size,
            num_tasks=args.num_tasks,
            regularization_weight=1./len(s_train),
            parameterization='diagonal',
            return_ood=True,
            prior_scale=1.0,
            NN_heads=NN_heads
        )

        if not self.NN_heads:
            model_param_group = [
                {'params': self.mtask_model.bond.parameters(), 'weight_decay': args.decay},
                {'params': self.mtask_model.heads.parameters(), 'weight_decay': 0.}
            ]
            self.opt = optim.AdamW(model_param_group, lr=args.lr)
        else:
            self.opt = optim.Adam(self.mtask_model.parameters(), lr=args.lr, weight_decay=args.decay)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, input_features):
        return self.mtask_model(input_features)

    def predict(self, init_feat, return_uncertainty=False):
        task_outputs = self.forward(init_feat)

        tasks_preds = [None] * len(task_outputs)
        tasks_uncertainty = [None] * len(task_outputs)

        if self.NN_heads:
            for i, out in enumerate(task_outputs):
                tasks_preds[i] = self.softmax(out)[:, 1]
        else:
            for i, out in enumerate(task_outputs):
                tasks_preds[i] = out.predictive.probs[:, 1]
                if return_uncertainty:
                    if out.logit_dist is not None and hasattr(out.logit_dist, "var"):
                        tasks_uncertainty[i] = out.logit_dist.var[:, 1]
                    else:
                        tasks_uncertainty[i] = torch.zeros_like(tasks_preds[i])

        return (tasks_preds, tasks_uncertainty) if return_uncertainty else tasks_preds

    def train_epoch(self, multi_task_train_data):
        self.mtask_model.train()

        for _, (batch, weights) in enumerate(tqdm.tqdm(multi_task_train_data, desc=f"{self.args.layer_size}-{self.args.split_idx}")):
            init_features = batch["vec"].to(device)
            y_true = batch['labels'].to(device, dtype=torch.long)
            weights = weights.to(device)

            outputs = self.forward(init_features)

            penalty = torch.DoubleTensor(self.args.penalty_coefficients).to(device)
            penalty = penalty.repeat(y_true.size(0), 1).mul(y_true.to(torch.float))
            penalty = torch.where(penalty == 0, 1.0, penalty)

            if self.NN_heads:
                outputs = torch.stack(outputs).transpose(0, 1)
                criterion = nn.CrossEntropyLoss(reduction='none')

                total_loss = 0
                for i in range(outputs.size(0)):
                    sample_loss = criterion(outputs[i].double(), y_true[i])
                    weighted_loss = (sample_loss * weights[i] * penalty[i]).sum()
                    total_loss += weighted_loss
                total_loss /= outputs.size(0)

            else:
                task_losses = []
                for i, out in enumerate(outputs):
                    loss = out.train_loss_fn(y_true[:, i])
                    weighted_loss = loss * weights[:, i] * penalty[:, i]
                    task_losses.append(weighted_loss)

                total_loss = torch.stack(task_losses).sum()

            self.opt.zero_grad()
            total_loss.backward()
            self.opt.step()

    def _gather_predictions(self, data_list, task_id_list, with_uncertainty=False):
        self.mtask_model.eval()

        all_true = []
        all_scores = []
        all_vars = [] if with_uncertainty else None

        with torch.no_grad():
            for task_idx, test_data in enumerate(data_list):
                task_id = task_id_list[task_idx]

                y_true_task, y_scores_task, y_vars_task = [], [], []

                for batch in tqdm.tqdm(test_data, desc=f"Evaluating Task {task_id}", leave=False):
                    features = batch["vec"].to(device)
                    labels = batch["label"].to(device)

                    if with_uncertainty:
                        preds, uncertainties = self.predict(features, return_uncertainty=True)
                        y_vars_task.append(uncertainties[task_idx])
                    else:
                        preds = self.predict(features, return_uncertainty=False)

                    y_scores_task.append(preds[task_idx])
                    y_true_task.append(labels.view_as(preds[task_idx]))

                all_true.append(torch.cat(y_true_task, dim=0).cpu())
                all_scores.append(torch.cat(y_scores_task, dim=0).cpu())
                if with_uncertainty:
                    all_vars.append(torch.cat(y_vars_task, dim=0).cpu())

        return all_true, all_scores, all_vars

    def eval_ood(self, ind_dataloader, ood_dataloader, task_idx):
        self.mtask_model.eval()

        def get_scores(loader):
            scores = []
            with torch.no_grad():
                for batch in loader:
                    x = batch["vec"].to(device)
                    out = self.mtask_model(x)[task_idx]
                    if self.NN_heads:
                        score = torch.max(F.softmax(out, dim=-1), dim=-1)[0]
                    else:
                        score = out.ood_scores
                    scores.append(score.cpu())
            return torch.cat(scores).numpy()

        ind_scores = get_scores(ind_dataloader)
        ood_scores = get_scores(ood_dataloader)

        labels = np.concatenate([np.ones_like(ind_scores), np.zeros_like(ood_scores)])
        scores = np.concatenate([ind_scores, ood_scores])

        return metrics.roc_auc_score(labels, scores)

    def test_for_comp(self, test_data_list, test_data_taskID, metric_keys=None):
        """Calculate aggregated metrics across tasks with optional selection."""
        if metric_keys is None:
            metric_keys = ['auc', 'acc', 'aupr', 'f1', 'ba', 'ece', 'nll', 'ood_auroc', 'mcc', 'precision', 'recall']

        keys_set = set(metric_keys)
        metrics_out = {}

        need_predictions = any(
            key in keys_set
            for key in ['auc', 'acc', 'aupr', 'f1', 'ba', 'ece', 'nll', 'mcc', 'precision', 'recall']
        )

        if need_predictions:
            y_true_list, y_scores_list, _ = self._gather_predictions(
                test_data_list, test_data_taskID, with_uncertainty=False
            )

            y_true = torch.cat(y_true_list).numpy()
            y_scores = torch.cat(y_scores_list).numpy()

            need_threshold = any(
                key in keys_set
                for key in ['acc', 'f1', 'ba', 'mcc', 'precision', 'recall']
            )
            y_predict = (y_scores > 0.5).astype(int) if need_threshold else None

            if 'auc' in keys_set:
                metrics_out['auc'] = metrics.roc_auc_score(y_true, y_scores)
            if 'acc' in keys_set:
                metrics_out['acc'] = metrics.accuracy_score(y_true, y_predict)
            if 'aupr' in keys_set:
                metrics_out['aupr'] = metrics.average_precision_score(y_true, y_scores)
            if 'f1' in keys_set:
                metrics_out['f1'] = metrics.f1_score(y_true, y_predict)
            if 'ba' in keys_set:
                metrics_out['ba'] = metrics.balanced_accuracy_score(y_true, y_predict)
            if 'mcc' in keys_set:
                metrics_out['mcc'] = metrics.matthews_corrcoef(y_true, y_predict)
            if 'precision' in keys_set:
                metrics_out['precision'] = metrics.precision_score(y_true, y_predict)
            if 'recall' in keys_set:
                metrics_out['recall'] = metrics.recall_score(y_true, y_predict)
            if 'ece' in keys_set:
                metrics_out['ece'] = calibration_error(
                    torch.tensor(y_scores),
                    torch.tensor(y_true),
                    n_bins=15,
                    task='binary'
                ).item()
            if 'nll' in keys_set:
                metrics_out['nll'] = F.binary_cross_entropy(
                    torch.tensor(y_scores),
                    torch.tensor(y_true, dtype=torch.float32)
                ).item()

        if 'ood_auroc' in keys_set:
            ood_smiles = _load_ood_data()
            ood_auroc_scores = []
            for task_idx in range(min(3, len(test_data_list))):
                ood_dataset = OODDataset(ood_smiles)
                ood_dataloader = DataLoader(ood_dataset, batch_size=128)
                auroc = self.eval_ood(test_data_list[task_idx], ood_dataloader, task_idx)
                ood_auroc_scores.append(auroc)

            metrics_out['ood_auroc'] = np.mean(ood_auroc_scores) if ood_auroc_scores else 0.0

        return [metrics_out.get(key, 0.0) for key in metric_keys]
    
        








        

        


        