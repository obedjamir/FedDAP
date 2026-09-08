import torch
import torch.nn as nn
import numpy as np
import copy
import sys
from flcore.clients.clientbase import Client
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import os
import matplotlib.pyplot as plt
from open_clip import create_model_from_pretrained, get_tokenizer
import cv2
import pickle
from ..trainmodel.models import *

CXR_PROMPT_TEMPLATES = {
    "Atelectasis": "Atelectasis",
    "Consolidation": "Consolidation",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
    "Emphysema": "Emphysema",
    "Nodule": "Nodule",
    "Mass": "Mass",
    "Edema": "Edema",
    "Hernia": "Hernia",
    "Lung Lesion": "Lung Lesion",
    "Cardiomegaly":               "Cardiomegaly",
    "Enlarged Cardiomediastinum": "Enlarged cardiomediastinum",
    "Pleural Effusion":           "Pleural effusion",
    "Effusion":                   "Effusion",
    "Pleural Other":              "Pleural other",
    "Pleural_Thickening":         "Pleural thickening",
    "Fibrosis":                   "Fibrosis",
    "Infiltration":               "Infiltration",
    "Fracture":                   "Fracture",
    "Support Devices":            "Support devices",
}

# ==================================================
# Block-wise Running Statistics (Mean + Intra + Inter)
# ==================================================
class BlockRunningStats:
    def __init__(self, num_blocks, num_classes):
        self.num_blocks = num_blocks
        self.num_classes = num_classes

        self.means = [
            {c: None for c in range(num_classes)}
            for _ in range(num_blocks)
        ]
        self.M2 = [
            {c: 0.0 for c in range(num_classes)}
            for _ in range(num_blocks)
        ]
        self.counts = [
            {c: 0 for c in range(num_classes)}
            for _ in range(num_blocks)
        ]

    @torch.no_grad()
    def update(self, block_features, labels):
        for bidx, feats in block_features.items():
            for c in labels.unique().tolist():
                mask = labels == c
                if mask.sum() == 0:
                    continue

                class_feats = feats[mask]              # (Nc, D)
                batch_mean = class_feats.mean(dim=0)

                if self.means[bidx][c] is None:
                    self.means[bidx][c] = batch_mean.clone()
                    self.counts[bidx][c] = class_feats.size(0)
                    self.M2[bidx][c] = (
                        (class_feats - batch_mean) ** 2
                    ).sum().item()
                else:
                    n_old = self.counts[bidx][c]
                    n_new = class_feats.size(0)
                    n_total = n_old + n_new

                    delta = batch_mean - self.means[bidx][c]
                    self.means[bidx][c] += delta * (n_new / n_total)

                    self.M2[bidx][c] += (
                        ((class_feats - batch_mean) ** 2).sum().item()
                        + delta.pow(2).sum().item() * n_old * n_new / n_total
                    )

                    self.counts[bidx][c] = n_total

    @torch.no_grad()
    def compute_inter_class_variance(self):
        inter_var = []
        for b in range(self.num_blocks):
            centroids = [
                self.means[b][c]
                for c in range(self.num_classes)
                if self.means[b][c] is not None
            ]
            if len(centroids) < 2:
                inter_var.append(0.0)
                continue
            centroids = torch.stack(centroids)
            global_mean = centroids.mean(dim=0)
            var = ((centroids - global_mean) ** 2).sum(dim=1).mean()
            inter_var.append(var.item())
        return inter_var

    @torch.no_grad()
    def compute_intra_class_variance(self):
        intra_var = []
        for b in range(self.num_blocks):
            vars_c = []
            for c in range(self.num_classes):
                if self.counts[b][c] > 1:
                    vars_c.append(self.M2[b][c] / self.counts[b][c])
            intra_var.append(sum(vars_c) / len(vars_c) if len(vars_c) > 0 else 0.0)
        return intra_var


# ==================================================
# Client with Block-wise Training Logic
# ==================================================
class clientFedDAP(Client):
    def __init__(self, args, id, train_samples, local_labels, label_map, dataset_id, **kwargs):
        super().__init__(args, id, train_samples, local_labels, label_map, dataset_id, **kwargs)

        self.args = args
        self.label_map = label_map
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None

        self.tau = getattr(args, "temperature", 1.0)
        self.alpha = getattr(args, "proto_ce_alpha", 0.5)

        self.class_prototypes = self.build_class_prototypes()   # [C, 128]
        self.print_prototype_similarity()
        proto_dim = self.class_prototypes.shape[1]

        self.model = LocalModel(
            copy.deepcopy(args.model),
            self.num_classes,
            self.class_prototypes,
            out_feats=proto_dim,
            tau=self.tau,
        ).to(args.device)

        self.general_block_index = self.model.base.block_count - 1
        self.block_inter_class_variance = None
        self.block_intra_class_variance = None

        self.model_optimizer = torch.optim.SGD(
            [
                {"params": self.model.base.parameters(), "lr": self.learning_rate},
                {"params": self.model.predictor_block.parameters(), "lr": self.learning_rate},
            ],
            momentum=0.9,
        )

        self.predictor_optimizer = torch.optim.SGD(
            self.model.predictor_block.parameters(),
            lr=getattr(args, "plocal_lr", 0.001),
            momentum=0.9,
        )

    # ==================================================
    # BUILD CLASS PROTOTYPES (BioViL-T)  -- (1)
    # ==================================================
    def build_class_prototypes(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "microsoft/BiomedVLP-BioViL-T", trust_remote_code=True,
        )
        text_model = AutoModel.from_pretrained(
            "microsoft/BiomedVLP-BioViL-T", trust_remote_code=True,
        ).to(self.device)
        text_model.eval()

        idx_to_label = {v: k for k, v in self.label_map.items()}
        class_texts = []
        for i in range(len(idx_to_label)):
            label = idx_to_label[i]
            if label in CXR_PROMPT_TEMPLATES:
                class_texts.append(CXR_PROMPT_TEMPLATES[label])
            else:
                class_texts.append(
                    f"Findings consistent with "
                    f"{label.lower().replace('_', ' ')} on chest radiograph."
                )
                print(f"[warn] No template for label '{label}', using fallback.")

        tokens = tokenizer.batch_encode_plus(
            batch_text_or_text_pairs=class_texts,
            add_special_tokens=True,
            padding="longest",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device)

        with torch.no_grad():
            # projected 128-d vision-language embedding
            prototypes = text_model.get_projected_text_embeddings(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        return F.normalize(prototypes, dim=1)  # [C, 128]

    # ==================================================
    # PRINT PROTOTYPE SIMILARITY SCORES
    # ==================================================
    def print_prototype_similarity(self):
        protos = self.class_prototypes                       # [C, d]
        sim_matrix = protos @ protos.T                       # [C, C]

        idx_to_label = {v: k for k, v in self.label_map.items()}
        class_names = [idx_to_label[i] for i in range(len(idx_to_label))]
        name_w = min(max(len(n) for n in class_names), 20)

        print("\n" + "=" * 60)
        print(f"Prototype cosine similarity (client {self.id})")
        print("=" * 60)

        header = " " * (name_w + 2) + "".join(f"{n[:name_w]:>{name_w+2}}" for n in class_names)
        print(header)

        sim_cpu = sim_matrix.detach().cpu().numpy()
        for i, row_name in enumerate(class_names):
            row_str = f"{row_name[:name_w]:<{name_w+2}}"
            for j in range(len(class_names)):
                row_str += f"{sim_cpu[i, j]:>{name_w+2}.3f}"
            print(row_str)

        C = sim_matrix.shape[0]
        off_diag_mask = ~torch.eye(C, dtype=torch.bool, device=sim_matrix.device)
        off_diag = sim_matrix[off_diag_mask]
        print("-" * 60)
        print(f"Off-diagonal similarity -> "
              f"mean: {off_diag.mean().item():.4f} | "
              f"min: {off_diag.min().item():.4f} | "
              f"max: {off_diag.max().item():.4f}")
        print("=" * 60 + "\n")

    def compute_fisher_score(self, inter_var, intra_var, eps=1e-8):
        inter_var = torch.as_tensor(inter_var, dtype=torch.float32)
        intra_var = torch.as_tensor(intra_var, dtype=torch.float32)
        return inter_var / (intra_var + eps)

    # ==================================================
    # TRAIN
    #   adapt=False -> TRAIN phase: backbone + feat_to_text + predictor
    #   adapt=True  -> ADAPT phase: predictor head only (5)
    # ==================================================
    def train(self, adapt=False):
        self.model.train()

        stats = BlockRunningStats(
            num_blocks=self.model.num_blocks,
            num_classes=self.num_classes,
        )

        trainloader = self.load_train_data()

        if adapt:
            self.model.unfreeze_predictor_only()      # (5)
            self.optimizer = self.predictor_optimizer
            max_local_steps = self.args.plocal_steps
            mode_tag = "ADAPT"
        else:
            self.model.unfreeze_all_blocks()
            self.optimizer = self.model_optimizer
            max_local_steps = self.local_steps
            mode_tag = "TRAIN"

        total_correct = 0
        total_samples = 0
        total_loss = 0.0
        epoch_acc = 0.0
        epoch_avg_loss = 0.0

        for epoch in range(max_local_steps):
            epoch_correct = 0
            epoch_samples = 0
            epoch_loss = 0.0

            for batch_idx, (x, y) in enumerate(trainloader):
                x = x.to(self.device)
                y = y.to(self.device)

                self.optimizer.zero_grad()
                self.model.block_features = {}

                loss, logits = self.model(
                    x, y, use_proto=True, alpha=self.alpha
                )

                stats.update(self.model.block_features, y)

                preds = logits.argmax(dim=1)
                batch_correct = (preds == y).sum().item()
                batch_size = y.size(0)

                epoch_correct += batch_correct
                epoch_samples += batch_size
                epoch_loss += loss.item() * batch_size

                loss.backward()
                self.optimizer.step()

            epoch_acc = epoch_correct / max(epoch_samples, 1)
            epoch_avg_loss = epoch_loss / max(epoch_samples, 1)
            print(f"[Client {self.id}][{mode_tag}] Epoch {epoch+1}/{max_local_steps} | "
                  f"loss: {epoch_avg_loss:.4f} | train_acc: {epoch_acc:.4f}")

            total_correct += epoch_correct
            total_samples += epoch_samples
            total_loss += epoch_loss

        final_train_acc = epoch_acc
        overall_train_acc = total_correct / max(total_samples, 1)
        overall_avg_loss = total_loss / max(total_samples, 1)

        print(f"\n[Client {self.id}][{mode_tag}] Final-epoch train accuracy: {final_train_acc:.4f}")
        print(f"[Client {self.id}][{mode_tag}] Overall train accuracy: {overall_train_acc:.4f} | "
              f"Overall avg loss: {overall_avg_loss:.4f}\n")

        # ---- block statistics (kept; used by optional server-side analysis) ----
        self.block_inter_class_variance = stats.compute_inter_class_variance()
        self.block_intra_class_variance = stats.compute_intra_class_variance()
        self.block_fisher_score = self.compute_fisher_score(
            self.block_inter_class_variance,
            self.block_intra_class_variance,
        )

        print("Inter-class variance:", self.block_inter_class_variance)
        print("Intra-class variance:", self.block_intra_class_variance)
        print("Fisher score:", self.block_fisher_score)
