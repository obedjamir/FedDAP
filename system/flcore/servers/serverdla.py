import sys
import time
from flcore.clients.clientdap import clientFedDAP
from flcore.servers.serverbase import Server
import os
import logging
import torch
import statistics
import numpy as np
from torch import nn
import copy

class FedDAP(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.args = args
        self.message_hp = f"{args.algorithm}, lr:{args.local_learning_rate:.5f}, tmp:{args.temperature}, model:{args.model_name}, num_clients:{args.num_clients}"
        clientObj = clientFedDAP
        self.message_hp_dash = self.message_hp.replace(", ", "-")
        self.hist_result_fn = os.path.join(args.hist_dir, f"{self.actual_dataset}-{self.message_hp_dash}-{args.goal}-{self.times}.h5")

        self.layer_count = args.model.block_count
        self.layer_contribution_weights = [[1 for _ in range(args.num_clients)] for _ in range(self.layer_count)]
        self.recovered=False

        self.set_clients(args, clientObj)

        print(f"\nJoin ratio / total clients:{self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []

    def train(self):
        if self.args.prev_round > 0 and not self.recovered:
            print("Loading Previous Checkpoint...")
            for client in self.clients:
                client.current_round = self.args.prev_round
                state_dict = torch.load(f"FedDAP/{self.args.dataset}-{self.args.model_name}-num_clients:{self.args.num_clients}-{client.id}-{self.args.goal}-{self.times}-ckpt.pth", map_location="cpu")
                client.model.load_state_dict(state_dict)
                client.model.to(self.args.device)

            mean_test_acc, best_mean_test_acc = self.evaluate()
            self.save_results(fn=self.hist_result_fn, reset=False)
            self.recovered = True

        for i in range(self.args.prev_round, self.global_rounds):
            print(f"\n------------- Round number: [{i+1:3d}/{self.global_rounds}]-------------")
            print(f"==> Training for {len(self.clients)} clients...", flush=True)

            if i == 0:
                self.send_models(init=True)

            for client in self.clients:
                client.id = 0:
                    client.current_round = i
                    client.train(adapt=False)

            self.receive_models()
            self.aggregate_parameters()

            self.send_models()
            print("==> Evaluating models...", flush=True)
            mean_test_acc, best_mean_test_acc = self.evaluate()

            for client in self.clients:
                client.train(adapt=True)

            print("==> Evaluating Personalized models...", flush=True)
            # === Capture the returned accuracies ===
            mean_test_acc, best_mean_test_acc = self.evaluate()
            # === End of capture ===

            # === Add model saving and early stopping logic ===
            if mean_test_acc >= self.best_mean_test_acc:
                print(f"New best personalized accuracy: {mean_test_acc * 100:.2f}% (Round {i+1})")
                self.non_improve_rounds = 0

                for client in self.clients:
                    torch.save(client.model.state_dict(), f"FedDAP/{self.args.dataset}-{self.args.model_name}-num_clients:{self.args.num_clients}-{client.id}-{self.args.goal}-{self.times}.pth")
            elif i >= 9:
                self.non_improve_rounds += 1
                print(f"No improvement in personalized accuracy for {self.non_improve_rounds} consecutive round(s).", flush=True)
                if self.non_improve_rounds >= self.patience:
                    print("Early stopping triggered due to no improvement.", flush=True)
                    break
            else:
                self.non_improve_rounds += 1

            for client in self.clients:
                torch.save(client.model.state_dict(), f"FedDAP/{self.args.dataset}-{self.args.model_name}-num_clients:{self.args.num_clients}-{client.id}-{self.args.goal}-{self.times}-ckpt.pth")

            # === End of added logic ===

        print("==> Evaluating Personalized model Accuracy...", flush=True)
        for client in self.clients:
            client.model.load_state_dict(torch.load(f"FedDAP/{self.args.dataset}-{self.args.model_name}-num_clients:{self.args.num_clients}-{client.id}-{self.args.goal}-{self.times}.pth"))
        self.evaluate(val=False)

        self.save_results(fn=self.hist_result_fn)


    def weighted_state_dict_sum(self, state_dicts, weights):
        agg = {}
        w_cache = None

        for key in state_dicts[0].keys():
            ref = state_dicts[0][key]

            if torch.is_tensor(ref) and ref.is_floating_point():
                if w_cache is None or w_cache.device != ref.device or w_cache.dtype != ref.dtype:
                    w_cache = weights.to(device=ref.device, dtype=ref.dtype)

                agg[key] = sum(
                    w_cache[k] * state_dicts[k][key]
                    for k in range(len(state_dicts))
                )
            else:
                agg[key] = ref.clone()

        return agg

    
    def receive_models(self):
        self.uploaded_models = []
        self.uploaded_ids = []
        self.client_samples = []
        self.client_classes = []
        self.client_inter_vars = []
        self.client_intra_vars = []

        for client in self.clients:
            self.uploaded_models.append(client.model.base)
            self.uploaded_ids.append(client.id)
            self.client_samples.append(client.train_samples)
            self.client_classes.append(client.num_classes)
            self.client_inter_vars.append(client.block_inter_class_variance)
            self.client_intra_vars.append(client.block_intra_class_variance)

        self.client_samples = torch.tensor(self.client_samples, dtype=torch.float32)
        self.client_classes = torch.tensor(self.client_classes, dtype=torch.float32)


    def aggregate_parameters(self):
        print("Layer-Wise Aggregation...")
        eps = 1e-8
        K = len(self.uploaded_models)
        B = self.global_model.block_count

        n_hat = self.client_samples / (self.client_samples.sum() + eps)
        C_hat = self.client_classes / (self.client_classes.sum() + eps)

        fisher = self.compute_client_fisher()
        mean_fisher = fisher.mean(dim=0)
        gate = self.fisher_gate(mean_fisher)

        for b in range(B):
            g_b = gate[b]
            w = (1.0 - g_b) * n_hat + g_b * C_hat

            self.debug_print_block_weights(b, w, g_b, mean_fisher[b])

            block_states = [
                self.uploaded_models[k].block_list[b].state_dict()
                for k in range(K)
            ]
            agg_block = self.weighted_state_dict_sum(block_states, w)
            self.global_model.block_list[b].load_state_dict(agg_block)

        self.last_fisher = fisher.detach().cpu()
        self.last_mean_fisher = mean_fisher.detach().cpu()
        self.last_gate = gate.detach().cpu()

    def compute_client_fisher(self, eps=1e-8):
        K = len(self.client_inter_vars)
        B = len(self.client_inter_vars[0])
        fisher = torch.zeros(K, B)

        for k in range(K):
            for b in range(B):
                fisher[k, b] = (
                    self.client_inter_vars[k][b]
                    / (self.client_intra_vars[k][b] + eps)
                )

        return fisher


    def fisher_gate(self, fisher):
        return fisher / (0.1 + fisher)


    def debug_print_block_weights(self, block_id, weights, gate, mean_fisher):
        print(
            f"\n=== Block {block_id} | "
            f"Mean Fisher = {mean_fisher.item():.4f} | "
            f"Gate = {gate.item():.4f} ==="
        )

        for k, client in enumerate(self.clients):
            print(
                f"Client {client.id}: "
                f"weight = {weights[k].item():.4f}, "
                f"samples = {client.train_samples}, "
                f"classes = {client.num_classes}"
            )


    def aggregate_parameters(self):
        print("Using Updated Aggregation...")

        eps = 1e-8
        K = len(self.uploaded_models)
        B = self.global_model.block_count

        n_hat = self.client_samples / (self.client_samples.sum() + eps)
        C_hat = self.client_classes / (self.client_classes.sum() + eps)

        fisher = self.compute_client_fisher()
        mean_fisher = fisher.mean(dim=0)
        gate = self.fisher_gate(mean_fisher)

        for b in range(B):
            g_b = gate[b]
            w = (1.0 - g_b) * n_hat + g_b * C_hat

            self.debug_print_block_weights(
                b, w, g_b, mean_fisher[b]
            )

            block_states = [
                self.uploaded_models[k].block_list[b].state_dict()
                for k in range(K)
            ]

            agg_block = self.weighted_state_dict_sum(block_states, w)
            self.global_model.block_list[b].load_state_dict(agg_block)

        self.last_fisher = fisher.detach().cpu()
        self.last_mean_fisher = mean_fisher.detach().cpu()
        self.last_gate = gate.detach().cpu()
