import copy
import torch
import torch.nn as nn
import numpy as np
import os
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, Dataset
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import label_binarize
from sklearn import metrics
from utils.data_utils import read_client_data
from ..trainmodel.models import *
from PIL import Image, ImageFile, UnidentifiedImageError
import struct
import torchvision.transforms as transforms
from flcore.clients.grad_cam_module import GradCAMModule

class ChestXrayDataset(Dataset):
    def __init__(self, image_paths, labels, transform, label_map):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.label_map = label_map

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]

        label = self.label_map[label]

        with Image.open(path) as img:
            img = img.convert('L')
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)

class Client(object):

    def __init__(self, args, id, train_samples, local_labels, label_map, dataset_id, **kwargs):
        self.dataset = args.dataset
        self.device = args.device
        self.id = id
        self.dataset_id = dataset_id
        self.local_labels = local_labels
        self.num_classes = len(local_labels)

        self.train_samples = train_samples
        self.model = LocalModel(copy.deepcopy(args.model), self.num_classes, out_feats=1280).to(args.device)
        self.model._register_block_hooks()
        self.train_data = None
        self.test_data = None
        self.val_data = None
        self.current_round = 0
        self.class_sample_count = None

        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_steps = args.local_steps
        self.label_map = None

        self.has_BatchNorm = False
        for layer in self.model.children():
            if isinstance(layer, nn.BatchNorm2d):
                self.has_BatchNorm = True
                break

        self.sample_rate = self.batch_size / self.train_samples
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])

    def load_train_data(self, batch_size=None, shuffle=True):
        if batch_size is None: batch_size = self.batch_size
        if self.train_data is None:
            train_data, _, self.label_map = read_client_data(self.dataset, self.id, self.dataset_id, data_split='train')
            X_train, y_train = train_data[0], train_data[1]
            self.train_data = ChestXrayDataset(X_train, y_train, self.transform, self.label_map)
        return DataLoader(self.train_data, batch_size=batch_size, shuffle=shuffle, drop_last=True, num_workers=8, pin_memory=True)

    def load_test_data(self, batch_size=None):
        if batch_size is None: batch_size = self.batch_size
        if self.test_data is None:
            test_data, _ = read_client_data(self.dataset, self.id, self.dataset_id, data_split='test')
            X_test, y_test = test_data[0], test_data[1]
            self.test_data = ChestXrayDataset(X_test, y_test, self.transform, self.label_map)
        return DataLoader(self.test_data, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=8, pin_memory=True)

    def load_val_data(self, batch_size=None):
        if batch_size is None: batch_size = self.batch_size
        if self.val_data is None:
            val_data, _ = read_client_data(self.dataset, self.id, self.dataset_id, data_split='val')
            X_val, y_val = val_data[0], val_data[1]
            self.val_data = ChestXrayDataset(X_val, y_val, self.transform, self.label_map)
        return DataLoader(self.val_data, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=8, pin_memory=True)

    def set_parameters(self, model, init=False):
        for new_param, old_param in zip(model.parameters(), self.model.base.parameters()):
            old_param.data = new_param.data.clone()

    def get_eval_model(self, temp_model=None):
        model = self.model_per if hasattr(self, "model_per") else self.model
        return model

    def test_metrics(self, temp_model=None, val=True):
        if val:
            testloaderfull = self.load_val_data()
        else:
            testloaderfull = self.load_test_data()
        model = self.get_eval_model(temp_model)
        model.eval()

        test_correct = 0
        test_num = 0
        test_loss = 0.0
        y_prob = []
        y_true = []

        with torch.no_grad():
            for x, y in testloaderfull:
                x = x.to(self.device)
                y = y.to(self.device)

                if self.args.algorithm=="FedDAP":
                    proto_loss, output = self.model(x,  y, use_proto=True)
                else:
                    output = model(x)

                test_loss += (self.criterion(output, y.long()) * y.shape[0]).item()

                test_correct += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

                y_prob.append(output.detach().cpu().numpy())
                y_true.append(label_binarize(y.detach().cpu().numpy(), classes=np.arange(self.num_classes)))

        y_prob = np.concatenate(y_prob, axis=0)
        y_true = np.concatenate(y_true, axis=0)
        try:
            test_auc = metrics.roc_auc_score(y_true, y_prob, average='micro')
            test_loss /= test_num
        except ValueError:
            test_auc, test_loss = 0.0, 0.0
        test_acc = test_correct / test_num
        return test_acc, test_auc, test_loss, test_num

    def get_layers(self, model):
        conv_layers = []
        layer_index = []
        for i, layer in enumerate(model.layer_list):
            print(i)
            for component in layer.modules():
                if self.is_depthwise_conv(component):
                    conv_layers.append(component)
                    layer_index.append(i)
        return conv_layers, layer_index

    def is_depthwise_conv(self, layer):
        return isinstance(layer, nn.Conv2d) and layer.groups == layer.in_channels

