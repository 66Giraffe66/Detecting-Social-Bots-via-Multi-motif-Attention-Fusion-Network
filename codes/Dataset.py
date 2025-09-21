import os

import torch
from torch.utils.data import Dataset
from untils import sample_mask


class MGTAB(Dataset):
    def __init__(self, root='./Dataset/MGTAB/', device='cpu'):
        self.root = root
        self.device = device

    def load_labels(self):
        print('Loading labels...', end='   ')
        path = self.root + 'labels.pt'
        labels = torch.load(path).to(self.device)
        print('Finished')
        return labels

    def load_features(self):
        print('Loading features...', end='   ')
        path = self.root + 'features.pt'
        features = torch.load(path).to(self.device)
        print('Finished')
        return features

    def Build_Graph(self):
        print('Building graph', end='   ')
        直接加载已存在的边数据
        edge_index = torch.load(self.root + "edge_index.pt").to(self.device)
        edge_type = torch.load(self.root + "edge_type.pt").to(self.device)
        print('Finished')
        return edge_index, edge_type

    def train_val_test_mask(self):
        labels = self.load_features()  加载标签
        sample_number = len(labels)  样本数量是标签的长度
        train_idx = range(int(0.7 * sample_number))
        val_idx = range(int(0.7 * sample_number), int(0.9 * sample_number))
        test_idx = range(int(0.9 * sample_number), int(sample_number))
        train_mask = sample_mask(train_idx, sample_number)
        val_mask = sample_mask(val_idx, sample_number)
        test_mask = sample_mask(test_idx, sample_number)
        return train_mask, val_mask, test_mask

    def load_motif_edge(self):
        print('Processing motif_edge...', end='   ')
        path = self.root + 'motif_edge/'
        files = ['T6.pt', 'T12.pt', 'T14.pt', 'T36.pt', 'T74.pt', 'T78.pt',
                 'T38.pt', 'T46.pt', 'T98.pt', 'T102.pt', 'T108.pt', 'T110.pt', 'T238.pt']
        motifs = []
        for file in files:
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                motifs.append(torch.load(file_path).to(self.device))
            else:
                print(f"Warning: {file} not found in {path}")
        print('Finished')
        return motifs

    def load_motif_weight(self):
        print('Processing motif_edge...', end='   ')
        path = self.root + 'motif_edge_weight/'
        files = ['T6_weight.pt', 'T12_weight.pt', 'T14_weight.pt', 'T36_weight.pt',
                 'T74_weight.pt', 'T78_weight.pt', 'T38_weight.pt', 'T46_weight.pt',
                 'T98_weight.pt', 'T102_weight.pt', 'T108_weight.pt', 'T110_weight.pt', 'T238_weight.pt']
        motif_weights = []
        for file in files:
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                motif_weights.append(torch.load(file_path).to(self.device))
            else:
                print(f"Warning: {file} not found in {path}")
        print('Finished')
        return motif_weights

    def dataloader(self):
        labels = self.load_labels()
        features = self.load_features()
        edge_index, edge_type = self.Build_Graph()
        train_mask, val_mask, test_mask = self.train_val_test_mask()
        motifs = self.load_motif_edge()
        motif_weights = self.load_motif_weight()
        return labels, features, edge_index, edge_type, train_mask, val_mask, test_mask, motifs, motif_weights


class Twibot20(Dataset):
    def __init__(self, root='./Dataset/Twibot20/', device='cpu'):
        self.root = root
        self.device = device

    def load_labels(self):
        print('Loading labels...', end='   ')
        path = self.root + 'labels.pt'
        labels = torch.load(path).to(self.device)
        print('Finished')
        return labels

    def load_features(self):
        print('Loading features...', end='   ')
        path = self.root + 'features.pt'
        features = torch.load(path).to(self.device)
features.to(torch.float32)
        print('Finished')
        return features

    def Build_Graph(self):
        print('Building graph', end='   ')
        直接加载已存在的边数据
        edge_index = torch.load(self.root + "edge_index.pt").to(self.device)
        edge_type = torch.load(self.root + "edge_type.pt").to(self.device)
        print('Finished')
        return edge_index, edge_type

    def train_val_test_mask(self):
        labels = self.load_features()  加载标签
        sample_number = len(labels)  样本数量是标签的长度
        train_idx = range(int(0.7 * sample_number))
        val_idx = range(int(0.7 * sample_number), int(0.9 * sample_number))
        test_idx = range(int(0.9 * sample_number), int(sample_number))
        train_mask = sample_mask(train_idx, sample_number)
        val_mask = sample_mask(val_idx, sample_number)
        test_mask = sample_mask(test_idx, sample_number)
        return train_mask, val_mask, test_mask

    def load_motif_edge(self):
        print('Processing motif_edge...', end='   ')
        path = self.root + 'motif_edge/'
        files = ['T6.pt', 'T12.pt', 'T14.pt', 'T36.pt', 'T74.pt', 'T78.pt',
                 'T38.pt', 'T46.pt', 'T98.pt', 'T102.pt', 'T108.pt', 'T110.pt', 'T238.pt']
        motifs = []
        for file in files:
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                motifs.append(torch.load(file_path).to(self.device))
            else:
                print(f"Warning: {file} not found in {path}")
        print('Finished')
        return motifs

    def load_motif_weight(self):
        print('Processing motif_edge...', end='   ')
        path = self.root + 'motif_edge_weight/'
        files = ['T6_weight.pt', 'T12_weight.pt', 'T14_weight.pt', 'T36_weight.pt',
                 'T74_weight.pt', 'T78_weight.pt', 'T38_weight.pt', 'T46_weight.pt',
                 'T98_weight.pt', 'T102_weight.pt', 'T108_weight.pt', 'T110_weight.pt', 'T238_weight.pt']
        motif_weights = []
        for file in files:
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                motif_weights.append(torch.load(file_path).to(self.device))
            else:
                print(f"Warning: {file} not found in {path}")
        print('Finished')
        return motif_weights

    def dataloader(self):
        labels = self.load_labels()
        features = self.load_features()
        edge_index, edge_type = self.Build_Graph()
        train_mask, val_mask, test_mask = self.train_val_test_mask()
        motifs = self.load_motif_edge()
        motif_weights = self.load_motif_weight()
        return labels, features, edge_index, edge_type, train_mask, val_mask, test_mask, motifs, motif_weights
