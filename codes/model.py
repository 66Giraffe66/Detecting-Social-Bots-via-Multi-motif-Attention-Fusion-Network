import torch
from torch import nn
from torch_geometric.nn import RGCNConv, FastRGCNConv, GCNConv, GATConv
import torch.nn.functional as F

from layers import MotifGCN


class RGCN(nn.Module):
    def __init__(self, embedding_dimension=16, hidden_dimension=128, out_dim=2, relation_num=2, dropout=0.3):
        super(RGCN, self).__init__()
        self.dropout = dropout
        self.linear_relu_input = nn.Sequential(
            nn.Linear(embedding_dimension, hidden_dimension),
            nn.LeakyReLU()
        )
        self.rgcn1 = RGCNConv(hidden_dimension, hidden_dimension, num_relations=relation_num)
        self.rgcn2 = RGCNConv(hidden_dimension, hidden_dimension, num_relations=relation_num)

        self.linear_relu_output1 = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.LeakyReLU()
        )
        self.linear_output2 = nn.Linear(hidden_dimension, out_dim)

    def forward(self, feature, edge_index, edge_type):
        x = self.linear_relu_input(feature.to(torch.float32))
        x = self.rgcn1(x, edge_index, edge_type)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.rgcn1(x, edge_index, edge_type)
        x = self.linear_output2(x)
        return x


class BotMotifGCN(nn.Module):
    def __init__(self, embedding_dimension=16, hidden_dimension=128, num_motifs=13, out_dim=2, relation_num=2, dropout=0.3):
        super(BotMotifGCN, self).__init__()
        self.dropout = dropout
        self.linear_output2 = nn.Linear(hidden_dimension * 2, out_dim)
        self.motifgcn1 = MotifGCN(embedding_dimension, hidden_dimension, num_motifs, relation_num, dropout)


    def forward(self, edge_index, edge_type, features, motif_edge, motif_edge_weight):
        x = self.motifgcn1(edge_index, edge_type, features, motif_edge, motif_edge_weight)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.linear_output2(x)
        return x










