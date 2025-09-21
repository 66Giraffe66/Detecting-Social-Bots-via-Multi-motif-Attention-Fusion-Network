import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, RGCNConv


class MotifAttention(nn.Module):
    def __init__(self, input_dim, motif_count):

        super(MotifAttention, self).__init__()


        self.Wc = nn.Parameter(torch.randn(input_dim))
        self.We = nn.Parameter(torch.randn(input_dim, input_dim))
        self.motif_count = motif_count

    def forward(self, Xs):
        attention_scores = []
        for i in range(self.motif_count):
            X_n = Xs[i]
            e_n = torch.sum(self.Wc * torch.tanh(torch.matmul(X_n, self.We)), dim=-1)
            attention_scores.append(e_n)

        attention_scores = torch.stack(attention_scores, dim=0)
        attention_weights = F.softmax(attention_scores, dim=0)

        mean_attention = torch.mean(attention_weights, axis=1)


        var_attention = torch.var(attention_weights, axis=1)

        print("Mean Attention Weights per Motif:")
        print(mean_attention)
        print("Variance of Attention Weights per Motif:")
        print(var_attention)


        X_inf = torch.zeros_like(Xs[0])
        for i in range(self.motif_count):
            X_inf += attention_weights[i].unsqueeze(1) * Xs[i]

        return X_inf
    

class MotifGCN(nn.Module):
    def __init__(self, in_features, hidden_features, num_motifs, num_relations, dropout):
        super(MotifGCN, self).__init__()
        self.rgc1 = RGCNConv(hidden_features, hidden_features, num_relations)
        self.gc2 = GCNConv(hidden_features, hidden_features)
        self.num_motifs = num_motifs
        self.dropout = dropout
        self.motifattention = MotifAttention(2*hidden_features, num_motifs)
        
        self.linear_relu_tweet=nn.Sequential(
            nn.Linear(768, int(hidden_features*3/4)),
            nn.LeakyReLU()
        )
        self.linear_relu_num_prop=nn.Sequential(
            nn.Linear(10, int(hidden_features/8)),
            nn.LeakyReLU()
        )
        self.linear_relu_cat_prop=nn.Sequential(
            nn.Linear(10, int(hidden_features/8)),
            nn.LeakyReLU()
        )

        self.linear_relu_input = nn.Sequential(
            nn.Linear(hidden_features, hidden_features),
            nn.LeakyReLU()
        )

    def forward(self, edge_index, edge_type, features, motif_edge, motif_edge_weight):
        A = edge_index
        H = features
        H0 = H
        motif_outputs = []
        for motif_idx in range(self.num_motifs):
            A_motif = motif_edge[motif_idx]
            x = H0
            t = self.linear_relu_tweet(features[:, -768:].to(torch.float32))
            n = self.linear_relu_num_prop(features[:, [4,6,7,8,10,11,12,13,14,15]].to(torch.float32))
            b = self.linear_relu_cat_prop(features[:, [1,2,3,5,9,16,17,18,19,20]].to(torch.float32))
            x = torch.cat((t, n, b), dim=1)
            x = self.linear_relu_input(x)

            H2 = self.rgc1(x, A, edge_type)
            H2 = F.dropout(H2, p=self.dropout, training=self.training)

            H4 = self.gc2(H2, A_motif, motif_edge_weight[motif_idx])

            H_out = torch.cat([H2, H4], dim=1)  拼接操作

            motif_outputs.append(H_out)
        return self.motifattention(motif_outputs)

    

    
    
    