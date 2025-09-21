import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
'max_split_size_mb:1024'

import time
import numpy as np
from sklearn.utils import shuffle
from model import RGCN, BotMotifGCN
from Dataset import MGTAB,Twibot20
import torch
from torch import nn
from untils import init_weights, sample_mask
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score
import warnings
warnings.filterwarnings('ignore')
torch.cuda.empty_cache()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
random_seed = [0, 1, 2, 3, 4]

def main(seed):
    dataset = Twibot20(device=device)
    labels, features, edge_index, edge_type, train_mask, val_mask, test_mask, motifs, motif_weights = dataset.dataloader()
    sample_number = len(labels)
    shuffled_idx = shuffle(np.array(range(sample_number)), random_state=seed)
    train_idx = shuffled_idx[:int(0.7 * sample_number)]
    val_idx = shuffled_idx[int(0.7 * sample_number):int(0.9 * sample_number)]
    test_idx = shuffled_idx[int(0.9 * sample_number):]
    train_mask = sample_mask(train_idx, sample_number)
    val_mask = sample_mask(val_idx, sample_number)
    test_mask = sample_mask(test_idx, sample_number)

    embedding_size, hidden_dimension, out_dim, dropout = features.shape[1], 256, 2, 0.5
    lr, weight_decay, epochs = 1e-3, 3e-5, 100
    num_motifs = 13
len([0,1,2,3,4,5,6])
    relation_num = len([0,1])
    index_select_list = (edge_type == 100)
    relation_dict = {
        0: 'followers',
        1: 'friends',
        2: 'mention',
        3: 'reply',
        4: 'quoted',
        5: 'url',
        6: 'hashtag'
    }
    print('relation used:', end=' ')
    for features_index in [0,1]:
        index_select_list = index_select_list + (features_index == edge_type)
        print('{}'.format(relation_dict[features_index]), end='  ')
    print('\n')
    edge_index = edge_index[:, index_select_list]
    edge_type = edge_type[index_select_list]

    model = BotMotifGCN(embedding_size, hidden_dimension, num_motifs, out_dim, relation_num, dropout).to(device)

    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=lr, weight_decay=weight_decay)


    def train(epoch):
        model.train()
        output = model(edge_index, edge_type, features, motifs, motif_weights)
        output = output[:sample_number]
        loss_train = loss(output[train_mask], labels[train_mask])
        out = output.max(1)[1].to('cpu').detach().numpy()
        label = labels.to('cpu').detach().numpy()
        acc_train = accuracy_score(out[train_mask], label[train_mask])
        acc_val = accuracy_score(out[val_mask], label[val_mask])
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()
        print('Epoch: {:04d}'.format(epoch + 1),
              'loss_train: {:.4f}'.format(loss_train.item()),
              'acc_train: {:.4f}'.format(acc_train),
              'acc_val: {:.4f}'.format(acc_val), )
        return acc_val

    def test():
        model.eval()
        output = model(edge_index, edge_type, features, motifs, motif_weights)
        output = output[:sample_number]
        loss_test = loss(output[test_mask], labels[test_mask])
        out = output.max(1)[1].to('cpu').detach().numpy()
        label = labels.to('cpu').detach().numpy()
        acc_test = accuracy_score(out[test_mask], label[test_mask])
        f1 = f1_score(out[test_mask], label[test_mask], average='macro')
        precision = precision_score(out[test_mask], label[test_mask], average='macro')
        recall = recall_score(out[test_mask], label[test_mask], average='macro')
        return acc_test, loss_test, f1, precision, recall

    model.apply(init_weights)

    max_val_acc = 0
    for epoch in range(epochs):
        acc_val = train(epoch)
        acc_test, loss_test, f1, precision, recall = test()
        if acc_val > max_val_acc:
            max_val_acc = acc_val
            max_acc = acc_test
            max_epoch = epoch + 1
            max_f1 = f1
            max_precision = precision
            max_recall = recall

    print("Test set results:",
          "epoch= {:}".format(max_epoch),
          "test_accuracy= {:.4f}".format(max_acc),
          "precision= {:.4f}".format(max_precision),
          "recall= {:.4f}".format(max_recall),
          "f1_score= {:.4f}".format(max_f1)
          )

    return max_acc, max_precision, max_recall, max_f1

if __name__ == "__main__":

    t = time.time()
    acc_list =[]
    precision_list = []
    recall_list = []
    f1_list = []

    for i, seed in enumerate(random_seed):
        print('\ntraning {}th model'.format(i+1))
        acc, precision, recall, f1 = main(seed)
        acc_list.append(acc*100)
        precision_list.append(precision*100)
        recall_list.append(recall*100)
        f1_list.append(f1*100)

    print('acc:       {:.2f} + {:.2f}'.format(np.array(acc_list).mean(), np.std(acc_list)))
    print('precision: {:.2f} + {:.2f}'.format(np.array(precision_list).mean(), np.std(precision_list)))
    print('recall:    {:.2f} + {:.2f}'.format(np.array(recall_list).mean(), np.std(recall_list)))
    print('f1:        {:.2f} + {:.2f}'.format(np.array(f1_list).mean(), np.std(f1_list)))
    print('total time:', time.time() - t)