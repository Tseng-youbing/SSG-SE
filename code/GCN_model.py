import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn import GCNConv,SAGEConv,GATConv
from torch_geometric.nn import ASAPooling
from layer import GCN, HGPSLPool,SAGPool



class Model(torch.nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.args = args
        self.num_features = args.num_features
        self.nhid = args.nhid
        self.num_classes = args.num_classes
        self.pooling_ratio = args.pooling_ratio
        self.dropout_ratio = args.dropout_ratio
        self.sample = args.sample_neighbor
        self.sparse = args.sparse_attention
        self.sl = args.structure_learning
        self.lamb = args.lamb

        self.conv3 = GCNConv(self.num_features, self.nhid)
        self.conv4 = GCN(self.nhid, self.nhid)
        self.conv5 = GCN(self.nhid, self.nhid)
        self.conv6 = GCN(self.nhid, self.nhid)
        self.conv7 = SAGEConv(self.num_features,self.nhid)
        self.conv8 = SAGEConv(self.nhid,self.nhid)
        self.conv9 = SAGEConv(self.nhid,self.nhid)
        self.conv10 = SAGEConv(self.nhid,self.nhid)
        self.conv11 = GATConv(self.num_features,self.nhid)
        self.conv12 = GATConv(self.nhid,self.nhid)


        self.pool1 = HGPSLPool(self.nhid, self.pooling_ratio, self.sample, self.sparse, self.sl, self.lamb)
        self.pool2 = HGPSLPool(self.nhid, self.pooling_ratio, self.sample, self.sparse, self.sl, self.lamb)
        self.pool3 = HGPSLPool(self.nhid, self.pooling_ratio, self.sample, self.sparse, self.sl, self.lamb)
        self.pool4 = SAGPool(self.nhid,ratio=self.pooling_ratio)
        self.pool5 = SAGPool(self.nhid,ratio=self.pooling_ratio)
        self.pool6 = SAGPool(self.nhid, ratio=self.pooling_ratio)
        self.poo7 = ASAPooling(self.nhid,ratio=self.pooling_ratio,GNN=GCNConv)

        self.lin2 = torch.nn.Linear(self.nhid * 2, self.nhid)
        self.lin3 = torch.nn.Linear(self.nhid, self.nhid // 2)
        self.lin4 = torch.nn.Linear(self.nhid//2, self.num_classes)

    def forward(self, data):
        x, edge_index, batch = data.features, data.edge_index, data.batch
        edge_attr = data.edge_attr

        x = F.relu(self.conv11(x, edge_index, edge_attr))
        x, edge_index, edge_attr, batch = self.pool1(x, edge_index, edge_attr, batch)
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

        x = F.relu(self.conv12(x, edge_index, edge_attr))
        x, edge_index, edge_attr, batch = self.pool2(x, edge_index, edge_attr, batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)


        x = F.relu(self.conv12(x, edge_index, edge_attr))
        x3 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)


        x4 = F.relu(x1) + F.relu(x2) + F.relu(x3)
        # x = F.relu(x1) + F.relu(x2)

        x = F.relu(self.lin2(x4))
        x = F.dropout(x, p=self.dropout_ratio)
        x = F.relu(self.lin3(x))
        x = F.dropout(x, p=self.dropout_ratio)
        # print(x.shape)
        x = self.lin4(x)
        # print('x:',x)
        x5 = F.log_softmax(x,dim=-1)
        # print('out:', x)

        return x4,x5










