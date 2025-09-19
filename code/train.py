from pathlib import Path
import torch_geometric
from torch_geometric.data import InMemoryDataset, Data
import scipy.io as io
from model import Model
import time
import glob
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random
from argparse import ArgumentParser
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, sampler
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.determinstic = False
from torch.utils.data import DataLoader, Dataset
import os
import pandas as pd
import numpy as np
import scipy.io
from scipy.spatial.distance import cdist
from torch import optim
from Model_CNN_GCN import CNN_GCN
import scipy.sparse as sp
from torch.utils.tensorboard import SummaryWriter
from Conv3d import CNN_GCN2
from sklearn.manifold import TSNE

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--epochs', default=1000, type=int,
                        help='number of epochs to train the model , (default: 300)')
    parser.add_argument('--eval', dest='eval', action='store_true')
    parser.add_argument('--cuda', dest='cuda', type=int, default=0, help='cuda number')
    parser.add_argument('--batch_size', default=8, type=int,
                        help='batch size')
    parser.add_argument('--num_classes', default=2, type=int,
                        help='num classes')
    parser.add_argument('--length', default=1500, type=int,
                        help='length')
    parser.add_argument('--inplane', default=128, type=int,
                        help='inplane')
    parser.add_argument('--learning_rate', default=1e-3, type=float,
                        help='learning_rate')
    parser.add_argument('--optim', default="adam",
                        help='optimizing algorithm values:[sgd, adam] (dafault: "adam")')
    parser.add_argument('--save_plots', default="True", type=bool,
                        help='save roc-curve and pr-curve or not')

    parser.add_argument('--seed', type=int, default=777, help='random seed')
    parser.add_argument('--nhid', type=int, default=128, help='hidden size')
    parser.add_argument('--sample_neighbor', type=bool, default=True, help='whether sample neighbors')
    parser.add_argument('--sparse_attention', type=bool, default=True, help='whether use sparse attention')
    parser.add_argument('--structure_learning', type=bool, default=True, help='whether perform structure learning')
    parser.add_argument('--pooling_ratio', type=float, default=0.5, help='pooling ratio')
    parser.add_argument('--dropout_ratio', type=float, default=0.3, help='dropout ratio')
    parser.add_argument('--lamb', type=float, default=1.0, help='trade-off parameter')
    parser.add_argument('--patience', type=int, default=100, help='patience for early stopping')
    parser.add_argument('--num_features', type=int, default=128, help='features')


    args = parser.parse_args()

    device = torch.device('cuda:{}'.format(args.cuda))


def Tensoredge(feature,num_classes):
    adj = np.corrcoef(feature)
    labels = []
    scale = random.randint(0, num_classes - 1)
    labels.append(scale)
    tensoradj = H_L_edge(adj,scale)
    tensoradj = torch.FloatTensor(tensoradj)
    return tensoradj,torch.LongTensor(labels)


def H_L_edge(input,scale):
    if scale ==0:
        return input

    if scale ==1:
        threshold =np.percentile(np.abs(input),80)
        input[np.abs(input) > threshold] = 0
        return input

    if scale ==2:
        threshold = np.percentile(np.abs(input),20)
        input[np.abs(input) < threshold] = 1
        return input

def random_scale(imgs, num_classes, length,ch_chans):
    labels = []
    scale = random.randint(0, num_classes - 1)
    labels.append(scale)
    rets = cutpaste_and_center_crop_img(imgs, scale, length, ch_chans)
    return rets, torch.LongTensor(labels)

def random_scale2(imgs, num_classes, length):
    labels = []
    scale = random.randint(0, num_classes - 1)
    labels.append(scale)
    rets = cutpaste_and_center_crop_img2(imgs, scale, length)
    return rets, torch.LongTensor(labels)

def pick_channels(C, channel_ratio=0.2):
    k = max(1, int(round(C * channel_ratio)))
    return sorted(random.sample(range(C), k))

def cutpaste_and_center_crop_img(img_tensor, scale, length,ch_chans):
    output = img_tensor.clone()

    if scale == 0:
        return output

    if scale == 1:
        paste_len = random.randint(4, length)
        to_location_x = int(random.uniform(0, length - paste_len))
        mul_factor = random.uniform(2,4)
        output[:,ch_chans, to_location_x:to_location_x + paste_len] *= mul_factor

        return output

    if scale == 2:
        k = random.randint(0, 1)
        #print('2')

        if k == 0:
            freq_factor = random.uniform(0.1, 0.5)
        else:
            freq_factor = random.randint(2, 4)

        img_tensor = output[:, ch_chans, :]

        output1 = torch.nn.functional.interpolate(img_tensor, scale_factor=freq_factor, mode='linear',
                                                 align_corners=True)

        output_ = output1.clone()
        while output1.shape[2] < length:
            output1 = torch.cat([output1, output_], 2)

        num = int(random.uniform(0, output1.shape[2] - length - 1))
        output2 = output1[:,:, num:num + length]
        output[:,ch_chans,:] = output2

        return output

def cutpaste_and_center_crop_img2(img_tensor, scale, length):

    if scale == 0:
        return img_tensor

    if scale == 1:
        mean = 0
        stddev = random.uniform(0.000015,0.00003)
        noise = np.random.normal(loc=mean, scale=stddev, size=img_tensor.shape)
        output = img_tensor + noise
        return output

    if scale == 2:
        file_path = '/opt/data/private/EEG/EEG128.csv'  # 替换为你的xlsx文件路径
        df = pd.read_csv(file_path)
        coordinate = df.values
        distances = cdist(coordinate, coordinate)
        k = random.randint(30,100)
        nearest_neighbor = np.argsort(distances, axis=1)[:, :k]
        nearest_neighbor = torch.tensor(nearest_neighbor)
        # 对每一行进行处理
        result = torch.zeros_like(img_tensor)

        # 对于每个第二个维度的索引列表
        for i, indices in enumerate(nearest_neighbor):
            # 获取指定索引对应的值并求和
            sum_tensor = torch.sum(img_tensor[:, indices], dim=1)
            # 计算平均值
            average_tensor = sum_tensor / len(indices)
            # 将结果赋值到结果张量中对应位置
            result[:, i, :] = average_tensor
            output =result

        return output

def normalize(adj):
    degree = np.array(adj.sum(1))
    d_hat = np.power(degree, -0.5)
    d_hat = np.diag(d_hat)
    a = np.dot(d_hat,adj)
    adjc = np.dot(a,d_hat)
    return adjc

class TrainCNNData(Dataset):
    def __init__(self, txt_file, datatype="train", transform=None):
        self.txt_file = txt_file
        self.transform = transform
        self.files = []
        self.datatype = datatype

        with open(self.txt_file, 'r') as f:
            files = f.readlines()
            for file in files:
                file = file.split('\n')[0]
                self.files.append(file)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file_path = self.files[index]
        file = scipy.io.loadmat(file_path)
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((-1.67e-08,), (1.56e-05,))
        ])
        a = file['data']
        transformed_data = transform_train(a)
        chans = pick_channels(128,0.4)
        #print(chans)
        features, label = random_scale(transformed_data, num_classes=3, length=args.length,ch_chans=chans)
        return features, label

class TrainCNNData2(Dataset):
    def __init__(self, txt_file, datatype="train", transform=None):
        self.txt_file = txt_file
        self.transform = transform
        self.files = []
        self.datatype = datatype

        with open(self.txt_file, 'r') as f:
            files = f.readlines()
            for file in files:
                file = file.split('\n')[0]
                self.files.append(file)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file_path = self.files[index]
        file = scipy.io.loadmat(file_path)
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            # transforms.Normalize((-1.67e-08,), (1.56e-05,))
        ])
        transformed_data = transform_train(file['data'])
        features, label = random_scale2(transformed_data, num_classes=3, length=args.length)
        data = features.reshape(128,1500)
        data = data.numpy()
        adj = np.corrcoef(data)
        adj = torch.Tensor(adj)
        adj = adj.reshape((-1,))
        return features, label, adj


class TestCNNData(Dataset):
    def __init__(self, txt_file, datatype="test", transform=None):
        self.txt_file = txt_file
        self.transform = transform
        self.files = []
        self.datatype = datatype

        with open(self.txt_file, 'r') as f:
            files = f.readlines()
            for file in files:
                file = file.split('\n')[0]
                self.files.append(file)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file_path = self.files[index]
        file = scipy.io.loadmat(file_path)
        if "abnormal" in file_path:
            label = np.array(1)
        else:
            label = np.array(0)
        transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((-1.07e-08,), (1.62e-05,))
            ])
        transformed_data = transform_test(file['data'])
        adj = np.corrcoef(file['data'])
        adj[adj >= 0.8] = 1
        adj[adj < 0.8] = 0
        adj = normalize(adj)
        adj = torch.FloatTensor(adj)
        return transformed_data, label, adj

def load_data(batch_size=4):
    """ Load Data
    Args:
        opt ([type]): Argument Parser
    Raises:
        IOError: Cannot Load Dataset
    Returns:
        [type]: dataloader
    """

    splits = ['train', 'train1', 'train2','train3', 'validate1','validate2','validate','abnormal-test', 'test1', 'test2', 'test3', 'test4', 'train_svc', 'test_svc']
    drop_last_batch = {'train': False, 'train1':False, 'train2':False,'train3':False, 'abnormal-test': False, 'test1': False,
                       'test2': False, 'test3': False, 'test4': False,'train_svc': False,'test_svc': False, 'validate1':False,
                       'validate2':False, 'validate':False}
    shuffle = {'train': True,'train1':True,'train2':True, 'train3':True,'abnormal-test': False, 'test1': False, 'test2': False,
               'validate1':True, 'validate2':True, 'validate':True,'test3': False, 'test4':False,'train_svc':True,'test_svc':True}


    dataset = {}

    dataset['train1'] = TrainCNNData(
        txt_file="/opt/data/private/EEG/dataset128-1500-f44/all_TXT_3s/train1.txt",
        datatype="train", transform=None)

    dataset['train2'] = TrainCNNData2(
        txt_file="/opt/data/private/EEG/dataset128-1500-f44/all_TXT_3s/train1.txt",
        datatype="train", transform=None)

    dataset['train3'] = TrainCNNData(
        txt_file="/opt/data/private/EEG/32_3_Depression/all_TXT_3s/HC.txt",
        datatype="train", transform=None)

    dataset['validate1'] = TrainCNNData(
        txt_file="/opt/data/private/EEG/128MDDvalidate/all_TXT_3s/HC.txt",
        datatype="train", transform=None)

    dataset['validate2'] = TrainCNNData(
        txt_file="/opt/data/private/EEG/128MDDvalidate/all_TXT_3s/MDD.txt",
        datatype="train", transform=None)


    dataset['test1'] = TestCNNData(
        txt_file="/opt/data/private/EEG/dataset128-1500-f44/all_TXT_3s/train1.txt",
        datatype="test", transform=None)
    dataset['test2'] = TestCNNData(
        txt_file="/opt/data/private/EEG/dataset128-1500-f44/all_TXT_3s/train2.txt",
        datatype="test", transform=None)




    dataset['abnormal-test'] = TestCNNData(
        txt_file="/opt/data/private/EEG/dataset128-1500-f44/all_TXT_3s/test.txt",
        datatype="test", transform=None)


    dataset['test3'],dataset['test4'] = torch.utils.data.random_split(dataset['abnormal-test'],
                                                                       [int(0.75 * len(dataset['abnormal-test'])+ 0.5 ),
                                                                        int(0.25 * len(dataset['abnormal-test'])+ 0.5 )])
    dataset['train_svc'] = dataset['test1'] + dataset['test3']
    dataset['test_svc'] = dataset['test2'] + dataset['test4']
    dataset['train'] = dataset['train1']
    dataset['validate'] = dataset['validate1'] + dataset['validate2']
    print('load train set {} eegs'.format(len(dataset['train'])))
    print('load validate set {} eegs'.format(len(dataset['validate'])))
    # print('load normal-train set {} eegs'.format(len(dataset['normal-train'])))
    print('load test1 set {} eegs'.format(len(dataset['test1'])))
    print('load test2 set {} eegs'.format(len(dataset['test2'])))
    print('load test3 set {} eegs'.format(len(dataset['test3'])))
    print('load test4 set {} eegs'.format(len(dataset['test4'])))
    print('load train_svc set {} eegs'.format(len(dataset['train_svc'])))
    print('load test_svc set {} eegs'.format(len(dataset['test_svc'])))

    dataloader = {x: torch.utils.data.DataLoader(dataset=dataset[x],
                                                 batch_size=batch_size,
                                                 shuffle=shuffle[x],
                                                 num_workers=0,
                                                 drop_last=drop_last_batch[x],
                                                 pin_memory=True)
                  for x in splits}

    return dataloader

def data_tf(x):
    x = np.array(x, dtype='float32') / 255
    x = (x - 0.5) / 0.5 # 标准化，这个技巧之后会讲到
    x = x.reshape((-1,)) # 拉平
    x = torch.from_numpy(x)
    return x


model = CNN_GCN(inplane=16, num_classes=3).to(device)
def train(data_loader, epochs, num_classes, length, inplane,
          learning_rate, optim_name, model_dir):

    scheduler = None

    if optim_name == "sgd":
        optimizer1 = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.00003)
        scheduler = CosineAnnealingWarmRestarts(optimizer1, epochs)
    else:
        optimizer1 = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    writer_path = '/opt/data/private/EEG/AD_runs/{}'.format(model_dir)
    print('tensorboard runs=', writer_path)
    writer = SummaryWriter(log_dir=writer_path, comment=model_dir)

    for epoch in range(1,epochs):
        losses1 = []
        correct_num1 = 0
        model.train()
        for (x, label) in data_loader['train1']:
            label = label.reshape(label.size(0))
            x, label = x.to(device), label.to(device)
            embed, out = model(x)
            output = F.softmax(out, dim=-1)
            _, index = torch.max(output.cpu(), 1)
            correct_num1 += torch.sum(index == label.cpu()).item()
            loss1 = F.cross_entropy(out + 1e-8, label)
            optimizer1.zero_grad()
            loss1.backward()
            optimizer1.step()
            losses1.append(loss1.item())

        if scheduler is not None:
            scheduler.step()
        acc_train = correct_num1 / (len(data_loader['train'].dataset))

        print('-------------------------------------------------')
        print('Child_AD_Density_Features_{}'.format(model_dir))
        print('Ori/Cutpaste Classfication')
        print('====> Epoch: {} Average loss: {:.4f}'.format(
            epoch, np.mean(losses1)))
        print('====> Epoch: {} Train Accuracy: {:.4f}'.format(
            epoch, acc_train))
        #print('====> Epoch: {} Test Accuracy: {:.4f}'.format(
        #    epoch, acc_val))
        # print('====> Epoch: {} Average F_loss: {:.4f}'.format(
        #     epoch, np.mean(F_losses)))

        writer.add_scalar('Loss', np.mean(losses1), global_step=epoch)
        writer.add_scalar('Train Accuracy', acc_train, global_step=epoch)


modelc = CNN_GCN2(inplane=1, num_classes=3).to(device)
def trainconv(data_loader, epochs, num_classes, length, inplane,
          learning_rate, optim_name, model_dir):

    scheduler = None

    if optim_name == "sgd":
        optimizer1 = optim.SGD(modelc.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.00003)
        scheduler = CosineAnnealingWarmRestarts(optimizer1, epochs)
    else:
        optimizer1 = torch.optim.Adam(modelc.parameters(), lr=learning_rate, weight_decay=1e-5)

    writer_path = '/opt/data/private/EEG/AD_runs/{}'.format(model_dir)
    print('tensorboard runs=', writer_path)
    writer = SummaryWriter(log_dir=writer_path, comment=model_dir)

    for epoch in range(1,epochs):
        losses1 = []
        F_losses = []
        correct_num1 = 0
        modelc.train()
        for (x, label, adj) in data_loader['train2']:
            label = label.reshape(label.size(0))
            x, label, adj = x.to(device), label.to(device), adj.to(device)
            embed, out = modelc(x)
            output = F.softmax(out, dim=-1)
            _, index = torch.max(output.cpu(), 1)
            correct_num1 += torch.sum(index == label.cpu()).item()
            loss1 = F.cross_entropy(out + 1e-8, label)
            optimizer1.zero_grad()
            loss1.backward()
            optimizer1.step()
            losses1.append(loss1.item())

        if scheduler is not None:
            scheduler.step()
        acc_train = correct_num1 / (len(data_loader['train2'].dataset))

        print('-------------------------------------------------')
        print('Child_AD_Density_Features_{}'.format(model_dir))
        print('Ori/Cutpaste Classfication')
        print('====> Epoch: {} Average loss: {:.4f}'.format(
            epoch, np.mean(losses1)))
        print('====> Epoch: {} Train Accuracy: {:.4f}'.format(
            epoch, acc_train))

        writer.add_scalar('Loss', np.mean(losses1), global_step=epoch)
        writer.add_scalar('Train Accuracy', acc_train, global_step=epoch)


class TestData(InMemoryDataset):
    """ Dataset for the connectivity data."""

    def __init__(self,
                 root):
        super(TestData, self).__init__(root, None, None)
        self.data, self.slices = torch.load(self.processed_paths[0])
        # self.raw_dir = '/opt/data/private/EEG/dataset128-1500-f44/normal/1500'

    @property
    def raw_file_names(self):
        file_paths = sorted(list(Path(self.raw_dir).glob("*.mat")))
        return [str(file_path.name) for file_path in file_paths]

    @property
    def processed_file_names(self):
        return 'data.pt'

    def set_new_indices(self):
        self.__indices__ = list(range(self.len()))

    def process(self):

        data_list = []
        for filename in self.raw_paths:
            file = io.loadmat(filename)
            features_numpy = file['data']
            labels = []
            if 'abnormal' in filename:
                label = 0
            else:
                label = 1
            labels.append(label)
            labels = torch.LongTensor(labels)
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                # transforms.Normalize((-1.67e-08,), (1.56e-05,))
            ])
            adjfeatures = transform_train(file['data']).to(device)
            adjfeatures = adjfeatures.unsqueeze(0)
            adj,_ = modelc(adjfeatures)
            adj = adj.reshape(128,128)
            transform_train = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((-1.67e-08,), (1.56e-05,))
            ])
            features = transform_train(features_numpy).to(device)
            features = features.unsqueeze(0)
            features,_ = model(features)
            features = features.view(128,128)
            adj = adj.cpu().numpy()
            adj = sp.coo_matrix(adj)
            edge_index = np.vstack((adj.row, adj.col))
            edge_attr = adj.data
            edge_index = torch.LongTensor(edge_index)
            edge_attr = torch.FloatTensor(edge_attr)
            data = Data(features=features, edge_index=edge_index, edge_attr=edge_attr, labels=labels)
            data_list.append(data)
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

model1 = Model(args).to(device)
optimizer1 = optim.Adam(model1.parameters(),lr=0.0001,weight_decay=0.001)

def Dataload():
    model.eval()
    modelc.eval()
    with torch.no_grad():
        HC_dataset = TestData('/opt/data/private/EEG/dataset128-1500-f44/normal')
        MDD_dataset = TestData('/opt/data/private/EEG/dataset128-1500-f44/abnormal')
        train1_dataset, validation1_dataset,test1_dataset = torch.utils.data.random_split(HC_dataset,
                                                                      [int(0.8 * len(HC_dataset) + 0.8),
                                                                       int(0.1 * len(HC_dataset) + 0.5),
                                                                       int(0.1 * len(HC_dataset) + 0.1)])
        train3_dataset,validation3_dataset, test3_dataset = torch.utils.data.random_split(MDD_dataset,
                                                                      [int(0.8 * len(MDD_dataset) ),
                                                                       int(0.1 * len(MDD_dataset) + 0.8),
                                                                       int(0.1 * len(MDD_dataset) + 0.8)])
        train_dataset = train1_dataset + train3_dataset
        validation_dataset = validation1_dataset + validation3_dataset
        test_dataset = test1_dataset + test3_dataset
        train_loader = torch_geometric.loader.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        validation_loader = torch_geometric.loader.DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=True)
        test_loader = torch_geometric.loader.DataLoader(test_dataset,batch_size=args.batch_size, shuffle=True)
        return train_loader,validation_loader,test_loader



def train_GCN():
    min_loss = 1e10
    patience_cnt = 0
    val_loss_values = []
    best_epoch = 0
    model.eval()
    modelc.eval()
    t = time.time()
    model1.train()
    for epoch in range(args.epochs):
        loss_train = 0.0
        correct = 0
        for i,data in enumerate(train_loader):
            optimizer1.zero_grad()
            data = data.to(device)
            _,out= model1(data)
            loss = F.nll_loss(out, data.labels)
            loss.backward()
            optimizer1.step()
            loss_train += loss.item()
            pred = out.max(dim=1)[1]
            # print(pred)
            correct += pred.eq(data.labels).sum().item()
        acc_train = correct / len(train_loader.dataset)
        acc_val, loss_val = compute_test1(validation_loader)
        print('Epoch: {:03d}'.format(epoch+1), 'loss_train: {:.6f}'.format(loss_train),
              'acc_train: {:.4f}'.format(acc_train), 'loss_val: {:.6f}'.format(loss_val),
              'acc_val: {:.4f}'.format(acc_val), 'time: {:.1f}s'.format(time.time() - t))

        val_loss_values.append(loss_val)
        torch.save(model.state_dict(), '/opt/data/private/EEG/model/{}.pth'.format(epoch+1))
        if val_loss_values[-1] < min_loss:
            min_loss = val_loss_values[-1]
            best_epoch = epoch+1
            patience_cnt = 0
        else:
            patience_cnt += 1

        if patience_cnt == args.patience:
            break

        files = glob.glob('/opt/data/private/EEG/model/*.pth')
        for f in files:
            epoch_nb = int((f.split('/')[6]).split('.')[0])
            if epoch_nb < best_epoch:
                os.remove(f)

    files = glob.glob('/opt/data/private/EEG/model/*.pth')
    for f in files:
        epoch_nb = int((f.split('/')[6]).split('.')[0])
        if epoch_nb > best_epoch:
            os.remove(f)
    print('Optimization Finished! Total time elapsed: {:.6f}'.format(time.time() - t))

    return best_epoch

def compute_test(loader):
    model.eval()
    modelc.eval()
    correct = 0.0
    loss_test = 0.0
    for i,data in enumerate(loader):
        data = data.to(device)
        _,out = model1(data)
        pred = out.max(dim=1)[1]
        correct += pred.eq(data.labels).sum().item()
        loss_test += F.nll_loss(out, data.labels).item()
    return correct / len(loader.dataset), loss_test

def compute_test1(loader):
    model.eval()
    modelc.eval()
    correct = 0.0
    loss_test = 0.0
    embedding_list = []
    labels = []
    for i,data in enumerate(loader):
        data = data.to(device)
        x1,out = model1(data)
        pred = out.max(dim=1)[1]
        correct += pred.eq(data.labels).sum().item()
        loss_test += F.nll_loss(out, data.labels).item()
        embedding_list.append(x1.cpu())
        labels.append(data.labels.int().cpu())
    embeddings = torch.cat(embedding_list,dim=0)
    label = torch.cat(labels)
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings.detach().numpy())
    embeddings_2d = torch.tensor(embeddings_2d)
    plt.figure(figsize=(8, 6))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=label, cmap='viridis', alpha=0.7)
    plt.title("t-SNE Visualization of Embeddings")
    plt.xlabel("Ours")
    plt.show()
    return correct / len(loader.dataset), loss_test

torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
    model_dir = '{}/{}'.format("ours3", args.seed)

    if not os.path.exists('/opt/data/private/EEG/AD_models/{}'.format(model_dir)):
        os.makedirs('/opt/data/private/EEG/AD_models/{}'.format(model_dir))

    data_loader = load_data(4)
    train(data_loader,10, 3, 500, 16, 0.0001, args.optim, model_dir)
    trainconv(data_loader,5, 3, 500, 16, 0.0001, args.optim, model_dir)
    train_loader, validation_loader, test_loader = Dataload()
    best_model = train_GCN()
    print(best_model)
    torch.save(model, '/opt/data/private/EEG/model/GCN_model_1000.pt')
    model1.load_state_dict(torch.load('/opt/data/private/EEG/model/{}.pth'.format(best_model)),False)
    test_acc, test_loss = compute_test1(test_loader)
    print('Test set results, loss = {:.4f}, accuracy = {:.4f}'.format(test_loss, test_acc))