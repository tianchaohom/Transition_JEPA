import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

class BaseSegLoader(Dataset):

    def __init__(self, flag, win_size, step, train_data, test_data, test_labels):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        self.scaler.fit(train_data)
        self.train = self.scaler.transform(train_data)
        self.test = self.scaler.transform(test_data)
        self.val = self.train[int(len(self.train) * 0.8):]
        self.test_labels = test_labels

    def __len__(self):
        if self.flag == 'train':
            return (self.train.shape[0] - self.win_size) // self.step + 1
        if self.flag == 'val':
            return (self.val.shape[0] - self.win_size) // self.step + 1
        return (self.test.shape[0] - self.win_size) // self.step + 1

    def __getitem__(self, index):
        start = index * self.step
        if self.flag == 'train':
            return (np.float32(self.train[start:start + self.win_size]), np.zeros(self.win_size, dtype=np.float32))
        if self.flag == 'val':
            return (np.float32(self.val[start:start + self.win_size]), np.zeros(self.win_size, dtype=np.float32))
        return (np.float32(self.test[start:start + self.win_size]), np.float32(self.test_labels[start:start + self.win_size]))

class PSMSegLoader(BaseSegLoader):

    def __init__(self, args, root_path, win_size, step=1, flag='train'):
        train = np.nan_to_num(pd.read_csv(os.path.join(root_path, 'train.csv')).values[:, 1:])
        test = np.nan_to_num(pd.read_csv(os.path.join(root_path, 'test.csv')).values[:, 1:])
        labels = pd.read_csv(os.path.join(root_path, 'test_label.csv')).values[:, 1:]
        super().__init__(flag, win_size, step, train, test, labels)

class MSLSegLoader(BaseSegLoader):

    def __init__(self, args, root_path, win_size, step=1, flag='train'):
        train = np.load(os.path.join(root_path, 'MSL_train.npy'))
        test = np.load(os.path.join(root_path, 'MSL_test.npy'))
        labels = np.load(os.path.join(root_path, 'MSL_test_label.npy'))
        super().__init__(flag, win_size, step, train, test, labels)

class SMAPSegLoader(BaseSegLoader):

    def __init__(self, args, root_path, win_size, step=1, flag='train'):
        train = np.load(os.path.join(root_path, 'SMAP_train.npy'))
        test = np.load(os.path.join(root_path, 'SMAP_test.npy'))
        labels = np.load(os.path.join(root_path, 'SMAP_test_label.npy'))
        super().__init__(flag, win_size, step, train, test, labels)

class SMDSegLoader(BaseSegLoader):

    def __init__(self, args, root_path, win_size, step=100, flag='train'):
        train = np.load(os.path.join(root_path, 'SMD_train.npy'))
        test = np.load(os.path.join(root_path, 'SMD_test.npy'))
        labels = np.load(os.path.join(root_path, 'SMD_test_label.npy'))
        super().__init__(flag, win_size, step, train, test, labels)

class SWATSegLoader(BaseSegLoader):

    def __init__(self, args, root_path, win_size, step=1, flag='train'):
        train2_path = os.path.join(root_path, 'swat_train2.csv')
        test2_path = os.path.join(root_path, 'swat2.csv')
        if os.path.exists(train2_path) and os.path.exists(test2_path):
            train_data = pd.read_csv(train2_path)
            test_data = pd.read_csv(test2_path)
            train = train_data.iloc[:, :-1].apply(pd.to_numeric, errors='coerce').ffill().bfill().to_numpy()
            test = test_data.iloc[:, :-1].apply(pd.to_numeric, errors='coerce').ffill().bfill().to_numpy()
            labels_raw = pd.to_numeric(test_data.iloc[:, -1], errors='coerce').fillna(0).to_numpy()
            labels = (labels_raw > 0).astype(int)
        else:
            train_data = pd.read_csv(os.path.join(root_path, 'normal.csv'))
            test_data = pd.read_csv(os.path.join(root_path, 'attack.csv'))
            labels = (test_data.iloc[:, -1].astype(str).str.strip().str.lower() == 'attack').astype(int).to_numpy()
            train = train_data.iloc[:, 1:-1].apply(pd.to_numeric, errors='coerce').ffill().bfill().to_numpy()
            test = test_data.iloc[:, 1:-1].apply(pd.to_numeric, errors='coerce').ffill().bfill().to_numpy()
        if np.unique(labels).size < 2:
            raise ValueError('SWaT labels must contain both normal and anomaly classes')
        super().__init__(flag, win_size, step, train, test, labels)

class TransitionPatchDataset(Dataset):

    def __init__(self, source_path):
        source = np.load(source_path)
        self.x_patches = torch.tensor(source['x_patches'], dtype=torch.float32)
        self.y_label = torch.tensor(source['y_label'], dtype=torch.long)

    def __len__(self):
        return len(self.x_patches)

    def __getitem__(self, index):
        return (self.x_patches[index], self.y_label[index])
