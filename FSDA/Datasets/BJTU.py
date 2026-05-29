import os
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from Datasets.SequenceDatasets import dataset
from Datasets.sequence_aug import *
from torch.utils.data import DataLoader



fault_mode = ['M0', 'M1', 'M2', 'M3', 'M4']
speed_load = ['20Hz_0kN', '40Hz_0kN', '60Hz_0kN', '20Hz_+10kN', '40Hz_+10kN', '60Hz_+10kN', '20Hz_-10kN', '40Hz_-10kN', '60Hz_-10kN']

vibration = ['1', '2', '3']
current = ['7', '8', '9']
sound = ['20']
sensor = ['vib', 'Cur', 'Acou']

def load_data(data_path, signal_length, total_sample_num, work_condition, sensor_channel):
    channel = [sensor_channel[sensor[i]]-1  for i in range(len(sensor))]

    for i in range(len(fault_mode)):
        ##Vibration signal load
        data_path_all = os.path.join(data_path, fault_mode[i] + '_G0_LA0_RA0', 'Sample_' + work_condition.split('C')[1])
        motor_sig_file = pd.read_csv(os.path.join(data_path_all,
                                                  'data_motor_' + fault_mode[i] + '_G0_LA0_RA0_' + speed_load[
                                                      int(work_condition.split('C')[1]) - 1] + '.csv'),
                                     encoding='utf-8')
        axlebox_sig_file = pd.read_csv(os.path.join(data_path_all,
                                                    'data_leftaxlebox_' + fault_mode[i] + '_G0_LA0_RA0_' + speed_load[
                                                        int(work_condition.split('C')[1]) - 1] + '.csv'),
                                       encoding='utf-8')

        Data_mode = [torch.from_numpy(motor_sig_file['CH' + vibration[channel[0]]].to_numpy()),
                     torch.from_numpy(motor_sig_file['CH' + current[channel[1]]].to_numpy()),
                     torch.from_numpy(axlebox_sig_file['CH' + sound[channel[2]]].to_numpy())]


        Data_mode = torch.stack(Data_mode, 0)
        Data_mode = Data_mode[:, :signal_length*total_sample_num]
        Data_mode = Data_mode.reshape(Data_mode.shape[0], total_sample_num, signal_length)
        label = i * np.ones(Data_mode.shape[1])
        if i == 0:
            data = Data_mode
            labels = i * np.ones(Data_mode.shape[1])
        else:
            data = torch.cat([data, Data_mode], 1)
            labels = np.concatenate([labels, label], 0)

    data = data.transpose(0,1).unsqueeze(2).float()
    labels = torch.tensor(labels, dtype=torch.long)

    return data, labels

def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class BJTU():
    def __init__(self, args):
        self.data_path = args.data_dir
        self.signal_length = args.signal_length
        self.total_sample_num = args.sample_num_per_class
        self.work_condtion = args.work_condition
        self.sensor_channel = args.sensor_channel
        self.batch_size = args.batch_size
        self.normlizetype = args.normlizetype
        self.data_transform = Compose([Reshape(), Normalize(self.normlizetype), Retype()])

    def get_data(self):
        list_data_source = load_data(self.data_path, self.signal_length, self.total_sample_num, self.work_condtion[0],
                                     self.sensor_channel)
        list_data_target = load_data(self.data_path, self.signal_length, self.total_sample_num, self.work_condtion[1],
                                     self.sensor_channel)

        data_tensor_source, label_tensor_source = list_data_source  # 解包为数据张量和标签张量
        data_tensor_target, label_tensor_target = list_data_target

        # -------------------------- 1. 数据分割（直接对张量索引，无需 pandas） --------------------------
        # 生成样本索引（0~N-1）
        indices_source = torch.arange(data_tensor_source.size(0))
        indices_target = torch.arange(data_tensor_target.size(0))

        # 第一次分割：训练集 + 测试集（按 6:4 分割）
        # 第二次分割：训练集 → 训练集 + 验证集（按 8:2 分割）
        train_indices_source, val_indices_source = train_test_split(
            indices_source.numpy(),
            test_size=0.3,
            stratify=label_tensor_source[indices_source].numpy()
        )

        val_indices_source, test_indices_source = train_test_split(
            val_indices_source,
            test_size=0.5,
            stratify=label_tensor_source[val_indices_source].numpy()
        )

        train_indices_target, val_indices_target = train_test_split(
            indices_target.numpy(),
            test_size=0.3,
            stratify=label_tensor_target[indices_target].numpy()
        )

        val_indices_target, test_indices_target = train_test_split(
            val_indices_target,
            test_size=0.5,
            stratify=label_tensor_target[val_indices_target].numpy()
        )

        # 转换为张量索引（方便后续切片）
        train_indices_source = torch.tensor(train_indices_source)
        val_indices_source = torch.tensor(val_indices_source)
        test_indices_source = torch.tensor(test_indices_source)

        train_indices_target = torch.tensor(train_indices_target)
        val_indices_target = torch.tensor(val_indices_target)
        test_indices_target = torch.tensor(test_indices_target)


        # 按索引提取训练/验证/测试数据（保持张量格式）
        train_data_source = data_tensor_source[train_indices_source]
        train_label_source = label_tensor_source[train_indices_source]
        val_data_source = data_tensor_source[val_indices_source]
        val_label_source = label_tensor_source[val_indices_source]
        test_data_source = data_tensor_source[test_indices_source]
        test_label_source = label_tensor_source[test_indices_source]

        train_data_target = data_tensor_target[train_indices_target]
        train_label_target = label_tensor_target[train_indices_target]
        val_data_target = data_tensor_target[val_indices_target]
        val_label_target = label_tensor_target[val_indices_target]
        test_data_target = data_tensor_target[test_indices_target]
        test_label_target = label_tensor_target[test_indices_target]



        train_set_source = dataset(train_data_source, train_label_source, transform=self.data_transform)
        val_set_source = dataset(val_data_source, val_label_source, transform=self.data_transform)
        test_set_source = dataset(test_data_source, test_label_source, transform=self.data_transform)

        train_set_target = dataset(train_data_target, train_label_target, transform=self.data_transform)
        val_set_target = dataset(val_data_target, val_label_target, transform=self.data_transform)
        test_set_target = dataset(test_data_target, test_label_target, transform=self.data_transform)

        # 创建 DataLoader（批量加载）
        train_loader_source = DataLoader(
            train_set_source,
            batch_size=self.batch_size,
            shuffle=True,
            worker_init_fn=worker_init_fn,
            drop_last=True
        )
        val_loader_source = DataLoader(
            val_set_source,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True
        )
        test_loader_source = DataLoader(
            test_set_source,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True
        )
        train_loader_target = DataLoader(
            train_set_target,
            batch_size=self.batch_size,
            shuffle=True,
            worker_init_fn=worker_init_fn,
            drop_last=True
        )
        val_loader_target = DataLoader(
            val_set_target,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True
        )
        test_loader_target = DataLoader(
            test_set_target,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True
        )


        return train_loader_source, val_loader_source, test_loader_source, train_loader_target, val_loader_target, test_loader_target




if __name__ == '__main__':
    data_path = "F:\数据\BJTU-RAO Bogie Datasets\Data\BJTU_RAO_Bogie_Datasets"
    signal_length = 1024
    total_sample_num = 1000
    work_condition = "WC1"
    sensor_channel = {'vib':2, 'Cur':1, 'Sou':1}
    a, b = BJTU(data_path, signal_length, total_sample_num, work_condition, sensor_channel).get_data()
    d = DataLoader(a, batch_size=32, shuffle=True)
