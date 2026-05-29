import torch as tr
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
import math
import os
import Model.Model as Model
from Datasets.BJTU import BJTU
import random
from utils.data import ForeverDataIterator
from loss.MMD import MMD
from loss.LMMD import LMMDLoss as LMMD
from loss.FCGCL import fcgcl_intra_loss, fcgcl_inter_loss
from Model.mi_estimators import CLUB, InfoNCE
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support



def set_seed(seed=42):
    # Python原生随机数
    random.seed(seed)
    # Numpy随机数
    np.random.seed(seed)
    # PyTorch CPU随机数
    tr.manual_seed(seed)
    tr.cuda.manual_seed(seed)
    tr.cuda.manual_seed_all(seed)
    # PyTorch GPU随机数（单卡）
    if tr.cuda.is_available():
        tr.cuda.manual_seed(seed)
        tr.cuda.manual_seed_all(seed)  # 多卡场景
    # 禁用cuDNN的确定性算法（关键！）
    tr.backends.cudnn.deterministic = True
    tr.backends.cudnn.benchmark = False  # 禁用自动优化，牺牲速度换确定性
    # 设置环境变量（避免系统级随机干扰）
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # 固定CUDA的CUBLAS workspace



def calculate_lambda_increase(epoch):
    exponent = (-10 * (epoch + 1)) / 20
    denominator = 1 + math.exp(exponent)
    lambda_increase = 2 / denominator-1
    return lambda_increase



def calculate_pseudo_accuracy(pseudo_labels, true_labels):
    if pseudo_labels.device != true_labels.device:
        true_labels = true_labels.to(pseudo_labels.device)

    pseudo_labels = pseudo_labels.flatten()
    true_labels = true_labels.flatten()

    if pseudo_labels.shape[0] != true_labels.shape[0]:
        print(f"警告：伪标签长度({pseudo_labels.shape[0]})与真实标签长度({true_labels.shape[0]})不匹配！")
        return 0.0  # 长度不匹配时返回0，避免报错

    correct_num = (pseudo_labels == true_labels).sum().item()  # 统计正确个数
    total_num = pseudo_labels.shape[0]  # 总样本数

    # 5. 计算正确率（避免除以0）
    if total_num == 0:
        accuracy = 0.0
    else:
        accuracy = (correct_num / total_num) * 100  # 转为百分比

    return round(accuracy, 2)  # 保留2位小数，更易读



class Train():
    def __init__(self, args):

        data_class_map = {
            'BJTU': BJTU
        }

        # 2. 根据 args.data_name 选择对应的类（默认用Ottawa防止KeyError）
        DataClass = data_class_map.get(args.data_name)
        self.train_source, self.valid_source, self.test_source, self.train_target, self.valid_target, self.test_target = DataClass(args).get_data()
        self.train_source_iter = ForeverDataIterator(self.train_source)
        self.train_target_iter = ForeverDataIterator(self.train_target)


        self.args = args
        self.n_sensor = args.sensor_num
        self.dim = args.feature_dim_half
        self.epoch_max = args.epoch
        self.belta = args.belta
        self.gamma = args.gamma

        self.net = Model.FusionNetwork(args.n_class, args.feature_dim_half, args.sensor_num)
        self.net = self.net.cuda() if tr.cuda.is_available() else self.net
        self.club_net_sp = CLUB(128, 128, 256)
        self.club_net_sp = self.club_net_sp.cuda() if tr.cuda.is_available() else self.club_net_sp
        self.club_net_pp = CLUB(128, 128, 256)
        self.club_net_pp = self.club_net_pp.cuda() if tr.cuda.is_available() else self.club_net_pp
        self.infonce_net = InfoNCE(128, 128, 128)
        self.infonce_net = self.infonce_net.cuda() if tr.cuda.is_available() else self.infonce_net

        # self.net = load_weights(self.net, args.logdir + '/weights_best.tar')
        self.loss_function = nn.CrossEntropyLoss()

        self.optim = optim.Adam(
            list(self.net.parameters()) + list(self.infonce_net.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        self.club_optim = optim.Adam(
            list(self.club_net_sp.parameters()) + list(self.club_net_pp.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        self.mmd_loss = MMD
        self.lmmd_loss = LMMD(self.args.n_class)


        self.lr_scheduler = optim.lr_scheduler.MultiStepLR(self.optim, self.args.steps, gamma=self.args.gamma)
        self.club_lr_scheduler = optim.lr_scheduler.MultiStepLR(self.club_optim, self.args.steps, gamma=self.args.gamma)
        # self.infonce_lr_scheduler = optim.lr_scheduler.MultiStepLR(self.infonce_optim, self.args.steps, gamma=self.args.gamma)

    def separation_loss(
            self,
            feature_source_shared,
            feature_source_specific,
            feature_target_shared,
            feature_target_specific,
            use_target=True,
            normalize=True):

        B, N, D = feature_source_shared.shape

        total_loss = 0.0

        domains = [
            (feature_source_shared, feature_source_specific)
        ]

        if use_target:
            domains.append(
                (feature_target_shared, feature_target_specific)
            )

        for shared_feat, private_feat in domains:

            # =====================================================
            # 1. same sensor: shared-private
            # minimize MI
            # =====================================================
            for m in range(N):

                sh = shared_feat[:, m, :]
                sp = private_feat[:, m, :]

                if normalize:
                    sh = F.normalize(sh, dim=1)
                    sp = F.normalize(sp, dim=1)

                mi_upper = self.club_net_sp(sh, sp)
                # mi_lower = self.infonce_net(sh, sp)

                # total_loss += (mi_upper - mi_lower)
                total_loss += mi_upper/N

            # =====================================================
            # 2. different sensor: private-private
            # minimize MI
            # =====================================================
            for m in range(N):
                for n in range(m + 1, N):

                    sp_m = private_feat[:, m, :]
                    sp_n = private_feat[:, n, :]

                    if normalize:
                        sp_m = F.normalize(sp_m, dim=1)
                        sp_n = F.normalize(sp_n, dim=1)

                    mi_upper = self.club_net_pp(sp_m, sp_n)
                    # mi_lower = self.infonce_net(sp_m, sp_n)

                    # total_loss += (mi_upper - mi_lower)
                    total_loss += 2*mi_upper/(N*(N-1))

            # =====================================================
            # 3. different sensor: shared-shared
            # maximize MI
            # =====================================================
            for m in range(N):
                for n in range(m + 1, N):

                    sh_m = shared_feat[:, m, :]
                    sh_n = shared_feat[:, n, :]

                    if normalize:
                        sh_m = F.normalize(sh_m, dim=1)
                        sh_n = F.normalize(sh_n, dim=1)

                    # mi_upper = self.club_net(sh_m, sh_n)
                    mi_lower = self.infonce_net(sh_m, sh_n)

                    # total_loss -= (mi_upper - mi_lower)
                    total_loss -= 2*mi_lower/(N*(N-1))

        return total_loss/2

    def club_learning_loss(
            self,
            feature_source_shared,
            feature_source_specific,
            feature_target_shared,
            feature_target_specific,
            use_target=True,
            normalize=True):

        B, N, D = feature_source_shared.shape

        club_loss = 0.0

        domains = [
            (feature_source_shared, feature_source_specific)
        ]

        if use_target:
            domains.append(
                (feature_target_shared, feature_target_specific)
            )

        for shared_feat, private_feat in domains:

            # =====================================================
            # 1. same sensor: shared-private
            # =====================================================
            for m in range(N):

                sh = shared_feat[:, m, :].detach()
                sp = private_feat[:, m, :].detach()

                if normalize:
                    sh = F.normalize(sh, dim=1)
                    sp = F.normalize(sp, dim=1)

                club_loss += 2*self.club_net_sp.learning_loss(sh, sp)/(N*(N-1))

            # =====================================================
            # 2. different sensor: private-private
            # =====================================================
            for m in range(N):
                for n in range(m + 1, N):

                    sp_m = private_feat[:, m, :].detach()
                    sp_n = private_feat[:, n, :].detach()

                    if normalize:
                        sp_m = F.normalize(sp_m, dim=1)
                        sp_n = F.normalize(sp_n, dim=1)

                    club_loss += 2*self.club_net_pp.learning_loss(sp_m, sp_n)/(N*(N-1))


        return club_loss



    def Train_batch(self, epoch):
        self.net.train()
        loss_ = 0
        loss_list = []
        real_ = []
        prediction_ = []
        target_real_ = []
        target_pseudo_ = []
        ps_label = []
        gt_label = []
        w_private_shared = []
        self.lr_scheduler.step()
        for i in range(self.args.iter_per_epoch):
            data_train_source, label_train_source = next(self.train_source_iter)
            data_train_target, label_train_target = next(self.train_target_iter)

            data_train_source = data_train_source.cuda() if tr.cuda.is_available() else data_train_source
            label_train_source = label_train_source.cuda() if tr.cuda.is_available() else label_train_source
            data_train_target = data_train_target.cuda() if tr.cuda.is_available() else data_train_target
            label_train_target = label_train_target.cuda() if tr.cuda.is_available() else label_train_target

            output = self.net(data_train_source, data_train_target)
            cs_source = output['cs']['source']
            cs_target= output['cs']['target']



            feature_source_private = output['feat']['source']['private']
            feature_source_shared = output['feat']['source']['shared']
            feature_source_fusion = output['feat']['source']['fusion']
            feature_source_local = output['feat']['source']['local']



            feature_target_private = output['feat']['target']['private']
            feature_target_shared = output['feat']['target']['shared']
            feature_target_fusion = output['feat']['target']['fusion']
            feature_target_local = output['feat']['target']['local']



            pred_source_private = output['logit']['source']
            pred_target_private = output['logit']['target']
            pred_source_shared = output['logit']['commom'][:, 0]
            pred_target_shared = output['logit']['commom'][:, 1]

            logit_source_private = tr.softmax(pred_source_private, dim=-1)
            logit_target_private = tr.softmax(pred_target_private, dim=-1)
            logit_source_shared = tr.softmax(pred_source_shared, dim=-1)
            logit_target_shared = tr.softmax(pred_target_shared, dim=-1)




            with tr.no_grad():

                pred_weight_target_private = logit_target_private
                pred_weight_target_shared = logit_target_shared



                confidence_private, pred_pseudo_target_private = tr.max(pred_weight_target_private, dim=2)
                confidence_shared, pred_pseudo_target_shared = tr.max(pred_weight_target_shared, dim=1)

                logit_cat = tr.cat([pred_weight_target_private, pred_weight_target_shared.unsqueeze(1)], 1)
                confidence_fusion, pred_pseudo_target_fusion = tr.max(logit_cat, dim=2)



                most_reliable_indices = tr.argmax(confidence_fusion, dim=1)
                final_pseudo_target = pred_pseudo_target_fusion[tr.arange(self.args.batch_size), most_reliable_indices]
                final_confi_target = confidence_fusion[tr.arange(self.args.batch_size), most_reliable_indices]

                k = math.ceil((epoch+1)/self.args.epoch*self.args.batch_size)
                _, top_indices = tr.topk(final_confi_target, k)
                confi_mask = tr.zeros_like(final_confi_target, dtype=tr.bool)
                confi_mask[top_indices] = True

                pseudo_label_target = final_pseudo_target[confi_mask]


                gt_label_target = label_train_target##[confi_mask]
                pseudo_label_target_all = final_pseudo_target



            cs_target = cs_target[confi_mask,]
            B1, N, D = cs_source.shape
            B2, _, _ = cs_target.shape

            loss_fcgcl_intra = fcgcl_intra_loss(cs_source, cs_target, label_train_source, pseudo_label_target)
            loss_fcgcl_inter = fcgcl_inter_loss(cs_source, cs_target, label_train_source, pseudo_label_target)
            loss_fcgcl = 0.5 * loss_fcgcl_intra + 1 * loss_fcgcl_inter


            ## Use MMD metric
            # mmd_w = calculate_lambda_increase(epoch)
            # loss_lsfa = mmd_w*tr.sum(tr.stack(
            #     [self.mmd_loss(feature_source_local[:, k], feature_target_local[:, k]) for k in range(self.n_sensor)],
            #     dim=0)) / (self.n_sensor * 2)
            # loss_gsfa = mmd_w*self.mmd_loss(feature_source_fusion, feature_target_fusion)/2
            # loss_spfa = mmd_w*tr.sum(
            #     tr.stack([self.mmd_loss(feature_source_private[:, k], feature_target_private[:, k]) for k in
            #               range(self.n_sensor)], dim=0)) / (self.n_sensor * 2)

            ## Use LMMD metric
            loss_lsfa = tr.sum(tr.stack([self.lmmd_loss(feature_source_local[:, k],
                                                        feature_target_local[:, k], label_train_source,
                                                        logit_target_shared, epoch) for k in range(self.n_sensor)],
                                        dim=0)) / (
                                self.n_sensor * 2)
            loss_gsfa = self.lmmd_loss(feature_source_fusion, feature_target_fusion, label_train_source,
                                       logit_target_shared, epoch) / 2
            loss_spfa = tr.sum(tr.stack([self.lmmd_loss(feature_source_private[:, k],
                                                        feature_target_private[:, k], label_train_source,
                                                        logit_target_shared, epoch) for k in range(self.n_sensor)],
                                        dim=0)) / (
                                self.n_sensor * 2)


            loss_ssfa = 1 * loss_lsfa + 1 * loss_gsfa

            club_loss = self.club_learning_loss(feature_source_shared, feature_source_private,
                                                            feature_target_shared, feature_target_private)

            self.club_optim.zero_grad()
            club_loss.backward()
            self.club_optim.step()

            loss_sepa = self.separation_loss(feature_source_shared, feature_source_private,
                                                       feature_target_shared, feature_target_private)


            prediction = (self.net.w[:self.n_sensor].view(1, self.n_sensor, 1) * logit_source_private).sum(dim=1) + \
                             self.net.w[-1] * logit_source_shared

            sce_loss_private = [self.loss_function(pred_source_private[:, k], label_train_source) for k in range(self.n_sensor)]
            sce_loss_private = tr.stack(sce_loss_private, dim=0)
            sce_loss_shared = self.loss_function(pred_source_shared, label_train_source)
            sce_loss = (tr.sum(sce_loss_private) + sce_loss_shared) / (self.n_sensor + 1)



            with (tr.no_grad()):
                w = [tr.mean(confidence_private[: ,k]) for k in range(self.n_sensor)]
                w.append(tr.mean(confidence_shared))
                w = tr.stack(w, 0)

            loss = sce_loss + loss_fcgcl + 1 * (
                        loss_ssfa + loss_spfa) + self.belta * loss_sepa

            # loss = sce_loss
            self.optim.zero_grad()
            loss.backward()
            tr.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=3.0)  # 关键！
            self.optim.step()

            loss_list.append(loss)
            w_private_shared.append(w.clone())
            ps_label.extend(pseudo_label_target_all)
            gt_label.extend(gt_label_target)
            real_.append(label_train_source)
            loss_ = loss_ + loss.item()
            prediction_.append(prediction)
            target_real_.append(label_train_target)
        prediction_ = tr.cat(prediction_, 0)


        for i in range(len(w_private_shared)):
            # 检测并替换 inf 为 0
            w_private_shared[i][tr.isinf(w_private_shared[i])] = 0.0
        w_private_shared = tr.stack(w_private_shared, dim=0)
        w_epoch = tr.sum(w_private_shared, 0)
        w_epoch = w_epoch/tr.sum(w_epoch)
        self.net.w = w_epoch
        real_ = tr.cat(real_, 0)
        prediction_ = tr.argmax(prediction_, -1)
        accu, _ = self.accu_(prediction_, real_)
        loss_ = loss_ / (self.args.batch_size*self.args.iter_per_epoch)
        pseudo_label_accu = calculate_pseudo_accuracy(tr.stack(ps_label), tr.stack(gt_label))
        return loss_, accu, pseudo_label_accu, w_epoch

    def Train_model(self):
        epoch = self.args.epoch
        cross_accu = 0
        test_accu_ = []
        prediction_ = []
        real_ = []
        iter_train = 0
        cms = []


        for i in range(epoch):
            time0 = time.time()
            loss, accu_source_train, pseudo_label_accu, w_epoch = self.Train_batch(i)
            accu_source_val, prediction_fea_source, rea, feature_private_source, feature_shared_source, feature_fusion_source = self.Cross_validation()

            if accu_source_val > cross_accu:
                cross_accu = accu_source_val
            target_test_accu, macro_pre, macro_rec, macro_f1, real_num, prediction, prediction_fea_target, real, cm, prediction_fea_shared_target, prediction_fea_private_target, feature_private_target, feature_shared_target, feature_fusion_target = self.Prediction(i)

            print(
                'In the {}th epoch, Loss, source train, source valid are {}, {}%, {}%. \n'
                'The target test acc, pre, rec, and f1 are {}({})%, {}%, {}%, {}%. '
                'The pseudo acc of target train is {}'.format(i, loss, np.round(accu_source_train, 3),
                                                              np.round(accu_source_val, 3),
                                                              np.round(target_test_accu, 3), np.round(real_num, 3),
                                                              np.round(macro_pre, 3),
                                                              np.round(macro_rec, 3),
                                                              np.round(macro_f1, 3),
                                                              np.round(pseudo_label_accu, 3)))


            test_accu_.append(target_test_accu)
            prediction_.append(prediction)
            real_.append(real)
            cm_tensor = tr.from_numpy(cm)  # NumPy数组 → PyTorch张量
            cms.append(cm_tensor)  # 正确：添加张量


    def Cross_validation(self):
        self.net.eval()
        prediction_fea = []
        real_ = []
        feature_private = []
        feature_shared = []
        feature_fusion = []
        for data_valid_source, label_valid_source in self.valid_source:

            data_valid_source = data_valid_source.cuda() if tr.cuda.is_available() else data_valid_source

            real_.append(label_valid_source)
            output = self.net(data_valid_source, Source_only=True)
            prediction = output['logit']['final']

            private_feature = output['feat']['private']
            shared_feature = output['feat']['shared']
            fusion_feature = output['feat']['fusion']

            prediction_fea.append(prediction.detach().cpu())

            feature_private.append(private_feature.detach().cpu())
            feature_shared.append(shared_feature.detach().cpu())
            feature_fusion.append(fusion_feature.detach().cpu())
        prediction_fea = tr.cat(prediction_fea, 0)
        feature_private = tr.cat(feature_private, 0)
        feature_shared = tr.cat(feature_shared, 0)
        feature_fusion = tr.cat(feature_fusion, 0)
        real_ = tr.cat(real_, 0)

        prediction_ = tr.argmax(prediction_fea, -1)

        accu, _ = self.accu_(prediction_, real_)
        # print(accu)
        return accu, prediction_fea, real_, feature_private, feature_shared, feature_fusion

    def Prediction(self, epoch):
        '''
        This is to predict the results for testing dataset
        :return:
        '''
        self.net.eval()
        prediction_fea = []
        prediction_fea_shared = []
        prediction_fea_private = []
        feature_private = []
        feature_shared = []
        feature_fusion = []
        source_edge_total = []
        target_edge_total = []
        real_ = []
        for data_valid_target, label_valid_target in self.valid_target:
            data_valid_target = data_valid_target.cuda() if tr.cuda.is_available() else data_valid_target

            real_.append(label_valid_target)
            with tr.no_grad():
                output = self.net(data_valid_target, Source_only=True)
                edge_weight = output['edge_matrix_source']


            prediction = output['logit']['final']
            prediction_shared = output['logit']['shared']
            prediction_private = output['logit']['private']

            private_feature = output['feat']['private']
            shared_feature = output['feat']['shared']
            fusion_feature = output['feat']['fusion']


            prediction_fea.append(prediction.detach().cpu())
            prediction_fea_shared.append(prediction_shared.detach().cpu())
            prediction_fea_private.append(prediction_private.detach().cpu())

            target_edge_total.append(edge_weight.detach().cpu())

            feature_private.append(private_feature.detach().cpu())
            feature_shared.append(shared_feature.detach().cpu())
            feature_fusion.append(fusion_feature.detach().cpu())
        prediction_fea = tr.cat(prediction_fea, 0)
        prediction_fea_shared = tr.cat(prediction_fea_shared, 0)
        prediction_fea_private = tr.cat(prediction_fea_private, 0)
        feature_private = tr.cat(feature_private, 0)
        feature_shared = tr.cat(feature_shared, 0)
        feature_fusion = tr.cat(feature_fusion, 0)
        target_edge_total = tr.cat(target_edge_total, 0)
        real_ = tr.cat(real_, 0)


        prediction_ = tr.argmax(prediction_fea, -1)
        precision, _, f1, _ = precision_recall_fscore_support(real_.numpy(), prediction_.numpy(),
                                                                   labels=range(self.args.n_class), average=None)
        cm = confusion_matrix(real_.numpy(), prediction_.numpy())
        macro_pre = precision.mean() * 100
        # macro_rec = recall.mean() * 100
        macro_f1 = f1.mean() * 100
        accu, real_num = self.accu_(prediction_, real_)
        macro_rec = self.calculate_macro_recall(real_, prediction_)
        macro_rec = macro_rec*100
        return accu, macro_pre, macro_rec, macro_f1, real_num, prediction_, prediction_fea, real_, cm, prediction_fea_shared, prediction_fea_private, feature_private, feature_shared, feature_fusion


    def accu_(self, predicted, real):
        num = predicted.size(0)
        real_num = 0
        for i in range(num):
            if predicted[i] == real[i]:
                real_num+=1
        return 100*real_num/num, real_num

    def calculate_macro_recall(self, true_labels, pred_labels):
        # 1. 统一数据类型为numpy数组（兼容张量/列表）
        if isinstance(true_labels, tr.Tensor):
            true = true_labels.cpu().numpy()
        else:
            true = np.array(true_labels)

        if isinstance(pred_labels, tr.Tensor):
            pred = pred_labels.cpu().numpy()
        else:
            pred = np.array(pred_labels)

        # 2. 自动识别所有出现的类别（按升序排列）
        labels = np.unique(np.concatenate([true, pred]))

        # 3. 计算混淆矩阵
        cm = confusion_matrix(true, pred, labels=labels)

        # 4. 逐类别计算Recall
        recall_per_class = {}
        for i, cls in enumerate(labels):
            TP = cm[i, i]  # 真阳性：预测和真实都是当前类别
            FN = cm[i, :].sum() - TP  # 假阴性：真实是当前类别但预测错误
            # 避免除以0（无该类别真实样本时召回率为0）
            recall = TP / (TP + FN) if (TP + FN) != 0 else 0.0
            recall_per_class[cls] = round(recall, 4)

        # 5. 计算macro-recall（所有类别召回率的算术平均）
        macro_rec = np.mean(list(recall_per_class.values()))

        return macro_rec


if __name__ == '__main__':
    from Model.args import args

    args = args()

    def args_config(args):
        args.data_dir = './DATA/BJTU_DATA'
        args.data_name = 'BJTU'
        args.work_condition = ['WC6', 'WC9'] ## Corresponding to Task B7 in the paper (60Hz/+10kN→60Hz/-10kN)
        args.sensor_channel = {'vib': 1, 'Cur': 1, 'Acou': 1}
        args.n_class = 5
        args.sample_num_per_class = 200
        args.signal_length = 1024
        args.lr = 1e-3
        args.belta = 0.3
        args.sensor_num = 3
        args.batch_size = 50
        args.seed = 42
        args.feature_dim_half = 128
        args.iter_per_epoch = 14
        args.gamma = 0.1
        args.normlizetype = 'mean-std'
        args.steps = [75, 125, 175]
        args.epoch = 200

        return args

    args = args_config(args)

    set_seed(args.seed)
    train = Train(args)
    train.Train_model()
