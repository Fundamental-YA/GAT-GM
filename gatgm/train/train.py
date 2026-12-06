from argparse import Namespace
from logging import Logger
import os
import csv
import numpy as np
import torch
import gc
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from utils import mkdir, get_task_name, load_data, split_data, get_label_scaler, get_loss, get_metric, save_model, NoamLR
from gatgm.tool.tool import load_model
from gatgm.model import FPGNN
from gatgm.data import MoleDataSet
from torch.utils.data import DataLoader
from time import sleep
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def process_rdkit_batch(raw_data, device, rdkit_imputer, rdkit_scaler):
    """轨1做填充归一化，轨2和轨3保持0/1状态拼接"""
    num_props = raw_data.shape[1] // 3
    

    track1_signal  = raw_data[:, :num_props]
    track2_failure = raw_data[:, num_props:2*num_props]
    track3_extreme = raw_data[:, 2*num_props:]
    

    imputed_t1 = rdkit_imputer.transform(track1_signal)
    normed_t1 = rdkit_scaler.transform(imputed_t1)
    

    final_features = np.concatenate([normed_t1, track2_failure, track3_extreme], axis=1)
    
    return torch.FloatTensor(final_features).to(device)

def epoch_train(model, data, loss_f, optimizer, scheduler, args, rdkit_imputer, rdkit_scaler):
    model.train()
    data.random_data(args.seed)
    loss_sum = 0.0
    n_samples = 0
    
    batch_size = args.batch_size
    for start_idx in range(0, len(data), batch_size):
        end_idx = min(start_idx + batch_size, len(data))
        batch_list = data[start_idx:end_idx]
        data_now = MoleDataSet(batch_list)   # 一次包装就够
        
        raw_rdkit = np.array(data_now.get_rdkit_2d())
        device = next(model.parameters()).device
        rdkit_batch_tensor = process_rdkit_batch(raw_rdkit, device, rdkit_imputer, rdkit_scaler)
        
        smile = data_now.smile()
        label = data_now.label()
        mask = torch.Tensor([[x is not None for x in tb] for tb in label])
        target = torch.Tensor([[0 if x is None else x for x in tb] for tb in label])
        
        if next(model.parameters()).is_cuda:
            mask, target = mask.cuda(), target.cuda()
        
        weight = torch.ones(target.shape)
        if args.cuda:
            weight = weight.cuda()
        
        model.zero_grad()
        
        fps = data_now.get_full_fps()
        if args.cuda:
            fps = fps.cuda()
        
        if hasattr(args, 'use_3d_features') and args.use_3d_features:
            edge_feats = data_now.get_edge_feats()
            pred = model(fps, data_now, edge_feat=edge_feats, rdkit_2d=rdkit_batch_tensor)   # 传 data_now
        else:
            pred = model(fps, data_now, rdkit_2d=rdkit_batch_tensor)
        
        
        # 1. 计算当前 batch 每个任务的有效样本数
        task_counts = mask.sum(dim=0) # [task_num]

        # 2. 计算任务权重：有效样本越少的任务，权重越高
        #  1e-5 防止除零， mean 归一化防止梯度爆炸
        task_weights = 1.0 / (task_counts + 1e-5)
        task_weights = task_weights / task_weights.mean() 

        # 3. 将任务权重应用到 Loss 
        # raw_loss: [batch, task_num]
        # task_weights: [task_num]
        loss = (loss_f(pred, target) * mask * task_weights.unsqueeze(0)).sum() / (mask.sum() + 1e-8)
        
        # loss = loss_f(pred, target) * weight * mask
        if getattr(args, 'double_div_mask', True):
            loss = loss.sum() / mask.sum()


        '''
        corr_loss = 0.0
        if getattr(args, 'use_label_corr', False) and pred.size(1) >= 2:
            both_mask = (mask[:, 0] * mask[:, 1]).bool() 
            if both_mask.sum() > 5:                     
                p = torch.sigmoid(pred[both_mask])
                corr_loss = (p[:, 0] * p[:, 1]).mean()
                # 正相关或其他任务：
                # corr_loss = F.cosine_similarity(p[:, 0:1], p[:, 1:2], dim=0).abs().mean()

            lambda_corr = getattr(args, 'lambda_corr', 0.1)
            loss = loss + lambda_corr * corr_loss
        '''

        loss_sum += loss.item() * len(smile)
        n_samples += len(smile)
        
        loss.backward()
        optimizer.step()
        if isinstance(scheduler, NoamLR):
            scheduler.step()
    
    if isinstance(scheduler, ExponentialLR):
        scheduler.step()
    return loss_sum / n_samples if n_samples > 0 else 0

def predict(model, data, batch_size, scaler, rdkit_imputer, rdkit_scaler):
    model.eval()
    pred = []
    data_total = len(data)
    
    for i in range(0, data_total, batch_size):
        data_now = MoleDataSet(data[i:i+batch_size])
        raw_rdkit = np.array(data_now.get_rdkit_2d())
        device = next(model.parameters()).device
        rdkit_batch_tensor = process_rdkit_batch(raw_rdkit, device, rdkit_imputer, rdkit_scaler)
        smile = data_now.smile()
        
        with torch.no_grad():
            if hasattr(model.args, 'use_3d_features') and model.args.use_3d_features:
                edge_feats = data_now.get_edge_feats()
                full_fps = data_now.get_full_fps()
                if next(model.parameters()).is_cuda:  # 统一 cuda 处理
                    full_fps = full_fps.cuda()
                batch_pred = model(full_fps, data_now, edge_feat=edge_feats, rdkit_2d=rdkit_batch_tensor)
            else:
                full_fps = data_now.get_full_fps()
                if next(model.parameters()).is_cuda:
                    full_fps = full_fps.cuda()
                batch_pred = model(full_fps, data_now, rdkit_2d=rdkit_batch_tensor)
        pred.append(batch_pred.cpu().numpy())
    
    return np.vstack(pred)

def compute_score(pred, label, metric_f, args, log, scaler=None, labels_scaled=False):
    info = log.info
    batch_size = args.batch_size
    task_num = args.task_num
    data_type = args.dataset_type
    
    if len(pred) == 0:
        return [float('nan')] * task_num
    
    pred_val = []
    label_val = []
    for i in range(task_num):
        pred_val_i = []
        label_val_i = []
        for j in range(len(pred)):
            if label[j][i] is not None:
                pred_val_i.append(pred[j][i])
                label_val_i.append(label[j][i])
        pred_val.append(pred_val_i)
        label_val.append(label_val_i)
    
    result = []
    for i in range(task_num):
        y_true = np.array(label_val[i], dtype=np.float64)
        y_pred = np.array(pred_val[i], dtype=np.float64)
        if data_type == "regression" and scaler is not None:
            mean, std = scaler
            y_pred =y_pred * std[i] + mean[i]
            if labels_scaled:
                y_true = y_true *std[i] +mean[i]


        # ==========过滤==========
        nan_mask = np.isnan(y_pred)
        nan_cnt = np.sum(nan_mask)
        if nan_cnt > 0:
            info(f"!!! Task {i}: found {nan_cnt} NaN in predictions, total samples {len(y_pred)}")
            nan_index = np.where(nan_mask)[0][:10] # 只打印前10个下标，避免刷屏
            info(f"Partial NaN sample indices: {nan_index.tolist()}")
            # 剔除NaN样本
            y_true = y_true[~nan_mask]
            y_pred = y_pred[~nan_mask]
            # 过滤后样本过少，无法计算AUC
            if len(y_true) < 2 or len(np.unique(y_true)) < 2:
                info(f"After remove NaN, insufficient samples for task {i}")
                result.append(float("nan"))
                continue

        if data_type == 'classification':
            # 现在判断条件改用清洗后的y_true/y_pred，不再使用原始数组
            if np.all(y_true == 0) or np.all(y_true == 1):
                info('Warning: All labels are 1 or 0.')
                result.append(float('nan'))
                continue
            if np.all(y_pred == 0) or np.all(y_pred == 1):
                info('Warning: All predictions are 1 or 0.')
                result.append(float('nan'))
                continue
        re = metric_f(y_true, y_pred)
        result.append(re)
    return result

def fold_train(args, log):
    info = log.info
    debug = log.debug

    debug('Start loading data')

    args.task_names = get_task_name(args.data_path)
    data = load_data(args.data_path, args)
    args.task_num = data.task_num()
    data_type = args.dataset_type
    if args.task_num > 1:
        args.is_multitask = 1

    debug(f'Splitting dataset with Seed = {args.seed}.')
    if args.val_path:
        val_data = load_data(args.val_path, args)
    if args.test_path:
        test_data = load_data(args.test_path, args)
    if args.val_path and args.test_path:
        train_data = data
    elif args.val_path:
        split_ratio = (args.split_ratio[0], 0, args.split_ratio[2])
        train_data, _, test_data = split_data(data, args.split_type, split_ratio, args.seed, log)
    elif args.test_path:
        split_ratio = (args.split_ratio[0], args.split_ratio[1], 0)
        train_data, val_data, _ = split_data(data, args.split_type, split_ratio, args.seed, log)
    else:
        train_data, val_data, test_data = split_data(data, args.split_type, args.split_ratio, args.seed, log)
    debug(f'Dataset size: {len(data)}    Train size: {len(train_data)}    Val size: {len(val_data)}    Test size: {len(test_data)}')

    # rdkit
    fold_imputer = SimpleImputer(strategy='median')
    fold_scaler = StandardScaler()

    train_raw_rdkit = np.array(train_data.get_rdkit_2d())
    num_props = train_raw_rdkit.shape[1] // 3
    train_track1 = train_raw_rdkit[:, :num_props]  # 第一轨
    
    train_imputed = fold_imputer.fit_transform(train_track1)
    fold_scaler.fit(train_imputed)

    if data_type == 'regression':
        label_scaler = get_label_scaler(train_data)
    else:
        label_scaler = None
    args.train_data_size = len(train_data)

    loss_f = get_loss(data_type, train_data=train_data)
    metric_f = get_metric(args.metric)

    original_task_names = list(args.task_names)
    original_task_num = args.task_num

    if getattr(args, 'train_each_label', False) and args.task_num > 1:
        import copy

        # 一个辅助函数，从 MoleDataSet 构造仅保留 idx-th 标签的单任务子集
        def make_single_label_dataset(dataset, idx):
            new_list = []
            for one in dataset.data:
                one_cp = copy.deepcopy(one)
                # 保证为单任务形式（长度为1 的 list），缺失值 None
                one_cp.label = [one.label[idx] if one.label is not None and len(one.label) > idx else None]
                new_list.append(one_cp)
            return MoleDataSet(new_list)

        info(f'Training each label separately: {original_task_names}')
        first_seed = args.seed
        fold_scores = [[] for _ in range(args.num_folds)]   # shape = (num_folds, task_num)

        for i, one_name in enumerate(original_task_names):
            info(f'---- Start training label {i}: {one_name} ----')
            clean_task_name = one_name.replace(' ', '-')

            for fold_num in range(args.num_folds):
                args.seed = first_seed + fold_num
                info(f'Seed {args.seed} (label {one_name})')

                # 每个 seed 重新做 split + 拟合 imputer/scaler
                debug(f'Splitting dataset with Seed = {args.seed}.')
                if args.val_path and args.test_path:
                    train_data = data
                elif args.val_path:
                    split_ratio = (args.split_ratio[0], 0, args.split_ratio[2])
                    train_data, _, test_data = split_data(data, args.split_type, split_ratio, args.seed, log)
                elif args.test_path:
                    split_ratio = (args.split_ratio[0], args.split_ratio[1], 0)
                    train_data, val_data, _ = split_data(data, args.split_type, split_ratio, args.seed, log)
                else:
                    train_data, val_data, test_data = split_data(data, args.split_type, args.split_ratio, args.seed, log)
                debug(f'Dataset size: {len(data)}    Train size: {len(train_data)}    Val size: {len(val_data)}    Test size: {len(test_data)}')

                fold_imputer = SimpleImputer(strategy='median')
                fold_scaler = StandardScaler()
                train_raw_rdkit = np.array(train_data.get_rdkit_2d())
                num_props = train_raw_rdkit.shape[1] // 3
                train_track1 = train_raw_rdkit[:, :num_props]
                train_imputed = fold_imputer.fit_transform(train_track1)
                fold_scaler.fit(train_imputed)

                args.train_data_size = len(train_data)
                loss_f = get_loss(data_type, train_data=train_data)   # reseed
                # metric_f y外层已经算好

                train_data_i = make_single_label_dataset(train_data, i)
                val_data_i = make_single_label_dataset(val_data, i)
                test_data_i = make_single_label_dataset(test_data, i)

                args.task_num = 1
                args.task_names = [one_name]
                args.is_multitask = 0

                if data_type == 'regression':
                    label_scaler_i = get_label_scaler(train_data_i)
                else:
                    label_scaler_i = None

                debug('Training Model')
                model = FPGNN(args)
                debug(model)
                if args.cuda:
                    model = model.to(torch.device("cuda"))

                optimizer = Adam(model.parameters(), lr=args.init_lr, weight_decay=1e-4)
                scheduler = NoamLR(optimizer=optimizer, warmup_epochs=[args.warmup_epochs],
                                   total_epochs=[args.epochs] * args.num_lrs,
                                   steps_per_epoch=args.train_data_size // args.batch_size,
                                   init_lr=[args.init_lr], max_lr=[args.max_lr], final_lr=[args.final_lr])
                if data_type == 'classification':
                    best_score = -float('inf')
                else:
                    best_score = float('inf')
                best_epoch = 0
                no_improvement_count = 0

                # dataset/label/Seed_xx/model.pt
                task_save_path = os.path.join(args.save_path, clean_task_name, f'Seed_{args.seed}')
                os.makedirs(task_save_path, exist_ok=True)
                model_save_file = os.path.join(task_save_path, 'model.pt')

                for epoch in range(args.epochs):
                    info(f'Epoch {epoch} (label {one_name})')

                    train_loss = epoch_train(model, train_data_i, loss_f, optimizer, scheduler, args, fold_imputer, fold_scaler)

                    train_pred = predict(model, train_data_i, args.batch_size, label_scaler_i, fold_imputer, fold_scaler)
                    train_label = train_data_i.label()
                    train_score = compute_score(
                        train_pred, train_label, metric_f, args, log,
                        scaler=label_scaler_i, labels_scaled=True
                        )

                    val_pred = predict(model, val_data_i, args.batch_size, label_scaler_i, fold_imputer, fold_scaler)
                    val_label = val_data_i.label()
                    val_score = compute_score(
                        val_pred, val_label, metric_f, args, log,
                        scaler=label_scaler_i, labels_scaled=False
                        )

                    print()
                    info(f'Train loss = {train_loss:.6f}')

                    ave_train_score = np.nanmean(train_score)
                    info(f'Train {args.metric} = {ave_train_score:.6f}')

                    ave_val_score = np.nanmean(val_score)
                    info(f'Validation {args.metric} = {ave_val_score:.6f}')

                    improved = False
                    if data_type == 'classification' and ave_val_score > best_score:
                        improved = True
                    elif data_type == 'regression' and ave_val_score < best_score:
                        improved = True

                    if improved:
                        best_score = ave_val_score
                        best_epoch = epoch
                        no_improvement_count = 0
                        save_model(model_save_file, model, label_scaler_i, args)
                    else:
                        no_improvement_count += 1
                        info(f'No improvement for {no_improvement_count}/{args.patience} epochs.')

                    if no_improvement_count >= args.patience:
                        info(f'Early stopping at epoch {epoch} for label {one_name}.')
                        break

                info(f'Best validation {args.metric} = {best_score:.6f} on epoch {best_epoch} for label {one_name}')

                if os.path.exists(model_save_file):
                    # 评估
                    model = load_model(model_save_file, args.cuda, log)
                    test_pred = predict(model, test_data_i, args.batch_size, label_scaler_i, fold_imputer, fold_scaler)
                    test_label = test_data_i.label()
                    test_score = compute_score(
                        test_pred, test_label, metric_f, args, log,
                        scaler=label_scaler_i, labels_scaled=False
                        )
                    score_value = test_score[0] if len(test_score) > 0 else float('nan')
                else:
                    if best_score == float('inf') or best_score == -float('inf'):
                        reason = " Validation metric = NaN | best_score not updated"
                    else:
                        reason = "Early Stopping | Unexcepted interruption occurred during saving."
                    info(f"[!Warning] {one_name} Seed {args.seed} file lost.{reason}")
                    score_value = float('nan')

                sleep(1)
                print()
                info(f'Seed {args.seed} : test {args.metric} (label {one_name}) = {score_value:.6f}')
                fold_scores[fold_num].append(score_value)

                # 清理
                if 'model' in locals():
                    del model
                torch.cuda.empty_cache()
                gc.collect()

        # 恢复args
        args.task_num = original_task_num
        args.task_names = original_task_names
        if args.task_num > 1:
            args.is_multitask = 1

        # 返回二维 folds × tasks
        return fold_scores

    debug('Training Model')
    model = FPGNN(args)
    debug(model)
    if args.cuda:
        model = model.to(torch.device("cuda"))
    save_model(os.path.join(args.save_path, 'model.pt'), model, label_scaler, args)

    optimizer = Adam(params=model.parameters(), lr=args.init_lr, weight_decay=1e-4)
    scheduler = NoamLR(optimizer=optimizer, warmup_epochs=[args.warmup_epochs], total_epochs=[args.epochs] * args.num_lrs,
                       steps_per_epoch=args.train_data_size // args.batch_size, init_lr=[args.init_lr], max_lr=[args.max_lr],
                       final_lr=[args.final_lr])
    if data_type == 'classification':
        best_score = -float('inf')
    else:
        best_score = float('inf')
    best_epoch = 0

    no_improvement_count = 0

    for epoch in range(args.epochs):
        info(f'Epoch {epoch}')

        train_loss = epoch_train(model, train_data, loss_f, optimizer, scheduler, args, fold_imputer, fold_scaler)

        train_pred = predict(model, train_data, args.batch_size, label_scaler, fold_imputer, fold_scaler)
        train_label = train_data.label()
        train_score = compute_score(
            train_pred, train_label, metric_f, args, log,
            scaler=label_scaler, labels_scaled=True
            )

        val_pred = predict(model, val_data, args.batch_size, label_scaler, fold_imputer, fold_scaler)
        val_label = val_data.label()
        val_score = compute_score(
            val_pred, val_label, metric_f, args, log,
            scaler=label_scaler, labels_scaled=False
            )

        print()
        info(f'Train loss = {train_loss:.6f}')

        ave_train_score = np.nanmean(train_score)

        info(f'Train {args.metric} = {ave_train_score:.6f}')

        ave_val_score = np.nanmean(val_score)
        info(f'Validation {args.metric} = {ave_val_score:.6f}')
        if args.task_num > 1:
            for one_name, one_score in zip(args.task_names, val_score):
                info(f'Validation {one_name} {args.metric} = {one_score:.6f}')

        improved = False
        if data_type == 'classification' and ave_val_score > best_score:
            improved = True
        elif data_type == 'regression' and ave_val_score < best_score:
            improved = True

        if improved:
            best_score = ave_val_score
            best_epoch = epoch
            no_improvement_count = 0
            save_model(os.path.join(args.save_path, 'model.pt'), model, label_scaler, args)
        else:
            no_improvement_count += 1
            info(f'No improvement for {no_improvement_count}/{args.patience} epochs.')

        if no_improvement_count >= args.patience:
            info(f'Early stopping at epoch {epoch} as validation {args.metric} did not improve for {args.patience} consecutive epochs.')
            break

    info(f'Best validation {args.metric} = {best_score:.6f} on epoch {best_epoch}')

    model = load_model(os.path.join(args.save_path, 'model.pt'), args.cuda, log)
    test_pred = predict(model, test_data, args.batch_size, label_scaler, fold_imputer, fold_scaler)
    test_label = test_data.label()
    test_score = compute_score(
        test_pred, test_label, metric_f, args, log,
        scaler=label_scaler, labels_scaled=False
        )

    ave_test_score = np.nanmean(test_score)

    sleep(1)
    print()

    info(f'Seed {args.seed} : test {args.metric} = {ave_test_score:.6f}')

    if args.task_num > 1:
        for one_name, one_score in zip(args.task_names, test_score):
            info(f'Task {one_name} {args.metric} = {one_score:.6f}')

    return test_score, best_score