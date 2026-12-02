import optuna
import numpy as np
import torch
import gc
from argparse import Namespace
from gatgm.train import fold_train
from gatgm.tool import set_log, mkdir
import os
from pathlib import Path

DATA_PATH = "data/bbbp.csv"
DATASET_TYPE="classification"   # classification / regression
METRIC="auc"                    # auc/rmse / prc-auc
SPLIT_TYPE="scaffold"           # random / scaffold
N_TRIALS=30                     # 20~50
IS_MULTITASK=0                  # 0/1
TASK_NUM=1                      # task number
R_SEED=7
FUMO="concat"                   #gate / linear / concat
data_name=Path(DATA_PATH).stem

def objective(trial):

    # ---------- 1. 搜索空间 ----------
    args = Namespace(
        # 数据与任务
        data_path=DATA_PATH,
        val_path=None,
        test_path=None,
        save_path=f"bayes_trials/{data_name}_{SPLIT_TYPE[0]}_{FUMO[0]}_{R_SEED}/trial_{trial.number}",
        dataset_type=DATASET_TYPE,
        metric=METRIC,
        split_type=SPLIT_TYPE,
        split_ratio=[0.8, 0.1, 0.1],
        is_multitask=IS_MULTITASK,
        task_num=TASK_NUM,

        fusion_mode=FUMO,

        # ----- 贝叶斯参数 -----
        dropout = trial.suggest_float("dropout", 0.05, 0.4),
        dropout_gat = trial.suggest_float("dropout_gat", 0.05, 0.3),
        nheads = trial.suggest_categorical("nheads", [2, 4, 8]),
        hidden_size = trial.suggest_categorical("hidden_size", [200, 300, 400]),
        fp_2_dim = trial.suggest_categorical("fp_2_dim", [128, 256, 512]),
        fusion_alpha = trial.suggest_float("fusion_alpha", 0.0, 1.0),
        fusion_dropout = trial.suggest_float("fusion_dropout", 0.05, 0.4),



        # 学习率
        init_lr = trial.suggest_float("init_lr", 1e-5, 1e-3, log=True),
        max_lr  = trial.suggest_float("max_lr",  1e-4, 5e-3, log=True),
        final_lr= trial.suggest_float("final_lr",1e-6, 1e-4, log=True),
        
        # 固定参数
        batch_size=32,
        epochs=200,
        patience=8,
        warmup_epochs=2,
        num_lrs=1,
        num_folds=1,
        seed=R_SEED,
        cuda=torch.cuda.is_available(),
        use_3d_features=True,
        fp_type="mixed",
        train_each_label=False,
    )
    
    mkdir(args.save_path)
    log = set_log(f"bayes_trial_{trial.number}", args.save_path)
    
    try:
        # 2. 调用训练
        # 验证集，不是测试集
        test_score, val_score = fold_train(args, log)

        metric = np.nanmean(val_score)
        
        # 回归 minimize，分类 maximize
        if args.dataset_type == "regression":
            return metric          # RMSE 越小越好
        else:
            return metric          # AUC 越大越好
            
    except Exception as e:
        log.error(f"Trial {trial.number} failed: {e}")
        # 给一个极差的值，让优化器避开
        return 0.0 if args.dataset_type != "regression" else 999.0
    finally:
        # 3. 清理显存
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    if DATASET_TYPE=="classification":
        direction = "maximize"
    elif DATASET_TYPE=="regression":
        direction = "minimize"

    study = optuna.create_study(
        direction=direction,
        study_name=f"GATGM_Bayes_{data_name}",
        # storage="sqlite:///bayes_opt.db",   # 可选，方便断点续跑
        # load_if_exists=True
    )
    
    study.optimize(objective, n_trials=N_TRIALS)
    
    print("Best params:", study.best_params)
    print("Best value:", study.best_value)
    mkdir("bayes_trials")

    log_text = (
        f"\n{data_name}_{SPLIT_TYPE[0]}_{FUMO[0]}_{R_SEED}\n"
        f"    Best params: {study.best_params}\n"
        f"    Best value: {study.best_value}\n"
    )
    with open(os.path.join("bayes_trials", "debug.log"), "a", encoding="utf-8") as f:
        f.write(log_text)