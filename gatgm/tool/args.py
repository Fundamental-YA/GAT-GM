from argparse import ArgumentParser, Namespace
import torch
from .tool import mkdir  # Assuming 'tool.py' has mkdir, if not, import from utils
import glob
import os

def add_train_argument(p):
    p.add_argument('--data_path',type=str,
                   help='The path of input CSV file.')
    p.add_argument('--save_path',type=str,default='model_save',
                   help='The path to save output model.pt.,default is "model_save/"')
    p.add_argument('--log_path',type=str,default='log',
                   help='The dir of output log file.')
    p.add_argument('--dataset_type',type=str,choices=['classification', 'regression'],
                   help='The type of dataset.')
    p.add_argument('--is_multitask',type=int,default=0,
                   help='Whether the dataset is multi-task. 0:no  1:yes.')
    p.add_argument('--task_num',type=int,default=1,
                   help='The number of task in multi-task training.')
    p.add_argument('--split_type',type=str,choices=['random', 'scaffold'],default='random',
                   help='The type of data splitting.')
    p.add_argument('--split_ratio',type=float,nargs=3,default=[0.8,0.1,0.1],
                   help='The ratio of data splitting.[train,valid,test]')
    p.add_argument('--val_path',type=str,
                   help='The path of excess validation data.')
    p.add_argument('--test_path',type=str,
                   help='The path of excess testing data.')
    p.add_argument('--seed',type=int,default=0,
                   help='The random seed of model. Using in splitting data.')
    p.add_argument('--num_folds',type=int,default=1,
                   help='The number of folds in cross validation.')
    p.add_argument('--metric',type=str,choices=['auc', 'prc-auc', 'rmse'],default=None,
                   help='The metric of data evaluation.')
    p.add_argument('--epochs',type=int,default=30,
                   help='The number of epochs.')
    p.add_argument('--patience', type=int, default=10, 
                   help='Number of epochs to wait for improvement before stopping.')
    p.add_argument('--batch_size',type=int,default=50,
                   help='The size of batch.')
    p.add_argument('--fp_type',type=str,choices=['morgan','mixed'],default='mixed',
                   help='The type of fingerprint. morgan or mixed.')
    p.add_argument('--use_3d_features', action='store_true',
                   help='Enable 3D features extraction and usage in GAT.')
    p.add_argument('--edge_dim', type=int, default=20,
                   help='Dimension of edge features for 3D in GAT.')
    '''
    p.add_argument('--gat_scale', type=float, default=0.5,
                   help='Scale factor for GAT and FPN fusion.')
    '''
    # ===== RDKit =====
    p.add_argument('--rdkit_threads', type=int, default=0,
                   help='Number of threads for RDKit ETKDGv3. Default is 0 (auto-detect). Set to 1 on servers to avoid deadlock.')
    p.add_argument('--rdkit_seed', type=int, default=42,
                   help='Random seed for RDKit 3D conformation generation. Default is 42.')
    # ===== 3DCache parameters =====
    p.add_argument('--cache_dir', type=str, default='3d_cache',
                   help='Directory to store 3D feature caches.')
    p.add_argument('--cache_share', action='store_true',
                   help='If set, do not append dataset name to the cache directory.')
    # ===== GAT parameters =====
    p.add_argument('--nhid', type=int, default=64,
                   help='Hidden size of GAT attention heads.')
    p.add_argument('--nheads', type=int, default=4,
                   help='Number of attention heads in GAT.')
    p.add_argument('--dropout_gat', type=float, default=0.1,
                   help='Dropout rate for GAT layers.')

    # ===== FPN parameters =====
    p.add_argument('--fp_2_dim', type=int, default=256,
                   help='Hidden dim after first FPN layer.')
    p.add_argument('--dropout', type=float, default=0.1,
                   help='Dropout rate for FPN part.')

    # ===== Fusion mode =====
    p.add_argument('--fusion_mode', type=str,
                   choices=['fpn_only', 'gat_only', 'linear', 'gate', 'concat'],
                   default='concat',
                   help='Fusion strategy: fpn_only / gat_only / linear / gate / concat')
    
    p.add_argument('--fusion_alpha', type=float, default=0.5,
                   help='Alpha for linear fusion (used only when fusion_mode=linear)')
    p.add_argument('--fusion_heads', type=int, default=4,
                   help='(Reserved)')
    p.add_argument('--fusion_dropout', type=float, default=None,
                   help='Dropout for modality fusion module. If None, use args.dropout')
    
    # ===== Shared model size =====
    p.add_argument('--hidden_size', type=int, default=256,
                   help='Hidden size used across GAT/FPN/FFN.')
    '''
    # ===== labels comparation ======
    p.add_argument('--use_label_corr', action='store_true',
                    help='Enable label correlation regularization for multi-task learning.')
    p.add_argument('--lambda_corr', type=float, default=0.1,
                    help='Weight for label correlation loss (default: 0.1).')
    '''
    p.add_argument('--train_each_label', action='store_true',
                   help='If set, train each label separately (single-task per label) instead of joint multi-task training.')

    #===== Set train =====
    p.add_argument('--init_lr', type=float, default=1e-4,
               help='Initial learning rate for NoamLR.')
    p.add_argument('--double_div_mask', type=lambda x: (str(x).lower() == 'true'), default=True,
               help='Whether to apply the extra division by mask.sum() in epoch_train loss (default: True).')
    p.add_argument('--max_lr', type=float, default=1e-3,
                help='Maximum learning rate for NoamLR.')
    p.add_argument('--final_lr', type=float, default=1e-4,
                help='Final learning rate for NoamLR.')
    p.add_argument('--warmup_epochs', type=float, default=2.0,
                help='Number of warmup epochs for NoamLR.')
    p.add_argument('--num_lrs', type=int, default=1,
                help='Number of learning rate schedules (usually 1).')
    p.add_argument('--cuda', type=lambda x: (str(x).lower() == 'true'), default=None,
                help='Whether to use CUDA. Default: auto-detect. Set to true/false to force.')

'''
def add_reinforce_argument(p):
    add_train_argument(p)
    p.add_argument('--teacher_paths', type=str, nargs='+', default=None,
                   help='List of model.pt paths for teacher models.')
    p.add_argument('--teacher_dir', type=str, default=None,
                   help='Directory containing teacher model.pt files.')
    p.add_argument('--val_scores_path', type=str, default=None,
                   help='Optional path to pre-calculated validation scores matrix.')
    p.add_argument('--alpha', type=float, default=0.5,
                   help='Weight for hard loss vs soft loss. Loss = alpha * Hard + (1-alpha) * Soft.')
    p.add_argument('--weight_temperature', type=float, default=1.0,
                   help='Temperature for softmax. High values (e.g., 1.0 or 2.0) smooth weights for small datasets.')
'''

def add_predict_argument(p):
    p.add_argument('--predict_path', type=str,
                   help='The path of input CSV file to predict.')
    p.add_argument('--result_path', type=str,default='result.txt',
                   help='The path of output CSV file.')
    p.add_argument('--model_path', type=str,
                   help='The path of model.pt.')
    p.add_argument('--batch_size', type=int,default=50,
                   help='The size of batch.')

'''
def add_hyper_argument(p):
    p.add_argument('--search_num', type=int,default=10,
                   help='The number of hyperparameters searching.')
'''

def add_interfp_argument(p):
    p.add_argument('--log_path', type=str,default='log',
                   help='The path of log file.')

def add_intergraph_argument(p):
    p.add_argument('--predict_path', type=str,
                   help='The path of input CSV file to predict.')
    p.add_argument('--figure_path', type=str,default='figure',
                   help='The path of output figure file.')
    p.add_argument('--model_path', type=str,
                   help='The path of model.pt.')
    p.add_argument('--batch_size', type=int,default=50,
                   help='The size of batch.')

def set_train_argument():
    p = ArgumentParser()
    add_train_argument(p)
    args = p.parse_args()
    
    assert args.data_path
    assert args.dataset_type
    
    mkdir(args.save_path)
    
    if args.metric is None:
        if args.dataset_type == 'classification':
            args.metric = 'auc'
        elif args.dataset_type == 'regression':
            args.metric = 'rmse'

    if args.dataset_type == 'classification' and args.metric not in ['auc', 'prc-auc']:
        raise ValueError('Metric or data_type is error.')
    if args.dataset_type == 'regression' and args.metric not in ['rmse']:
        raise ValueError('Metric or data_type is error.')
    if args.fp_type not in ['mixed','morgan']:
        raise ValueError('Fingerprint type is error.')

    if args.cuda is None:
        args.cuda = torch.cuda.is_available()
    
    return args

"""
def set_reinforce_argument():
    p = ArgumentParser()
    add_reinforce_argument(p)
    args = p.parse_args()
    
    assert args.data_path
    assert args.dataset_type

    # 自动解析目录中的 pt 文件
    if args.teacher_dir:
        # 支持递归查找子目录下的 model.pt 或根目录下的所有 .pt 文件
        pt_files = sorted(glob.glob(os.path.join(args.teacher_dir, '**', '*.pt'), recursive=True))
        if not pt_files:
            # 如果没查到子目录，尝试匹配当前目录下所有的 .pt
            pt_files = sorted(glob.glob(os.path.join(args.teacher_dir, '*.pt')))
        args.teacher_paths = pt_files

    assert args.teacher_paths and len(args.teacher_paths) > 0, "No teacher .pt files found in teacher_paths or teacher_dir!"
    
    mkdir(args.save_path)
    
    if args.metric is None:
        if args.dataset_type == 'classification':
            args.metric = 'auc'
        elif args.dataset_type == 'regression':
            args.metric = 'rmse'

    args.cuda = torch.cuda.is_available()
    args.init_lr = 5e-5  # 微调阶段使用较小 LR
    args.max_lr = 5e-5
    args.final_lr = 1e-5
    args.warmup_epochs = 1.0
    args.num_lrs = 1
    
    return args
"""

def set_predict_argument():
    p = ArgumentParser()
    add_predict_argument(p)
    args = p.parse_args()
    
    assert args.predict_path
    assert args.model_path
    
    args.cuda = torch.cuda.is_available()
    
    mkdir(args.result_path, isdir = False)
    
    return args

"""
def set_hyper_argument():
    p = ArgumentParser()
    add_train_argument(p)
    add_hyper_argument(p)
    args = p.parse_args()
    
    assert args.data_path
    assert args.dataset_type
    
    mkdir(args.save_path)
    
    if args.metric is None:
        if args.dataset_type == 'classification':
            args.metric = 'auc'
        elif args.dataset_type == 'regression':
            args.metric = 'rmse'

    if args.dataset_type == 'classification' and args.metric not in ['auc', 'prc-auc']:
        raise ValueError('Metric or data_type is error.')
    if args.dataset_type == 'regression' and args.metric not in ['rmse']:
        raise ValueError('Metric or data_type is error.')
    if args.fp_type not in ['mixed','morgan']:
        raise ValueError('Fingerprint type is error.')

    args.cuda = torch.cuda.is_available()
    args.init_lr = 1e-4
    args.max_lr = 1e-3
    args.final_lr = 1e-4
    args.warmup_epochs = 2.0
    args.num_lrs = 1
    args.search_now = 0
    
    return args
"""

def set_interfp_argument():
    p = ArgumentParser()
    add_predict_argument(p)
    add_interfp_argument(p)
    args = p.parse_args()
    
    assert args.predict_path
    assert args.model_path
    
    args.cuda = torch.cuda.is_available()
    args.fp_changebit = 0
    
    mkdir(args.result_path, isdir = False)
    
    return args

def set_intergraph_argument():
    p = ArgumentParser()
    add_intergraph_argument(p)
    args = p.parse_args()
    
    
    assert args.predict_path
    assert args.model_path
    
    args.cuda = torch.cuda.is_available()
    args.inter_graph = 1
    
    mkdir(args.figure_path, isdir = True)
    
    return args