from argparse import Namespace
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
from gatgm.data import GetPubChemFPs, create_graph, get_atom_features_dim, RDKIT_PROPS
import csv
import math
from torch.nn.utils.rnn import pad_sequence

atts_out = []

def rbf_expansion(distances, mu=torch.linspace(0, 15.0, 20), sigma=0.8):
    """ 距离矩阵转 20 维 RBF 特征 """
    # distances: [N, N], mu: [20]
    mu = mu.to(distances.device)
    diff = distances.unsqueeze(-1) - mu  # [N, N, 20]
    return torch.exp(-0.5 * (diff / sigma)**2)

class FPN(nn.Module):
    def __init__(self,args):
        super(FPN, self).__init__()
        self.fp_2_dim=args.fp_2_dim
        self.dropout_fpn = args.dropout
        self.cuda = args.cuda
        self.hidden_dim = args.hidden_size
        self.args = args
        if hasattr(args,'fp_type'):
            self.fp_type = args.fp_type
        else:
            self.fp_type = 'mixed'
        
        if self.fp_type == 'mixed':
            self.fp_dim = 1489
        else:
            self.fp_dim = 1024
        
        if hasattr(args,'fp_changebit'):
            self.fp_changebit = args.fp_changebit
        else:
            self.fp_changebit = None
        
        self.fc1=nn.Linear(self.fp_dim, self.fp_2_dim)
        self.act_func = nn.ReLU()
        self.fc2 = nn.Linear(self.fp_2_dim, self.hidden_dim)
        self.dropout = nn.Dropout(p=self.dropout_fpn)
    
    def forward(self, full_fps):
        # full_fps: [batch, fp_dim] 的 tensor，已在 cpu 或 cuda
        if self.fp_changebit is not None and self.fp_changebit != 0:
            full_fps = full_fps.clone()
            full_fps[:, self.fp_changebit-1] = 1.0

        x = self.fc1(full_fps)
        x = self.dropout(x)
        x = self.act_func(x)
        x = self.fc2(x)
        return x

class GATLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout_gnn, alpha, inter_graph, concat=True, edge_dim=22):
        super(GATLayer, self).__init__()
        self.dropout_gnn = dropout_gnn
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        # 注意力核心
        self.W = nn.Parameter(torch.zeros((in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.zeros((2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        # 可学习融合权重
        self.adj_weight = nn.Parameter(torch.tensor(1.0))
        self.geo_weight = nn.Parameter(torch.tensor(1.0))

        # 3D 边特征处理
        self.rbf_mu = torch.linspace(0, 15, 20)
        self.rbf_sigma = nn.Parameter(torch.tensor(0.6))
        self.cutoff_dist = nn.Parameter(torch.tensor(8.0))

        # RBF纯距离
        self.rbf_proj = nn.Linear(20, 32)

        # 连接性 + 其他结构信息
        self.connectivity_proj = nn.Linear(22, 32)   # 完整22维先投影

        # 距离与连接性的可学习融合
        self.distance_connect_fusion = nn.Sequential(
            nn.Linear(32 + 32, 64),   # RBF + Connectivity
            nn.LeakyReLU(alpha),
            nn.Linear(64, 1)          # 最终几何偏置
        )

        self.leakyrelu = nn.LeakyReLU(alpha)
        self.a_edge = nn.Parameter(torch.zeros((64, 1))) #fused (32+32)
        nn.init.xavier_uniform_(self.a_edge.data, gain=1.414)

    def _prepare_attentional_input(self, Wh):
        N = Wh.size(0)
        Wh_i = Wh.unsqueeze(1).expand(N, N, self.out_features)
        Wh_j = Wh.unsqueeze(0).expand(N, N, self.out_features)
        return torch.cat([Wh_i, Wh_j], dim=2)

    def forward(self, mole_out, adj, edge_feat=None):
        Wh = torch.mm(mole_out, self.W)
        N = Wh.size(0)
        a_input = self._prepare_attentional_input(Wh)
        e = torch.matmul(a_input, self.a).squeeze(2)

        if edge_feat is not None:
            edge_N = edge_feat.size(0)
            if edge_N != N:
                if edge_N > N:
                    edge_feat = edge_feat[:N, :N, :]
                else:
                    pad = N - edge_N
                    edge_feat = F.pad(edge_feat, (0, 0, 0, pad, 0, pad), value=0.0)

            # RBF
            dist = edge_feat[:, :, 16] * 15.0
            dist = torch.nan_to_num(dist, nan=0.0, posinf=15.0, neginf=0.0)
            rbf_feat = rbf_expansion(dist, mu=self.rbf_mu.to(dist.device), sigma=self.rbf_sigma)  # [N,N,20]
            rbf_emb = self.rbf_proj(rbf_feat)          # [N,N,32]

            # 边特征
            connect_emb = self.connectivity_proj(edge_feat)   # [N,N,22] -> [N,N,32]

            # 距离 + 连接性
            fused = torch.cat([rbf_emb, connect_emb], dim=-1)   # [N,N,64]
            edge_logits = torch.matmul(fused, self.a_edge).squeeze(-1)
            e = e + self.geo_weight * edge_logits

            dist_soft_gate = torch.sigmoid( (8.0 - dist) / 2.0 )
            e = e + torch.log(dist_soft_gate + 1e-8)

            # 远距离 cutoff
            cutoff_mask = (dist > self.cutoff_dist).float()
            e = e - 1e9 * cutoff_mask

        # Adj
        if adj is not None:
            adj_mask = adj.float() * self.adj_weight + (1 - adj.float()) * (-1e9)
            e = e + adj_mask

        # 注意力
        attention = self.leakyrelu(e)
        attention = F.softmax(attention, dim=1)
        attention = torch.clamp(attention, min=1e-6, max=1-1e-6)
        attention = attention / attention.sum(dim=1, keepdim=True)
        attention = F.dropout(attention, self.dropout_gnn, training=self.training)

        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime


class GATOne(nn.Module):
    def __init__(self, args):
        super(GATOne, self).__init__()
        
        # graph.py
        self.nfeat = get_atom_features_dim()          # 135
        self.nhid = args.hidden_size                  # 300
        self.atom_dim = args.hidden_size
        self.dropout_gnn = getattr(args, 'dropout_gat', 0.1)
        self.alpha = 0.2
        self.nheads = getattr(args, 'nheads', 4)
        self.edge_dim = 22
        
        self.dropout = nn.Dropout(p=self.dropout_gnn)

        # 多头，in = 135，out = nhid，concat
        self.attentions = nn.ModuleList([
            GATLayer(
                in_features=self.nfeat,      # 135
                out_features=self.nhid,      # 300
                dropout_gnn=self.dropout_gnn,
                alpha=self.alpha,
                inter_graph=getattr(args, 'inter_graph', None),
                concat=True,
                edge_dim=self.edge_dim
            )
            for _ in range(self.nheads)
        ])

        # out  in = nhid * nheads，out = atom_dim
        self.out_att = GATLayer(
            in_features=self.nhid * self.nheads,
            out_features=self.atom_dim,
            dropout_gnn=self.dropout_gnn,
            alpha=self.alpha,
            inter_graph=getattr(args, 'inter_graph', None),
            concat=False,
            edge_dim=self.edge_dim
        )

    def forward(self, mole_out, adj, edge_feat=None):
        mole_out = self.dropout(mole_out)
        mole_out = torch.cat([att(mole_out, adj, edge_feat=edge_feat) for att in self.attentions], dim=1)
        
        mole_out = self.dropout(mole_out)
        mole_out = nn.functional.elu(self.out_att(mole_out, adj, edge_feat=edge_feat))
        
        return mole_out

class GATEncoder(nn.Module):
    def __init__(self, args):
        super(GATEncoder, self).__init__()
        self.cuda = args.cuda
        self.args = args
        # 核心拓扑编码器
        self.encoder = GATOne(self.args) 
        
        # 3D 全局特征融合
        if getattr(args, 'use_3d_features', False):
            # 映射Token [Batch, 7, Hidden]
            self.global_proj = nn.Linear(1, args.hidden_size)
            nn.init.xavier_normal_(self.global_proj.weight)
            
            # Cross-Attention
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=args.hidden_size,
                num_heads=getattr(args, 'nheads', 4),
                dropout=args.dropout,
                batch_first=True
            )
            
            self.norm = nn.LayerNorm(args.hidden_size)
            # 0.4
            self.global_scale = nn.Parameter(torch.tensor(0.4)) 

    def forward(self, mols, smiles, edge_feat=None, global_3d=None):
        atom_feature, atom_index = mols.get_feature()
        device = next(self.parameters()).device 

        if self.cuda and device.type == 'cuda':
            atom_feature = atom_feature.to(device) 

        gat_outs = []
        node_features_list = []
        for i, one_smile in enumerate(smiles):
            current_graph = mols.graphs[i]
            # mol = current_graph.mol
            
            # 当前分子原子范围
            atom_start, atom_size = atom_index[i]
            one_feature = atom_feature[atom_start:atom_start + atom_size]

            # 邻接矩阵处理
            if current_graph.adj is not None:
                adj = current_graph.adj.to(device)
            else:
                adj = torch.zeros((atom_size, atom_size), device=device)

            # 边
            edge_feat_i = None
            if edge_feat is not None and isinstance(edge_feat, (list, tuple)) and i < len(edge_feat):
                edge_feat_tensor = edge_feat[i]
                if edge_feat_tensor is not None:
                    edge_feat_tensor = edge_feat_tensor.to(device)
                    
                    # 全零 X，正常 >
                    if torch.count_nonzero(edge_feat_tensor) == 0:
                        print("X", end="", flush=True) 
                    else:
                        print(">", end="", flush=True)
                    
                    # 对齐 重原子/氢原子
                    N_adj = adj.shape[0]
                    if edge_feat_tensor.shape[0] != N_adj:
                        if edge_feat_tensor.shape[0] > N_adj:
                            edge_feat_tensor = edge_feat_tensor[:N_adj, :N_adj, :]
                        else:
                            edge_feat_tensor = F.pad(edge_feat_tensor, 
                                                     (0, 0, 0, N_adj - edge_feat_tensor.shape[1], 
                                                      0, N_adj - edge_feat_tensor.shape[0]), 
                                                     value=0.0)
                    edge_feat_i = edge_feat_tensor
                else:
                    print("^", end="", flush=True) # 缺失 ^
            else:
                print("^", end="", flush=True)

            # GATOne (RBF, Connectivity Fusion, Soft-gate)
            gat_atoms_out = self.encoder(one_feature, adj, edge_feat=edge_feat_i)
            
            # 分子池化[1, Hidden]
            gat_out = gat_atoms_out.sum(dim=0) / atom_size
            gat_outs.append(gat_out)
            node_features_list.append(gat_atoms_out)
        
        # [Batch, Hidden]
        gat_outs = torch.stack(gat_outs, dim=0)

        padded_nodes = pad_sequence(node_features_list, batch_first=True, padding_value=0.0)
        
        # mask  True 0  Attention忽略
        # [Batch, Max_Atoms]
        lengths = torch.tensor([n.size(0) for n in node_features_list], device=device)
        max_len = padded_nodes.size(1)
        mask = torch.arange(max_len, device=device).expand(len(lengths), max_len) >= lengths.unsqueeze(1)
        
        # 3D Cross-Attention
        if global_3d is not None and hasattr(self, 'global_proj'):
            global_3d = global_3d.to(device) # [Batch, 7]
            
            # [Batch, 7, 1] -> [Batch, 7, Hidden]
            # 每个维度的 global_3d 现在都是一个独立向量
            global_seq = global_3d.unsqueeze(-1)
            global_tokens = self.global_proj(global_seq)
            
            # Cross-Attention
            # Query [Batch, 1, Hidden], Key/Value: [Batch, 7, Hidden]
            query = gat_outs.unsqueeze(1)
            attn_out, _ = self.cross_attn(query, global_tokens, global_tokens)
            
            # 残差连接与层归一化
            gat_outs = self.norm(gat_outs + attn_out.squeeze(1) * self.global_scale)

        return gat_outs,padded_nodes,mask

class GAT(nn.Module):
    def __init__(self,args):
        super(GAT,self).__init__()
        self.args = args
        self.encoder = GATEncoder(self.args)
        
    def forward(self, mole_data_set, edge_feat=None, global_3d=None):
        mol_batch = create_graph(mole_data_set.data, self.args)
        smiles = mole_data_set.smile()

        if global_3d is None:
            global_3d = mole_data_set.get_global_3d_feats() if hasattr(mole_data_set, 'get_global_3d_feats') else None

        gat_out = self.encoder.forward(mol_batch, smiles, edge_feat=edge_feat, global_3d=global_3d)
        return gat_out

'''
class EdgeEnhancedGATLayer(nn.Module):
    """
    边增强层
    """
    def __init__(self, in_features, out_features, edge_dim=22, alpha=0.2):
        super().__init__()
        self.W_node = nn.Linear(in_features, out_features, bias=False)
        self.W_edge = nn.Linear(edge_dim, out_features, bias=False) # 边增强映射
        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, h, adj, edge_attr):
        # h: [N, in_features], edge_attr: [N, N, edge_dim]
        Wh = self.W_node(h) # [N, out_features]
        N = Wh.size(0)

        # 边信息融入注意力输入
        Wh_i = Wh.repeat_interleave(N, dim=0)
        Wh_j = Wh.repeat(N, 1)
        
        # We * edge_attr
        if edge_attr is not None:
            We = self.W_edge(edge_attr.view(-1, edge_attr.size(-1))) # [N*N, out_features]
            # 注意力得分 a([Wh_i || Wh_j + We])
            a_input = torch.cat([Wh_i, Wh_j + We], dim=1) 
        else:
            a_input = torch.cat([Wh_i, Wh_j], dim=1)

        e = self.leakyrelu(torch.matmul(a_input, self.a).view(N, N))

        # 邻接矩阵掩码
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        
        return F.elu(torch.matmul(attention, Wh))
'''

class RDKitTrackFusion(nn.Module):
    def __init__(self, num_props, hidden_size, dropout=0.2):
        super().__init__()
        self.num_props = num_props
        
        # 主物理特征投影
        self.val_proj = nn.Linear(num_props, hidden_size)
        
        # 轨2和轨3直接映射成特征维度的条件门控和偏置
        self.gate_proj = nn.Linear(num_props * 2, hidden_size)
        self.bias_proj = nn.Linear(num_props * 2, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, rdkit_2d):
        # 切割
        t1_val = rdkit_2d[:, :self.num_props]
        # 轨2和轨3组合成状态指示矩阵 [Batch, num_props * 2]
        masks = rdkit_2d[:, self.num_props:] 

        h_val = self.val_proj(t1_val)

        condition_gate = torch.sigmoid(self.gate_proj(masks))
        condition_bias = self.bias_proj(masks)

        rdkit_h = h_val * condition_gate + condition_bias
        
        return self.layer_norm(self.dropout(rdkit_h))

class NodeLevelCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=4, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        
        # 多头交叉注意力
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, 
            num_heads=num_heads, 
            dropout=dropout,
            batch_first=True
        )
        
        self.norm = nn.LayerNorm(hidden_size)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(dropout)
        )

        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid()
        )

    def forward(self, global_query, node_keys, padding_mask=None):
        """
        global_query: FPN 或 RDKit 的特征 [Batch, hidden_size]
        node_keys: GAT 提取的未池化的原子特征 [Batch, Max_Atoms, hidden_size]
        padding_mask: 用于屏蔽补齐的假原子 [Batch, Max_Atoms] (True表示假原子)
        """
        # Query: [Batch, 1, hidden_size]
        q = global_query.unsqueeze(1) 
        # Key/Value: [Batch, Max_Atoms, hidden_size]
        k = node_keys
        v = node_keys
        
        # 让全局属性关注特定的原子
        attn_out, attn_weights = self.cross_attn(
            query=q, 
            key=k, 
            value=v, 
            key_padding_mask=padding_mask
        )
        
        # attn_out: [Batch, 1, hidden_size]
        context = attn_out.squeeze(1)
        
        # 门控将查寻到的原子上下文融入全局查询特征
        gate_weight = self.gate(torch.cat([global_query, context], dim=-1))
        fused = global_query + gate_weight * self.out_proj(context)
        
        return self.norm(fused)

class ModalityFusion(nn.Module):
    """支持 linear / gate / concat 三种融合"""
    def __init__(self, hidden_size, mode='gate', alpha=0.5, dropout=0.1):
        super().__init__()
        self.mode = mode
        self.alpha = alpha          # for linear mode

        if mode == 'gate':
            self.gate = nn.Sequential(
                nn.Linear(hidden_size * 3, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 3)
            )
            self.out_proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.Dropout(dropout)
            )
            self.norm = nn.LayerNorm(hidden_size)

        elif mode == 'concat':
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size * 3, hidden_size * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size * 2, hidden_size),
                nn.Dropout(dropout)
            )
            self.norm = nn.LayerNorm(hidden_size)

        # linear 模式不需要额外参数

    def forward(self, gat_h, fpn_h, rdkit_h):
        if self.mode == 'linear':
            # 对齐原来的写法：alpha * gat + (1-alpha)*0.5*(fpn + rdkit)
            return self.alpha * gat_h + (1 - self.alpha) * 0.5 * (fpn_h + rdkit_h)

        elif self.mode == 'gate':
            gates = torch.softmax(
                self.gate(torch.cat([gat_h, fpn_h, rdkit_h], dim=-1)), dim=-1
            )
            fused = (gates[:, 0:1] * gat_h +
                     gates[:, 1:2] * fpn_h +
                     gates[:, 2:3] * rdkit_h)
            fused = self.norm(fused + self.out_proj(fused))
            return fused

        elif self.mode == 'concat':
            fused = self.mlp(torch.cat([gat_h, fpn_h, rdkit_h], dim=-1))
            return self.norm(fused)

        else:
            raise ValueError(f"Unknown fusion mode: {self.mode}")

class ResidualBlock(nn.Module):
    """用于密集特征分类器的残差全连接块，防止多路融合特征发生过拟合或梯度消散"""
    def __init__(self, dim, dropout):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return x + self.fc(self.ln(x))

class FpgnnModel(nn.Module):
    def __init__(self,is_classif,cuda,dropout_fpn, args):
        super(FpgnnModel, self).__init__()
        # self.gat_scale = gat_scale
        self.is_classif = is_classif
        self.cuda = cuda
        self.dropout_fpn = dropout_fpn
        self.args = args
        
        num_props = len(RDKIT_PROPS)

        self.rdkit_track_fusion = RDKitTrackFusion(num_props, args.hidden_size, args.dropout)

        nheads = getattr(args, 'nheads', 4) # 4头
        
        # 两路独立的 Cross-Attention
        self.gat_cross_fpn = NodeLevelCrossAttention(args.hidden_size, num_heads=nheads, dropout=args.dropout)
        self.gat_cross_rdkit = NodeLevelCrossAttention(args.hidden_size, num_heads=nheads, dropout=args.dropout)

        fusion_dropout = getattr(args, 'fusion_dropout', None)
        if fusion_dropout is None:
            fusion_dropout = args.dropout

        self.modality_fusion = ModalityFusion(
            hidden_size=args.hidden_size,
            mode=getattr(args, 'fusion_mode', 'concat'),
            alpha=getattr(args, 'fusion_alpha', 0.5),
            dropout=fusion_dropout
        )


        # 占位，后面 create_ffn 会覆盖
        self.ffn = nn.Identity()
        
        if self.is_classif:
            self.sigmoid = nn.Sigmoid()


    def create_gat(self,args):
        self.encoder3 = GAT(args)
    
    def create_fpn(self,args):
        self.encoder2 = FPN(args)
    
    def create_scale(self,args):
        linear_dim = int(args.hidden_size)
        self.fc_gat = nn.Linear(linear_dim, linear_dim)
        self.fc_fpn = nn.Linear(linear_dim, linear_dim)
        self.act_func = nn.ReLU()

    def create_ffn(self, args):
        linear_dim = args.hidden_size
        self.ffn = nn.Sequential(
            nn.Linear(linear_dim, linear_dim),
            nn.ReLU(),
            ResidualBlock(linear_dim, self.dropout_fpn),
            nn.Linear(linear_dim, args.task_num)
        )
    
    def forward(self, fps, mole_data_set, edge_feat=None, global_3d=None, rdkit_2d=None):
        mode = getattr(self.args, 'fusion_mode', 'concat')

        if mode == 'fpn_only':
            fused_out = self.encoder2(fps)

        elif mode == 'gat_only':
            gat_h, _, _ = self.encoder3(
                mole_data_set, edge_feat=edge_feat, global_3d=global_3d
            )
            if hasattr(self, 'fc_gat'):
                gat_h = self.act_func(self.fc_gat(gat_h))
            fused_out = gat_h

        else:  # gated_fusion
            gat_h, node_seq, node_mask = self.encoder3(
                mole_data_set, edge_feat=edge_feat, global_3d=global_3d
            )
            fpn_raw = self.encoder2(fps)

            if hasattr(self, 'fc_gat'):
                gat_h = self.act_func(self.fc_gat(gat_h))
                fpn_h = self.act_func(self.fc_fpn(fpn_raw))
            else:
                fpn_h = fpn_raw

            rdkit_h = self.rdkit_track_fusion(rdkit_2d)

            # Cross-Attention   FPN 和 RDKit 跨界查寻原子序列
            fused_fpn = self.gat_cross_fpn(global_query=fpn_h, node_keys=node_seq, padding_mask=node_mask)
            fused_rdkit = self.gat_cross_rdkit(global_query=rdkit_h, node_keys=node_seq, padding_mask=node_mask)

            fused_out = self.modality_fusion(gat_h, fused_fpn, fused_rdkit)
            


            '''
            # 打印 batch 中前两个分子融合特征的差异
            if not self.training and fused_out.size(0) > 1:
                dist = torch.norm(fused_out[0] - fused_out[1])
                # print(f" [Debug Dist: {dist.item():.4f}] ", end="")
            '''

        # 输出预测结果
        output = self.ffn(fused_out)
        
        if self.is_classif and not self.training:
            output = self.sigmoid(output)
        return output

def get_atts_out():
    return atts_out

def FPGNN(args):
    if args.dataset_type == 'classification':
        is_classif = 1
    else:
        is_classif = 0

    model = FpgnnModel(is_classif, args.cuda, args.dropout, args)

    mode = getattr(args, 'fusion_mode', 'concat')

    if mode == 'fpn_only':
        model.create_fpn(args)
        model.create_ffn(args)
    elif mode == 'gat_only':
        model.create_gat(args)
        model.create_ffn(args)
    else:
        model.create_gat(args)
        model.create_fpn(args)
        model.create_scale(args)
        model.create_ffn(args)

    # 初始化
    for name, param in model.named_parameters():
        if param.dim() > 1:
            nn.init.xavier_normal_(param)
        elif param.dim() == 1:
            if 'norm' in name.lower() and 'weight' in name.lower():
                nn.init.constant_(param, 1.0)
            elif 'ln' in name.lower() and 'weight' in name.lower():
                nn.init.constant_(param, 1.0)
            else:
                # Bias 初始化 0
                nn.init.constant_(param, 0.0)
    
    return model