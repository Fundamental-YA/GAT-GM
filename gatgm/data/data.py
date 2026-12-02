from argparse import Namespace
from rdkit import Chem
from rdkit.Chem import AllChem, ChemicalFeatures, Descriptors
from rdkit import RDConfig
import random
import numpy as np
from torch.utils.data.dataset import Dataset
import torch.nn.functional as F
import os
import torch
import traceback
from rdkit.Chem.SaltRemover import SaltRemover
from .pubchemfp import GetPubChemFPs
import hashlib
from pathlib import Path

RDKIT_PROPS = [x[0] for x in Descriptors._descList]

def calc_rdkit_2d(mol):
    num_props = len(RDKIT_PROPS)
    VAL_THRESHOLD = 1.0e10 # 防 float32 溢出
    
    signal_track = []    # 物理值
    failure_mask = []    # 计算失败
    extreme_mask = []    # 大极值
    
    if mol is None:
        # SMILES解析失败，物理值给 NaN，失败掩码全给 1
        return np.concatenate([
            np.full(num_props, np.nan, dtype=np.float32),
            np.ones(num_props, dtype=np.float32),
            np.zeros(num_props, dtype=np.float32)
        ])
    
    for name, func in Descriptors._descList:
        try:
            val = func(mol)
            
            # 计算失败
            if val is None or np.isnan(val):
                signal_track.append(np.nan)
                failure_mask.append(1.0)
                extreme_mask.append(0.0)
                
            # 强极值
            elif np.isinf(val) or abs(val) > VAL_THRESHOLD:
                clipped = VAL_THRESHOLD if val > 0 else -VAL_THRESHOLD
                signal_track.append(clipped)
                failure_mask.append(0.0)
                extreme_mask.append(1.0)
                
            # 正常
            else:
                signal_track.append(val)
                failure_mask.append(0.0)
                extreme_mask.append(0.0)
        except:
            # C++崩溃算计算失败
            signal_track.append(np.nan)
            failure_mask.append(1.0)
            extreme_mask.append(0.0)
            
    return np.concatenate([
        np.array(signal_track, dtype=np.float32),
        np.array(failure_mask, dtype=np.float32),
        np.array(extreme_mask, dtype=np.float32)
    ])

remover = SaltRemover()

class MoleData:
    def __init__(self, line, args):
        self.args = args
        self.smile = line[0]
        self.label = [float(x) if x != '' else None for x in line[1:]]

        mol = Chem.MolFromSmiles(self.smile)
        if mol is None:
            self.mol, self.edge_feat, self.features = None, None, None
            dim = 1489 if getattr(self.args, 'fp_type', 'mixed') == 'mixed' else 1024
            self.full_fp = np.zeros(dim, dtype=np.float32)
            # 如果 mol 为 None，直接全 NaN
            self.rdkit_2d = self.rdkit_2d = calc_rdkit_2d(None)
            return

        # 去盐 + 取最大碎片
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if frags:
            mol = max(frags, key=lambda x: x.GetNumAtoms())
        self.mol = mol  
        n_heavy = self.mol.GetNumAtoms()
        
        self.rdkit_2d = calc_rdkit_2d(self.mol)

        # 统一 3D 初始化
        self.edge_feat = None
        self.global_3d_feat = torch.zeros(7, dtype=torch.float32)
        self.centroid_distances = [0.0] * n_heavy
        self.steric_hindrance = [0.0] * n_heavy
        self._3d_from_cache = False

        if getattr(self.args, 'use_3d_features', False):
            # 尝试读取缓存
            '''
            dataset_name = os.path.splitext(os.path.basename(self.args.data_path))[0]
            self.cache_dir = Path("3d_cache") / dataset_name
            '''
            base_cache_dir = Path(getattr(self.args, 'cache_dir', '3d_cache'))
            
            use_dataset_subdir = not getattr(self.args, 'cache_share', False)
            
            if use_dataset_subdir and getattr(self.args, 'data_path', None):
                dataset_name = os.path.splitext(os.path.basename(self.args.data_path))[0]
                self.cache_dir = base_cache_dir / dataset_name
            else:
                self.cache_dir = base_cache_dir
            
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_hash = hashlib.md5(self.smile.encode()).hexdigest()
            self.cache_file = self.cache_dir / (cache_hash + ".pt")
            
            if self.cache_file.exists():
                try:
                    cache = torch.load(self.cache_file, map_location='cpu', weights_only=False)
                    loaded_feat = cache.get('edge_feat')
                    # 严格校验维度是否等于当前重原子数
                    if loaded_feat is not None and loaded_feat.shape[0] == n_heavy:
                        self.centroid_distances = cache.get('centroid')
                        self.steric_hindrance = cache.get('steric')
                        self.edge_feat = loaded_feat
                        self.global_3d_feat = cache.get('global_3d')
                        self._3d_from_cache = True
                except:
                    self._3d_from_cache = False
            
            # 没有缓存
            if not self._3d_from_cache:
                try:
                    mol_with_h = Chem.AddHs(self.mol)
                    self._extract_3d_features(mol=mol_with_h)
                    self.mol = Chem.RemoveHs(mol_with_h)
                except Exception as e:
                    print(f"3D 处理异常 (SMILES: {self.smile}), 错误: {str(e)}")
                    # 失败
                    self.edge_feat = torch.zeros((n_heavy, n_heavy, 22), dtype=torch.float32)

        # 指纹
        self.features = GetPubChemFPs(self.mol)
        self.full_fp = self._compute_full_fp()
        
        # print(f"最终 mol 原子数: {self.mol.GetNumAtoms() if self.mol else 0}   SMILES: {self.smile[:50]}...")

    def _compute_full_fp(self):
        if self.mol is None:
            dim = 1489 if getattr(self.args, 'fp_type', 'mixed') == 'mixed' else 1024
            return np.zeros(dim, dtype=np.float32)

        mol = self.mol  # 已经是重原子
        fp = []
        fp_type = getattr(self.args, 'fp_type', 'mixed')

        if fp_type == 'mixed':
            fp_maccs = AllChem.GetMACCSKeysFingerprint(mol)
            fp_erg = AllChem.GetErGFingerprint(mol, fuzzIncrement=0.3, maxPath=21, minPath=1)
            fp_pub = GetPubChemFPs(mol)
            fp.extend(fp_maccs)
            fp.extend(fp_erg)
            fp.extend(fp_pub)
        else:
            fp_morgan = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            fp.extend(fp_morgan)

        return np.array(fp, dtype=np.float32)

    def _extract_3d_features(self, mol=None):
        """seed + 多构象 + 最低能量筛选"""
        # mol 参数从 __init__ 传入 含氢
        if mol is None:
            mol = Chem.AddHs(self.mol)

        # n_heavy n
        n_heavy = self.mol.GetNumAtoms() if self.mol is not None else 0
        n = mol.GetNumAtoms()                                             # 含氢原子数 坐标计算

        bins = np.linspace(0, 15, 17)

        # 构象生成
        try:
            params = AllChem.ETKDGv3()
            params.randomSeed = getattr(self.args, 'rdkit_seed', 42)
            params.numThreads = getattr(self.args, 'rdkit_threads', 0)
            params.clearConfs = True

            cids = AllChem.EmbedMultipleConfs(mol, numConfs=5, params=params)

            if len(cids) == 0:
                success = AllChem.EmbedMolecule(mol, params)
                cids = [0] if success == 0 else []

            energies = []
            for cid in cids:
                try:
                    AllChem.MMFFOptimizeMolecule(mol, confId=cid, maxIters=500)
                    ff = AllChem.MMFFGetMoleculeForceField(mol, confId=cid)
                    energy = ff.CalcEnergy()
                    energies.append((energy, cid))
                except:
                    energies.append((1e9, cid))

            if energies:
                best_cid = min(energies)[1]
                conf = mol.GetConformer(best_cid)
                coords = np.array([conf.GetAtomPosition(i) for i in range(n)])
            else:
                print(f"3D构象生成完全失败 (SMILES: {self.smile[:60]}...)，使用零坐标回退")
                coords = np.zeros((n, 3))

            coords = np.nan_to_num(coords, nan=0.0)

            diff = coords[:, None, :] - coords[None, :, :]
            dists = np.sqrt(np.sum(diff**2, axis=-1))

            # 原子
            centroid = np.mean(coords, axis=0)
            self.centroid_distances = np.linalg.norm(coords[:n_heavy] - centroid, axis=1).tolist()
            steric_counts = np.sum(dists[:n_heavy, :n_heavy] < 3.0, axis=1)
            self.steric_hindrance = steric_counts.astype(float).tolist()

            # 全局分子
            try:
                from scipy.spatial import ConvexHull
                self.molecular_volume = float(ConvexHull(coords).volume) if n >= 4 else 0.0
            except:
                self.molecular_volume = 0.0

            self.pairwise_distances = dists[:n_heavy, :n_heavy][np.triu_indices(n_heavy, k=1)].tolist()

            # 二面角 氢键
            self.dihedral_angles = []
            dihedral_per_edge = np.zeros((n_heavy, n_heavy), dtype=np.float32)
            for path in Chem.FindAllPathsOfLengthN(mol, 4, useBonds=False):
                if len(path) == 4 and all(p < n_heavy for p in path):
                    try:
                        angle = Chem.rdMolTransforms.GetDihedralDeg(conf, *path)
                        if not np.isnan(angle):
                            self.dihedral_angles.append(float(angle))
                            b, c = path[1], path[2]
                            dihedral_per_edge[b, c] = angle
                            dihedral_per_edge[c, b] = angle
                    except:
                        continue

            fdef_name = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
            factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)
            features = factory.GetFeaturesForMol(mol)
            donors, acceptors = set(), set()
            for f in features:
                if f.GetAtomIds():
                    idx = f.GetAtomIds()[0]
                    if f.GetFamily() == 'Donor':
                        donors.add(idx)
                    elif f.GetFamily() == 'Acceptor':
                        acceptors.add(idx)

            self.hbond_donor_acceptor_distances = []
            for d_idx in donors:
                for a_idx in acceptors:
                    if d_idx != a_idx and d_idx < n_heavy and a_idx < n_heavy:
                        try:
                            dist = Chem.rdMolTransforms.GetBondLength(conf, d_idx, a_idx)
                            if not np.isnan(dist):
                                self.hbond_donor_acceptor_distances.append(float(dist))
                        except:
                            continue
            if not self.hbond_donor_acceptor_distances:
                self.hbond_donor_acceptor_distances = [0.0]

            # 边
            edge_feat = np.zeros((n_heavy, n_heavy, 22), dtype=np.float32)
            for i in range(n_heavy):
                for j in range(n_heavy):
                    if i == j: continue
                    d = dists[i, j]
                    bin_idx = int(np.clip(np.digitize(d, bins) - 1, 0, 15))
                    edge_feat[i, j, bin_idx] = 1.0
                    edge_feat[i, j, 16] = np.clip(d / 15.0, 0.0, 1.0)
                    if d < 3.5 and ((i in donors and j in acceptors) or (i in acceptors and j in donors)):
                        edge_feat[i, j, 17] = 1.0
                    edge_feat[i, j, 18] = steric_counts[i] - steric_counts[j]
                    if mol.GetBondBetweenAtoms(i, j) is not None:
                        edge_feat[i, j, 19] = 1.0
                    angle = dihedral_per_edge[i, j]
                    edge_feat[i, j, 20] = np.sin(angle * np.pi / 180.0)
                    edge_feat[i, j, 21] = np.cos(angle * np.pi / 180.0)

            self.edge_feat = torch.from_numpy(edge_feat).float()

            # 归一化3D
            mean_pair = np.mean(self.pairwise_distances) if self.pairwise_distances else 0.0
            std_pair = np.std(self.pairwise_distances) if len(self.pairwise_distances) > 1 else 1.0
            mean_dihed = np.mean(self.dihedral_angles) if self.dihedral_angles else 0.0
            std_dihed = np.std(self.dihedral_angles) if len(self.dihedral_angles) > 1 else 1.0
            mean_hb = np.mean(self.hbond_donor_acceptor_distances) if self.hbond_donor_acceptor_distances else 0.0
            num_hb = len([d for d in self.hbond_donor_acceptor_distances if d > 0.1])

            vol_norm = np.log1p(self.molecular_volume) / 10.0 if self.molecular_volume > 0 else 0.0
            pair_norm = mean_pair / 10.0
            hb_norm = mean_hb / 5.0

            self.global_3d_feat = torch.tensor([
                vol_norm,           # 0
                pair_norm,          # 1
                std_pair / 5.0,     # 2
                mean_dihed / 180.0, # 3
                std_dihed / 180.0,  # 4
                hb_norm,            # 5
                float(num_hb) / 10.0 # 6
            ], dtype=torch.float32).clamp(-5.0, 5.0)

            # 保存缓存
            if (getattr(self.args, 'use_3d_features', False) and 
                not getattr(self, '_3d_from_cache', False) and 
                self.cache_file is not None):
                try:
                    cache = {
                        'centroid': self.centroid_distances,
                        'steric': self.steric_hindrance,
                        'edge_feat': self.edge_feat,
                        'global_3d': self.global_3d_feat
                    }
                    torch.save(cache, self.cache_file)
                    # print(f"[Cache Saved] {self.smile[:40]}...", end=" ")
                except Exception as e:
                    print(f"[Cache Save Failed] {self.smile[:30]}... Error: {e}")

        except Exception as e3d:
            print(f"3D 提取失败，尝试 2D 回退 (SMILES: {self.smile[:50]}...), 错误: {str(e3d)}")
            # 2D 回退
            dist_matrix = Chem.GetDistanceMatrix(self.mol) if self.mol is not None else np.zeros((n_heavy, n_heavy))
            edge_feat = np.zeros((n_heavy, n_heavy, 22), dtype=np.float32)
            for i in range(n_heavy):
                for j in range(n_heavy):
                    if i == j: continue
                    d = dist_matrix[i, j]
                    bin_idx = int(np.clip(np.digitize(d, bins) - 1, 0, 15))
                    edge_feat[i, j, bin_idx] = 1.0
                    edge_feat[i, j, 16] = np.clip(d / 15.0, 0.0, 1.0)
                    if self.mol.GetBondBetweenAtoms(i, j) is not None:
                        edge_feat[i, j, 19] = 1.0
                    edge_feat[i, j, 20:22] = 0.0
            self.edge_feat = torch.from_numpy(edge_feat).float()

            self.centroid_distances = [0.0] * n_heavy
            self.steric_hindrance = [0.0] * n_heavy
            self.molecular_volume = 0.0
            self.pairwise_distances = []
            self.dihedral_angles = []
            self.hbond_donor_acceptor_distances = [0.0]
            self.global_3d_feat = torch.zeros(7, dtype=torch.float32)

    def task_num(self):
        return len(self.label)
    
    def change_label(self, label):
        self.label = label

    def get_3d_features(self):
        return {
            'dihedral_angles': self.dihedral_angles,
            'pairwise_distances': self.pairwise_distances,
            'centroid_distances': self.centroid_distances,
            'steric_hindrance': self.steric_hindrance,
            'molecular_volume': self.molecular_volume,
            'hbond_donor_acceptor_distances': self.hbond_donor_acceptor_distances,
            'edge_feat': self.edge_feat
        }

class MoleDataSet(Dataset):
    def __init__(self, data):
        self.data = data
        if len(self.data) > 0:
            self.args = self.data[0].args
        else:
            self.args = None
        self.scaler = None

    def smile(self):
        smile_list = []
        for one in self.data:
            smile_list.append(one.smile)
        return [one.smile for one in self.data]

    def mol(self):
        mol_list = []
        for one in self.data:
            mol_list.append(one.mol)
        return mol_list

    def label(self):
        label_list = []
        for one in self.data:
            label_list.append(one.label)
        return label_list

    def get_3d_features(self):
        features_3d = []
        for one in self.data:
            features_3d.append(one.get_3d_features())
        return features_3d

    def get_input(self):
        return self.features()
        
    def features(self):
        features = [one.features for one in self.data]
        features_np = np.stack(features)
        return torch.from_numpy(features_np).float()

    def get_full_fps(self):
        fps = [d.full_fp for d in self.data]
        return torch.from_numpy(np.stack(fps)).float()

    def get_edge_feats(self):
        edge_feats = []
        for one in self.data:
            if one.mol is None:
                edge_feats.append(torch.zeros((0, 0, 22)))
                continue

            # 以当前 mol 的原子数为准
            N = one.mol.GetNumAtoms()

            if one.edge_feat is not None:
                feat = one.edge_feat
                feat_N = feat.shape[0]

                if feat_N != N:
                    print(f"[自动修复] 3D feat {feat_N}x{feat_N} → 对齐到 mol 的 {N} (SMILES: {one.smile[:50]}...)")
                    if feat_N > N:
                        feat = feat[:N, :N, :]
                    else:
                        feat = F.pad(feat, (0, 0, 0, N - feat_N, 0, N - feat_N), value=0.0)
                edge_feats.append(feat)
            else:
                print(f'! (3D Fail, size:{N})', end="")
                dummy = torch.zeros((N, N, 22), dtype=torch.float32)
                edge_feats.append(dummy)

        # print(f"edge_feat shape: {one.edge_feat.shape if one.edge_feat is not None else 'None'}   mol atoms: {one.mol.GetNumAtoms()}")

        return edge_feats

    def task_num(self):
        if len(self.data) > 0:
            return self.data[0].task_num()
        else:
            return None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

    def get_global_3d_feats(self):
        """返回所有分子的全局3D特征 [batch, 7]，供 GAT 融合使用"""
        if len(self.data) == 0 or not hasattr(self.data[0], 'global_3d_feat'):
            return torch.zeros((len(self.data), 7), dtype=torch.float32)
        feats = [one.global_3d_feat for one in self.data]
        return torch.stack(feats).float()

    def random_data(self, seed):
        random.seed(seed)
        random.shuffle(self.data)

    def change_label(self, label):
        assert len(self.data) == len(label)
        for i in range(len(label)):
            self.data[i].change_label(label[i])

    def get_rdkit_2d(self):
        return [d.rdkit_2d for d in self.data]