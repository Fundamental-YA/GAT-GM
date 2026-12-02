from argparse import Namespace
from rdkit import Chem
import torch

atom_type_max = 100
atom_f_dim = 133
extra_dim = 2
atom_features_define = {
    'atom_symbol': list(range(atom_type_max)),
    'degree': [0, 1, 2, 3, 4, 5],
    'formal_charge': [-1, -2, 1, 2, 0],
    'charity_type': [0, 1, 2, 3],
    'hydrogen': [0, 1, 2, 3, 4],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ],}

smile_changed = {}

def get_atom_features_dim():
    return atom_f_dim + extra_dim

def onek_encoding_unk(key,length):
    encoding = [0] * (len(length) + 1)
    index = length.index(key) if key in length else -1
    encoding[index] = 1

    return encoding

def get_atom_feature(atom):
    feature = onek_encoding_unk(atom.GetAtomicNum() - 1, atom_features_define['atom_symbol']) + \
           onek_encoding_unk(atom.GetTotalDegree(), atom_features_define['degree']) + \
           onek_encoding_unk(atom.GetFormalCharge(), atom_features_define['formal_charge']) + \
           onek_encoding_unk(int(atom.GetChiralTag()), atom_features_define['charity_type']) + \
           onek_encoding_unk(int(atom.GetTotalNumHs()), atom_features_define['hydrogen']) + \
           onek_encoding_unk(int(atom.GetHybridization()), atom_features_define['hybridization']) + \
           [1 if atom.GetIsAromatic() else 0] + \
           [atom.GetMass() * 0.01]
    return feature

class GraphOne:
    def __init__(self, mole_data, args):
        self.smile = mole_data.smile
        self.mol = mole_data.mol  # 引用，不复制
        if self.mol is None:
            self.atom_num = 0
            self.atom_feature = []
            return

        self.atom_num = self.mol.GetNumAtoms()
        adj = Chem.rdmolops.GetAdjacencyMatrix(self.mol)
        self.adj = torch.FloatTensor(adj)
        self.atom_feature = []
        for atom in self.mol.GetAtoms():
            self.atom_feature.append(get_atom_feature(atom))
        
        for i in range(self.atom_num):
            self.atom_feature[i].append(mole_data.centroid_distances[i])
            self.atom_feature[i].append(mole_data.steric_hindrance[i])
        
        # print(f"[DEBUG] Molecule {self.smile[:40]}... | atom_feature dim = {len(self.atom_feature[0]) if self.atom_feature else 0}")
        
class GraphBatch:
    def __init__(self,graphs,args):
        smile_list = []
        for graph in graphs:
            smile_list.append(graph.smile)
        self.smile_list = smile_list
        self.smile_num = len(self.smile_list)
        self.atom_feature_dim = get_atom_features_dim()
        self.atom_no = 1  #####
        self.atom_index = []
        self.graphs = graphs

        atom_feature = [[0]*self.atom_feature_dim]
        # atom_feature = []
        
        for graph in graphs:
            atom_feature.extend(graph.atom_feature)
            self.atom_index.append((self.atom_no,graph.atom_num))
            self.atom_no += graph.atom_num

        self.atom_feature = torch.FloatTensor(atom_feature) 

    def get_feature(self):
        return self.atom_feature,self.atom_index

def create_graph(mole_data_list, args):           # 接收 MoleDataSet 或 list[MoleData]
    graphs = []
    for md in mole_data_list:
        if md.smile in smile_changed:
            graph = smile_changed[md.smile]
        else:
            graph = GraphOne(md, args)            # 传 MoleData
            smile_changed[md.smile] = graph
        graphs.append(graph)
    return GraphBatch(graphs, args)