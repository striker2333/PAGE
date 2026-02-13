import torch
import torch.nn as nn
import torch.nn.functional as F

torch.cuda.empty_cache()
import numpy as np
from torch_geometric.utils import k_hop_subgraph, to_scipy_sparse_matrix
import scipy.sparse as sp



class GATE(torch.nn.Module):
    """
    GATE: Graph Attention Layer for unlearning.
    A simple linear transformation layer that learns to modify node representations.
    """
    def __init__(self, dim):
        super().__init__()
        self.lr = torch.nn.Linear(dim, dim)

    def forward(self, x):
        t = x.clone()
        return self.lr(t)
    
class MEGU():
    """
    MEGU (Memory Efficient Graph Unlearning):
    A class that implements graph unlearning by identifying and modifying influential nodes.
    """
    def __init__(self,args,model,device):
        """
        Initialize MEGU unlearning method.
        
        Args:
            args: Configuration arguments
            model: The model to be unlearned
            device: Computing device (CPU/GPU)
        """
        self.args = args
        self.model = model
        self.device = device
        self.num_layers=args.num_layers

    def unlearn(self,unlearn_processed_data,processed_data):
        """
        Main unlearning method that removes the influence of specified nodes.
        
        Args:
            unlearn_processed_data: Data containing nodes to be unlearned
            processed_data: Original complete data
            
        Returns:
            Updated model after unlearning
        """
        self.data=processed_data['data'].to(self.device)
        self.unlearn_mask=unlearn_processed_data['unlearn_mask']
        self.adj = self.sparse_mx_to_torch_sparse_tensor(self.normalize_adj(to_scipy_sparse_matrix(self.data.edge_index,num_nodes=self.data.x.shape[0])))
        # Identify influential nodes for unlearning
        self.neighbor_khop=self.neighbor_select(self.data.x)
        
        # num_class=len(torch.unique(self.data.y))
        num_class = self.data.num_global_classes
        operator=GATE(num_class).to(self.device)  
        optimizer = torch.optim.SGD([
            {'params': self.model.parameters()},
            {'params': operator.parameters()}
        ], lr=0.05)
        
        with torch.no_grad():
            self.model.eval()
            _,preds = self.model(self.data)

            preds = torch.argmax(preds, axis=1).type_as(self.data.y)

        unlearn_data=unlearn_processed_data['data'].to(self.device)

        for epoch in range(self.args.num_epochs):
            self.model.train()
            operator.train()
            optimizer.zero_grad()
            _,out_ori = self.model(unlearn_data)
            out = operator(out_ori)

            loss_u = self.criterionKD(out_ori[self.unlearn_mask], out[self.unlearn_mask]) - F.cross_entropy(out[self.unlearn_mask], preds[self.unlearn_mask])
            loss_r = self.criterionKD(out[self.neighbor_khop], out_ori[self.neighbor_khop]) + F.cross_entropy(out_ori[self.neighbor_khop], preds[self.neighbor_khop])

            loss = 0.01 * loss_u + loss_r

            loss.backward()
            optimizer.step()

        return self.model
        

    def criterionKD(self,p, q, T=1.5):
        """
        Knowledge Distillation loss function.
        
        Args:
            p: Teacher logits
            q: Student logits
            T: Temperature parameter
        """
        loss_kl = nn.KLDivLoss(reduction="batchmean")
        soft_p = F.log_softmax(p / T, dim=1)
        soft_q = F.softmax(q / T, dim=1).detach()
        return loss_kl(soft_p, soft_q)
    
    def propagate(self,features, k, adj_norm):
        features=features.to(self.device)
        if not adj_norm.is_sparse:
            adj_norm = adj_norm.to_sparse()
        adj_norm = adj_norm.to(self.device)
        
        feature_list = []
        feature_list.append(features)
        for i in range(k):
            feature_list.append(torch.spmm(adj_norm, feature_list[-1]))
        return feature_list[-1]
    
    def neighbor_select(self, features):
        temp_features = features.clone().to(self.device)
        pfeatures = self.propagate(temp_features, self.num_layers, self.adj)
        
        reverse_feature = self.reverse_features(temp_features)
        re_pfeatures = self.propagate(reverse_feature, self.num_layers, self.adj)

        cos = nn.CosineSimilarity()
        sim = cos(pfeatures, re_pfeatures)
        
        alpha = 0.1
        gamma = 0.1
        max_val = 0.
        while True:
            influence_nodes_with_unlearning_nodes = torch.nonzero(sim <= alpha).flatten().cpu()
            if len(influence_nodes_with_unlearning_nodes.view(-1)) > 0:
                temp_max = torch.max(sim[influence_nodes_with_unlearning_nodes])
            else:
                alpha = alpha + gamma
                continue

            if temp_max == max_val:
                break

            max_val = temp_max
            alpha = alpha + gamma
        unlearn_nodes = torch.where(self.unlearn_mask)[0].to(self.device)
        # influence_nodes_with_unlearning_nodes = torch.nonzero(sim < 0.5).squeeze().cpu()
        neighborkhop, _, _, two_hop_mask = k_hop_subgraph(
            unlearn_nodes,
            self.num_layers,
            self.data.edge_index,
            num_nodes=self.data.num_nodes)

        neighborkhop_cpu = neighborkhop.cpu()
        unlearn_mask_cpu = self.unlearn_mask.cpu()
        neighborkhop_numpy = neighborkhop_cpu.numpy()
        unlearn_mask_numpy = unlearn_mask_cpu.numpy()
        filtered_indices = ~np.isin(neighborkhop_numpy, np.where(unlearn_mask_numpy)[0])
        neighborkhop = neighborkhop_cpu[filtered_indices]

        neighbor_nodes = []
        for idx in influence_nodes_with_unlearning_nodes:
            if idx in neighborkhop and self.unlearn_mask[idx]==False:
                neighbor_nodes.append(idx.item())
        
        neighbor_nodes_mask = torch.from_numpy(np.isin(np.arange(self.data.num_nodes), neighbor_nodes))

        return neighbor_nodes_mask

    def reverse_features(self, features):
        reverse_features = features.clone()
        reverse_features[self.unlearn_mask] = 1 - reverse_features[self.unlearn_mask]
        return reverse_features
    
    def normalize_adj(self,adj, r=0.5):
        adj = adj + sp.eye(adj.shape[0])
        degrees = np.array(adj.sum(1))
        r_inv_sqrt_left = np.power(degrees, r - 1).flatten()
        r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
        r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)

        r_inv_sqrt_right = np.power(degrees, -r).flatten()
        r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
        r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)

        adj_normalized = adj.dot(r_mat_inv_sqrt_left).transpose().dot(r_mat_inv_sqrt_right)
        return adj_normalized

    def sparse_mx_to_torch_sparse_tensor(self,sparse_mx):
        """Convert a scipy sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)
