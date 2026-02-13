import torch
import torch.nn as nn
import copy
from collections import defaultdict
import torch.nn.functional as F
from torch_geometric.data import Data
from openfgl.utils.basic_utils import load_task
from unlearn_methods.unlearn_manager import load_method



class BaseClient:
    """
    Base class for a client in a federated learning setup.

    Attributes:
        args (Namespace): Arguments containing model and training configurations.
        client_id (int): ID of the client.
        message_pool (object): Pool for managing messages between client and server.
        device (torch.device): Device to run the computations on.
        task (object): Task-specific data and functions loaded via the `load_task` utility.
        personalized (bool): Flag to indicate if the client is using a personalized algorithm.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device, personalized=False):
        """
        Initialize the BaseClient with provided arguments and data.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
            personalized (bool, optional): Flag to indicate if the client is using a personalized algorithm. Defaults to False.
        """
        self.args = args
        self.client_id = client_id
        self.message_pool = message_pool
        self.device = device
        self.task = load_task(args, client_id, data, data_dir, device)
        self.personalized = personalized
        self.unlearn_message_pool = message_pool
        self.adversarial_graph = None
        self.original_model = copy.deepcopy(self.task.model)
        # self.ori_model = copy.deepcopy(self.task.model)
        
    def execute(self):
        """
        Client local execution. This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def send_message(self):
        """
        Send a message to the server. This method should be implemented by subclasses.
        """
        raise NotImplementedError
    
    def send_unlearn_message(self):
        """
        Send a message to the server for unlearning. This method should be implemented by subclasses.
        """
        self.unlearn_message_pool[f"client_{self.client_id}"] = {
            "original_model": list(self.original_model.parameters()),
            "unlearn_model": list(self.task.model.parameters()),
        }
    
    def unlearn_request(self):
        """
        Handle unlearning requests from clients.
        
        Args:
            client_id (int): The ID of the client requesting unlearning.
            data (dict): The data to be unlearned.
        """
        data = copy.deepcopy(self.task.processed_data)
        if self.args.unlearn_task == "node":
            from openfgl.data.simulation import node_unlearn
            self.unlearn_processed_data = node_unlearn(self.args, data)
        elif self.args.unlearn_task == "edge":
            if self.args.edge_poison:
                from openfgl.data.simulation import poison_edge_unlearn
                self.unlearn_processed_data = poison_edge_unlearn(self.args, data,self.unlearning_edges)
            else:
                from openfgl.data.simulation import edge_unlearn
                self.unlearn_processed_data = edge_unlearn(self.args, data)
        elif self.args.unlearn_task == "feature":
            from openfgl.data.simulation import feature_unlearn
            self.unlearn_processed_data = feature_unlearn(self.args, data)
            
        elif self.args.unlearn_task == "client":
            from openfgl.data.simulation import client_unlearn
            self.unlearn_processed_data = client_unlearn(self.args, data)
        # self.task.reset_data(self.unlearn_processed_data)
        # self.unlearn_data = unlearn_data
        # self.retain_data = retain_data
        # return unlearn_data,retain_data
    
    def local_unlearn(self,prototype_grad =None,aggregated_global_prototype=None):

        if self.args.unlearn_method_name in ["FedLU"]:
            global_model = copy.deepcopy(self.task.model)
            for param, param_ori in zip(global_model.parameters(), self.message_pool["server"]["weight"]):
                param.data.copy_(param_ori)
            self.unlearn_method = load_method(self.args,[self.task.model,global_model],self.device)
            self.original_model = copy.deepcopy(self.task.model)
            self.task.model = self.unlearn_method.unlearn(self.unlearn_processed_data,self.task.processed_data)
        
        elif aggregated_global_prototype is None:
            self.unlearn_method = load_method(self.args,self.task.model,self.device)
            self.original_model = copy.deepcopy(self.task.model)
            self.task.model = self.unlearn_method.unlearn(self.unlearn_processed_data,self.task.processed_data)
        else:
            self.unlearn_method = load_method(self.args,self.task.model,self.device)
            self.original_model = copy.deepcopy(self.task.model)
            self.task.model = self.unlearn_method.unlearn(self.unlearn_processed_data,self.task.processed_data,prototype_grad=prototype_grad,aggregated_global_prototype=aggregated_global_prototype)

    def influence_unlearn(self):
        self.original_model = copy.deepcopy(self.task.model)
        adversarial_data = self.unlearn_message_pool["server"]["adversarial_graph"]
        ori_unlearn_model_list = self.unlearn_message_pool["server"]["unlearn_model"]
        ori_unlearn_model = copy.deepcopy(self.task.model)
        for param, param_ori in zip(ori_unlearn_model.parameters(), ori_unlearn_model_list):
            param.data.copy_(param_ori)
        
        # training
        self.task.influence_unlearn_train(adversarial_data, ori_unlearn_model)
    
    def get_prototype(self,mode="full"):
        """
        Get the prototype of the model after unlearning.
        
        Returns:
            torch.Tensor: The prototype of the model.
        """
        self.task.model = self.task.model.to(self.device)
        graph = self.task.processed_data["data"].to(self.device)
        if mode=="full":
            mask = self.task.processed_data["train_mask"].to(self.device)
        elif mode=="unlearn":
            mask = self.unlearn_processed_data["unlearn_mask"].to(self.device)
        elif mode=="retain":
            mask = self.unlearn_processed_data["train_mask"].to(self.device)
        self.task.model.eval()
        with torch.no_grad():
            embeddings, logits = self.task.model.forward(graph)
            class_embeddings = dict()
            for i in range(logits.shape[1]):
                class_embeddings[i] = []
            for emb,label in zip(embeddings[mask], graph.y[mask]):
                if label.dim() == 0:
                    label = label.unsqueeze(0)
                class_embeddings[label.item()].append(emb)
            prototypes = []
            for label, emb_list in class_embeddings.items():
                if len(emb_list) > 0:
                    class_emb = torch.stack(emb_list, dim=0).mean(dim=0)
                    prototypes.append(class_emb)
                else:
                    class_emb = torch.rand(embeddings.shape[1], device=self.device)
                    prototypes.append(class_emb)
            if len(prototypes) > 0:
                prototypes = torch.stack(prototypes, dim=0)
            else:
                prototypes = torch.empty((0, graph.x.shape[1]), device=self.device)
        # self.message_pool["client_{}".format(self.client_id)] = {
        #     "prototypes": prototypes,
        # }
        return prototypes
    
    def add_poison_edges(self):
        from torch_geometric.utils import negative_sampling
        import numpy as np

        data = copy.deepcopy(self.task.processed_data["data"])
        edge_index = data.edge_index
        train_nodes = self.task.processed_data["train_mask"].cpu().numpy()
        train_edge_mask = train_nodes[edge_index[0].cpu().numpy()] & train_nodes[edge_index[1].cpu().numpy()]
        train_edges_indices = np.where(train_edge_mask)[0]
        
        num_unlearned_edges = int(self.args.unlearn_ratio * train_edges_indices.shape[0])
        self.unlearning_edges = negative_sampling(
                        edge_index=data.edge_index, num_nodes=data.num_nodes,
                        num_neg_samples=num_unlearned_edges,force_undirected=True
                    )
        # print(self.unlearning_edges)
        data.edge_index = torch.cat([data.edge_index, self.unlearning_edges], dim=1)
        self.task.processed_data["data"] = data


class BaseServer:
    """
    Base class for a server in a federated learning setup.

    Attributes:
        args (Namespace): Arguments containing model and training configurations.
        message_pool (object): Pool for managing messages between client and server.
        device (torch.device): Device to run the computations on.
        task (object): Task-specific data and functions loaded via the `load_task` utility.
        personalized (bool): Flag to indicate if the server is using a personalized algorithm.
    """
    
    def __init__(self, args, global_data, data_dir, message_pool, device, personalized=False):
        """
        Initialize the BaseServer with provided arguments and data.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): Global data accessible to the server.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
            personalized (bool, optional): Flag to indicate if the server is using a personalized algorithm. Defaults to False.
        """
        self.args = args
        self.message_pool = message_pool
        self.device = device
        self.task = load_task(args, None, global_data, data_dir, device)
        self.personalized = personalized
        self.unlearn_message_pool = message_pool
        self.adversarial_graph = None
    def execute(self):
        """
        Server global execution. This method should be implemented by subclasses.
        """
        raise NotImplementedError

    def send_message(self):
        """
        Send messages to clients. This method should be implemented by subclasses.
        """
        raise NotImplementedError
    
    def send_unlearn_message(self,client_id):
        self.unlearn_message_pool["server"] = {
            "adversarial_graph": self.adversarial_graph,
            "unlearn_model": self.unlearn_message_pool[f"client_{client_id}"]["unlearn_model"],
        }
    

    def generate_adversarial_data(self,
                                  client_id,
                                  num_nodes = 200,
                                  noise_edge_prob = 0.2,
                                  feat_dim = 200,
                                  step_size = 0.1,
                                  num_steps = 15,
                                  edge_budget = 5,
                                  feature_budget = 0.1):
        """
        Generate adversarial data for unlearning.
        
        Args:
            ori_model (torch.nn.Module): Original model before unlearning.
            unlearn_model (torch.nn.Module): Model after unlearning.
        
        Returns:
            torch.Tensor: Adversarial data generated from the models.
        """
        # if self.args.dataset[0] in ["PubMed"]:
        #     num_steps = 30
        #     step_size = 0.1
        #     feat_dim = 200

        ori_model = copy.deepcopy(self.task.model)
        for param, param_ori in zip(ori_model.parameters(), self.unlearn_message_pool[f"client_{client_id}"]["original_model"]):
            param.data.copy_(param_ori)
        unlearn_model = copy.deepcopy(self.task.model)
        for param, param_un in zip(unlearn_model.parameters(), self.unlearn_message_pool[f"client_{client_id}"]["unlearn_model"]):
            param.data.copy_(param_un)
        feat_dim = self.task.processed_data["data"].x.shape[1]
        ori_model = ori_model.to(self.device)
        unlearn_model = unlearn_model.to(self.device)

        ori_model.eval()
        unlearn_model.eval()

        X_init = torch.randn((num_nodes, feat_dim), device=self.device)

        prob_mat = torch.rand((num_nodes, num_nodes), device=self.device)
        A_init = (prob_mat < noise_edge_prob).float()
        A_init = torch.triu(A_init, diagonal=1)
        A_init = (A_init + A_init.t()).clamp(0, 1)

        A_var = A_init.clone().requires_grad_(True)
        X_var = X_init.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([A_var, X_var], lr=step_size)

        best_diff = torch.inf
        best_A = None
        best_X = None

        for step in range(num_steps):
            optimizer.zero_grad()
            A_sym = torch.sigmoid(A_var)
            # if step > num_steps * 0.8:  # 后期逐渐离散化
            #     A_sym = (A_sym > 0.5).float()
            A_sym = (A_sym + A_sym.t()) / 2.0
            A_sym = A_sym * (1 - torch.eye(num_nodes, device=self.device))
            # A_sym = torch.clamp(A_sym, 0.0, 1.0)
            # A_sym = A_sym + torch.eye(num_nodes, device=self.device)
            edge_index = A_sym.nonzero(as_tuple=False).t().contiguous()
            if edge_index.size(1) == 0:
                A_sym = A_sym + torch.eye(num_nodes, device=self.device)
                edge_index = A_sym.nonzero(as_tuple=False).t().contiguous()

            input_data = Data(x=X_var, edge_index=edge_index, num_nodes=num_nodes)
            
            _,out_ori = ori_model(input_data)
            _,out_un  = unlearn_model(input_data)
            # p_ori = F.softmax(out_ori, dim=-1)
            # logp_un = F.log_softmax(out_un, dim=-1)
            # diff = F.mse_loss(out_ori, out_un, reduction='mean')
            diff = F.cross_entropy(out_ori, out_un.argmax(dim=1), reduction='mean')
            loss_reg = 0.1 * torch.norm(A_sym - A_init, p=1)
            # diff = F.kl_div(out_ori, out_un, reduction="sum")
            loss = -diff + loss_reg
            loss.backward()
            optimizer.step()
            # scheduler.step()

            with torch.no_grad():
                X_delta = X_var - X_init
                X_delta.clamp_(-feature_budget, feature_budget)
                X_var.copy_(X_init + X_delta)
            
            current_diff = -diff.item()
            if current_diff < best_diff:
                best_diff = current_diff
                best_A = A_sym.clone()
                best_X = X_var.clone()

            with torch.no_grad():

                if edge_budget > 0:
                    delta_A = torch.abs(best_A - A_init)
                    triu_i, triu_j = torch.triu_indices(num_nodes, num_nodes, offset=1, device=self.device)
                    triu_delta = delta_A[triu_i, triu_j]
                    k = min(edge_budget, len(triu_delta))

                    if k > 0:
                        topk_indices = torch.topk(triu_delta, k=k, largest=True).indices
                        rows = triu_i[topk_indices]
                        cols = triu_j[topk_indices]
                        
                        final_A = A_init.clone()

                        final_A[rows, cols] = 1 - final_A[rows, cols]
                        final_A[cols, rows] = final_A[rows, cols]  # 对称更新
                    else:
                        final_A = best_A
                else:
                    final_A = best_A

        X_delta = best_X - X_init
        X_delta.clamp_(-feature_budget, feature_budget)
        final_X = X_init + X_delta
        
        final_X = final_X.detach()
        final_A = final_A.detach()
        self.adversarial_graph = Data(x=final_X, edge_index=final_A.nonzero(as_tuple=False).t().contiguous(), num_nodes=num_nodes)

    def influence_select(self, client_id,sampled_clients,prototypes):
        local_prototype = prototypes[client_id]
        similarities = torch.zeros(len(sampled_clients), device=self.device)
        for client in sampled_clients:
            if client == client_id:
                continue
            tgt_prototype = prototypes[client]
            similarity = F.cosine_similarity(local_prototype, tgt_prototype, dim=1)
            similarities[client] = similarity.mean()
        # 选择相似度最高的k个客户端
        k = self.args.influence_k
        topk_indices = torch.topk(similarities, k=k, largest=True).indices
        influenced_clients = [sampled_clients[i] for i in topk_indices]
        aggregated_global_prototype = torch.zeros_like(local_prototype, device=self.device)
        for client in influenced_clients:
            aggregated_global_prototype += prototypes[client]
        aggregated_global_prototype /= len(influenced_clients)
        self.message_pool["server"]["aggregated_global_prototype"] = aggregated_global_prototype
        return influenced_clients,aggregated_global_prototype
    
    def gram_schmidt(self,X, eps = 1e-5):
        
        U: list[torch.Tensor] = []
        for x in X:
            u = x.clone()
            for v in U:
                # 减去在已生成基上的投影
                u = u - (u @ v) * v
            norm = u.norm()
            if norm > eps:
                U.append(u / norm)
        return U

    def compute_multiclass_p_guide(self,p_f, prototypes, lam = 1.0):
        """
        输入：
        p_f:       待遗忘原型矩阵，shape (C, d)
        P:         其他客户端原型集合，shape (N-1, C, d)
        输出：
        p_guide:   遗忘指导原型矩阵，shape (C, d)
        """
        num_classes, dim = p_f.shape

        p_guide = torch.zeros_like(p_f)

        for c in range(num_classes):
            # 1. 提取该类别的所有其他客户端原型
            P_c = prototypes[:, c, :]               # shape (M, d)
            # 2. 计算该类的聚合原型
            p_bar = P_c.mean(dim=0)        # shape (d,)
            # 3. 构造差向量集 D = {p_i - p̄}
            D = P_c - p_bar.unsqueeze(0)   # shape (M, d)
            # 4. 正交化差向量
            basis = self.gram_schmidt(D)
            # 5. 计算投影
            delta = p_f[c] - p_bar         # shape (d,)
            proj = torch.zeros_like(delta)
            for u in basis:
                proj = proj + (delta @ u) * u
            # 6. 构造 p_guide[c]
            p_guide[c] = (p_f[c] - lam * proj)
            p_guide[c] *= (p_f[c].norm()/p_guide[c].norm())
        return p_guide

            