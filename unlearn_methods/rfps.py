import torch
import torch.nn as nn
from copy import deepcopy
from torch_geometric.data import Data
import torch.nn.functional as F

class ReinforcedPolicySampler(nn.Module):
    """
    Implements the Reinforced Federated Policy Sampler (RFPS) module.
    Learns a sampling policy to select k nodes per client for unlearning.
    """
    def __init__(self,args,gnn,device):
        super().__init__()
        self.hop_k = args.hop_k
        self.sample_k = args.sample_k
        self.device = device
        # Node embedding GNN
        self.embed_net = deepcopy(gnn)
        # Action MLP: takes concatenated embeddings and outputs probabilities
        self.action_mlp = nn.Sequential(
            nn.Linear(args.hid_dim*2, args.hid_dim),
            nn.ReLU(),
            nn.Linear(args.hid_dim, 1)
        )
        self.embed_net = self.embed_net.to(self.device)
        self.action_mlp = self.action_mlp.to(self.device)

    def forward(self, full_graph, state_graph,train_mask):
        # state_graph is current sampled subgraph
        # Embed nodes
        full_graph = full_graph.to(self.device)
        state_graph = state_graph.to(self.device)
        h_full,_ = self.embed_net(full_graph)
        h_state,_ = self.embed_net(state_graph)
        
        # Compute action logits for each node in full_graph
        logits = []
        for vid in range(full_graph.num_nodes):
            if not train_mask[vid]:
                logits.append(torch.tensor([-torch.inf],device=self.device))
                continue
            hf = h_full[vid]
            # use global mean of state
            hs = h_state.mean(dim=0)
            inp = torch.cat([hf, hs], dim=-1)
            logits.append(self.action_mlp(inp))
        # print(logits)
        logits = torch.cat(logits, dim=0)
        # Sample top-k nodes
        _, idx = torch.topk(logits, self.sample_k)
        # Build sampled graph with k-hop neighbors
        mask = torch.zeros(full_graph.num_nodes, dtype=torch.bool)
        mask[idx] = True
        nodes = mask.nonzero(as_tuple=False).view(-1)

        # include k-hop neighbors
        sub_nodes = set(nodes.tolist())
        edge_index = full_graph.edge_index
        for hop in range(self.hop_k):
            for u, v in edge_index.t().tolist():
                if u in sub_nodes:
                    sub_nodes.add(v)
                if v in sub_nodes:
                    sub_nodes.add(u)
        sub_nodes = torch.tensor(sorted(sub_nodes), dtype=torch.long,device=self.device)
        # print(edge_index.shape, sub_nodes.shape)
        sub_edge_mask = torch.isin(edge_index[0], sub_nodes) & torch.isin(edge_index[1], sub_nodes)
        sub_edge_index = edge_index[:, sub_edge_mask]

        idx_map = {int(old): new for new, old in enumerate(sub_nodes.tolist())}
        remapped_edges = torch.stack([
            torch.tensor([idx_map[int(u)] for u in sub_edge_index[0]], dtype=torch.long),
            torch.tensor([idx_map[int(v)] for v in sub_edge_index[1]], dtype=torch.long)
        ], dim=0)

        sub_x = full_graph.x[sub_nodes]
        sub_y = full_graph.y[sub_nodes]
        # sub_x = full_graph.x
        return Data(x=sub_x, edge_index=remapped_edges, y=sub_y)

class GraphPromptKD(nn.Module):
    """
    Implements the Parameter-free Graph Prompt Knowledge Distillation (PGPKD) module.
    Generates prompts, aggregates tokens, and inserts into sampled graph.
    """
    def __init__(self,args, in_dim, threshold=0.5,device='cpu'):
        super().__init__()
        self.num_tokens = args.num_tokens
        self.threshold = threshold
        self.device = device
        # MLP to produce token vectors from subgraph representation
        self.token_mlp = nn.Sequential(
            nn.Linear(in_dim, args.hid_dim),
            nn.ReLU(),
            nn.Linear(args.hid_dim, in_dim)
        )
        self.token_mlp = self.token_mlp.to(self.device)
    
    def generate_prompts(self, subgraph: Data):
        # Pool node features
        agg = subgraph.x.mean(dim=0).to(self.device)
        # Produce q tokens
        tokens = self.token_mlp(agg).unsqueeze(0).repeat(self.num_tokens, 1)
        # Build adjacency among tokens based on cosine sim
        sim = tokens @ tokens.t()
        mask = (sim.sigmoid() > self.threshold).float()
        return tokens, mask

    def insert_prompts(self, subgraph: Data, tokens):
        # Randomly select q nodes to insert
        q = tokens.size(0)
        num_nodes = subgraph.num_nodes
        ids = torch.randperm(num_nodes)[:q]
        x_new = subgraph.x.clone()
        x_new[ids] = x_new[ids] + tokens
        return Data(x=x_new, edge_index=subgraph.edge_index,y=subgraph.y)



class RFPS:
    def __init__(self, args, model, device):
        self.args = args
        self.model = model
        self.device = device
        self.model = self.model.to(self.device)

    def client_unlearn(self, clients, server, unlearn_clients):
        _clients = clients
        _server = server
        new_message_pool = _server.message_pool.copy()
        _server.message_pool = new_message_pool
        for client in _clients:
            client.message_pool = new_message_pool
        sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in unlearn_clients]
        local_models = [_clients[cid].task.model for cid in sampled_clients]
        avg_remaining = self.fedavg(local_models)
        for param in avg_remaining.parameters():
            param.requires_grad = False
        
        tmp_data = _server.task.processed_data["data"]
        in_dim = tmp_data.x.shape[1]
        self.model = deepcopy(_server.task.model).to(self.device)
        

        policy_sampler = ReinforcedPolicySampler(args=self.args,gnn=self.model,device=self.device)
        prompt_kd = GraphPromptKD(args=self.args,in_dim=in_dim,device=self.device)


        sampled_subgraphs = []
        for cid in unlearn_clients:
            full = _clients[cid].task.processed_data["data"]
            sub = policy_sampler(full, full,train_mask=_clients[cid].task.processed_data["train_mask"])
            sampled_subgraphs.append(sub)

        # for param in self.model.parameters():
        #     param.requires_grad = False
        self.model.eval()
        prompt_kd.train()
        optimizer = torch.optim.Adam(prompt_kd.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        
        for _ in range(self.args.num_epochs):
            total_loss = 0
            prompt_params = []
            for sub in sampled_subgraphs:
                tokens, adj = prompt_kd.generate_prompts(sub)
                enhanced = prompt_kd.insert_prompts(sub, tokens)
                prompt_params.append((enhanced, tokens))

            for enhanced, _ in prompt_params:
                _,out = self.model(enhanced.to(self.device))
                loss = F.cross_entropy(out, enhanced.y.to(self.device))
                total_loss += loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        prompt_kd.eval()
        self.model.train()
        prompt_params = []
        for sub in sampled_subgraphs:
            tokens, adj = prompt_kd.generate_prompts(sub)
            enhanced = prompt_kd.insert_prompts(sub, tokens)
            prompt_params.append((enhanced, tokens))
        opt_u = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        for enhanced, _ in prompt_params:
            opt_u.zero_grad()
            _,out = self.model(enhanced.to(self.device))
            loss_un = -F.cross_entropy(out, enhanced.y.to(self.device))
            # model constraint
            cons = sum((p - q).pow(2).sum() for p, q in zip(self.model.parameters(), avg_remaining.parameters()))
            loss = loss_un + self.args.unlearn_lambda * cons
            
            loss.backward()
            opt_u.step()

        _server.task.model = self.model
        for client in _clients:
            client.task.model = deepcopy(self.model)

        return _clients, _server
    
    def fedavg(self,local_models):
        """
        Parameters
        ----------
        local_models : list of local models
            DESCRIPTION.In federated learning, with the global_model as the initial model, each user uses a collection of local models updated with their local data.
        local_model_weights : tensor or array
            DESCRIPTION. The weight of each local model is usually related to the accuracy rate and number of data of the local model.(Bypass)

        Returns
        -------
        update_global_model
            Updated global model using fedavg algorithm
        """
        # N = len(local_models)
        # new_global_model = copy.deepcopy(local_models[0])
        # print(len(local_models))
        global_model = deepcopy(local_models[0])
        avg_state_dict = global_model.state_dict()
        
        local_state_dicts = list()
        for model in local_models:
            local_state_dicts.append(model.state_dict())
        
        
        for layer in avg_state_dict.keys():
            avg_state_dict[layer] *= 0 
            for client_idx in range(len(local_models)):
                avg_state_dict[layer] += local_state_dicts[client_idx][layer]
            avg_state_dict[layer] /= len(local_models)
        
        global_model.load_state_dict(avg_state_dict)
        return global_model 