import torch
import copy
import torch.nn.functional as F
import torch.nn as nn
from collections import defaultdict

class FedGU():
    
    def __init__(self,args,model,device):
        self.args = args
        self.model = model
        self.device = device
    
        
    def unlearn(self,unlearn_processed_data,processed_data,prototype_grad,aggregated_global_prototype):
        self.model = self.model.to(self.device)
        graph = unlearn_processed_data["data"].to(self.device)
        train_mask = unlearn_processed_data["train_mask"].to(self.device)
        unlearn_mask = unlearn_processed_data["unlearn_mask"].to(self.device)
        
        # noise_prototype = torch.rand_like(aggregated_global_prototype, device=self.device)
        noise_model = copy.deepcopy(self.model)
        noise_model.reset_parameters()
        noise_model.eval()
        noise_prototype = self.get_prototype(noise_model,processed_data["data"], unlearn_mask).squeeze()
        self.model.train()
        optim = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        l = 0.5
        scale = 1
        if self.args.dataset[0] in ["Cora"]:
            scale = 10
        elif self.args.dataset[0] in ["Photo"]:
            scale = 5
        elif self.args.dataset[0] in ["PubMed","CS","Amazon-ratings"]:
            scale = 2
        
        for epoch in range(max(self.args.num_epochs//scale,1)):

            optim.zero_grad()
            _,logits = self.model.forward(graph)
            pos_prototype = self.get_prototype(self.model,processed_data["data"], train_mask).squeeze()
            neg_prototype = self.get_prototype(self.model,processed_data["data"], unlearn_mask).squeeze()

            # out_logits = F.log_softmax(logits, dim=-1)
            # print(neg_prototype.shape,prototype_grad.shape)
            loss1 = F.cross_entropy(logits[train_mask], graph.y[train_mask].long())
            loss2 = F.mse_loss(pos_prototype, aggregated_global_prototype, reduction='mean')
            loss3 = F.mse_loss(neg_prototype, -prototype_grad, reduction='mean')
            # loss3 = F.mse_loss(neg_prototype, noise_prototype, reduction='mean')
            # print(loss1,loss2,loss3)
            loss =   loss1+ (loss2 +loss3) * l
            loss.backward()
            optim.step()
        
        return self.model

    def get_prototype(self,model,processed_data, mask):
        """
        Get the prototype of the model after unlearning.
        
        Returns:
            torch.Tensor: The prototype of the model.
        """
        model = model.to(self.device)
        # with torch.no_grad():
        embeddings, logits = model.forward(processed_data)
        class_embeddings = defaultdict(list)
        for i in range(logits.shape[1]):
            class_embeddings[i] = []
        for emb,label in zip(embeddings[mask], processed_data.y[mask]):
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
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
                class_emb = class_emb.unsqueeze(0)
                prototypes.append(class_emb)
        if len(prototypes) > 0:
            prototypes = torch.stack(prototypes, dim=0)
        else:
            prototypes = torch.empty((0, processed_data.x.shape[1]), device=self.device)
        # self.message_pool["client_{}".format(self.client_id)] = {
        #     "prototypes": prototypes,
        # }
        return prototypes
    
    def client_unlearn(self,clients,server,unlearn_clients):
        _server = copy.deepcopy(server)
        _clients = copy.deepcopy(clients)
        new_message_pool = copy.deepcopy(_server.message_pool)
        new_unlearn_message_pool = copy.deepcopy(_server.unlearn_message_pool)
        _server.message_pool = new_message_pool
        _server.unlearn_message_pool = new_unlearn_message_pool
        for client in _clients:
            client.message_pool = new_message_pool
            client.unlearn_message_pool = new_unlearn_message_pool
        
        sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in unlearn_clients]
        
        for client_id in unlearn_clients:
            
            _clients[client_id].task.model.reset_parameters()
            _clients[client_id].send_unlearn_message()
            
            _server.generate_adversarial_data(client_id)

            _server.send_unlearn_message(client_id)
            for influenced_client_id in sampled_clients:
                _clients[influenced_client_id].influence_unlearn()
                # _clients[influenced_client_id].send_message()
        local_models = [_clients[client_id].task.model for client_id in sampled_clients]
        _server.task.model = self.fedavg(local_models)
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
        global_model = copy.deepcopy(local_models[0])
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
    
    def influence_select(self, client_id, sampled_clients):
        prototypes = []
        for client in sampled_clients:
            prototype = self.clients[client].get_prototype()
            prototypes.append(prototype)
        prototypes = torch.stack(prototypes, dim=0)
        influenced_clients, aggregated_global_prototype= self.server.influence_select(client_id,sampled_clients, prototypes)
        return influenced_clients,aggregated_global_prototype