import torch.nn.functional as F
import torch.nn as nn
from torch.optim import Adam
from copy import deepcopy


class Retrain():
    def __init__(self, args,model,device):
        self.args = args
        self.model = model
        self.device = device
        # reset the model parameters to random initialization
        self.model.reset_parameters()
    def unlearn(self,unlearn_processed_data,processed_data):
        self.model = self.model.to(self.device)
        # unlearn_processed_data["data"] = unlearn_processed_data["data"].to(self.device)
        # unlearn_processed_data["data"].y = unlearn_processed_data["data"].y.to(self.device)
        
        graph = unlearn_processed_data["data"].to(self.device)
        train_mask = unlearn_processed_data["train_mask"].to(self.device)
        
        self.model.train()
        optim = Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        for epoch in range(self.args.num_epochs * self.args.num_rounds):
            optim.zero_grad()
            _,logits = self.model.forward(graph)
            # print(logits.shape,graph.y.shape,train_mask.shape,logits)
            loss_train = self.loss_fn(logits,graph.y,train_mask)
            
            loss_train.backward()
            optim.step()
        
        return self.model
    
    def loss_fn(self, logits, labels, mask):
        loss = F.cross_entropy(logits[mask], labels[mask].long())
        return loss
    
    def client_unlearn(self,clients,server,unlearn_clients):
        """
        Unlearn the model for a specific client.
        
        Parameters:
            clients (list): List of client objects.
            server (object): Server object.
            unlearn_client_id (int): ID of the client to unlearn.
        """
        # sampled_clients = list(range(self.args.num_clients)) - unlearn_clients
        _clients = deepcopy(clients)
        _server = deepcopy(server)
        new_message_pool = deepcopy(_server.message_pool)
        _server.message_pool = new_message_pool
        _server.task.model.reset_parameters()
        for client in _clients: 
            client.message_pool = new_message_pool
            client.task.model.reset_parameters()


        sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in unlearn_clients]
        print(f"Unlearning for clients: {unlearn_clients}")
        for round_id in range(self.args.num_rounds):
            
            # print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
            _server.send_message()
            for client_id in sampled_clients:
                _clients[client_id].execute()
                _clients[client_id].send_message()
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