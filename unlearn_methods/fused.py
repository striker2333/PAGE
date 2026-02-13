import torch
import torch.nn as nn
from copy import deepcopy
from peft import LoraConfig, get_peft_model

class Lora(nn.Module):
    def __init__(self, args, global_model):
        super(Lora, self).__init__()
        self.args = args
        target_modules = []
        # get target modules from global model
        for name, module in global_model.named_modules():
            # print(name, module)
            if isinstance(module, nn.Linear):
                target_modules.append(name)
        # print(target_modules)
        config = LoraConfig(
            r = 16,
            lora_alpha = 32,
            target_modules = target_modules,
            lora_dropout = 0.1,
            bias = "none",
            )

        self.model = get_peft_model(global_model, config)
        for name, param in self.model.named_parameters():
            if not any(target in name for target in config.target_modules):
                param.requires_grad = False


    def forward(self, x):
        return self.model(x)

class Fused:
    def __init__(self, args, model, device):
        self.args = args
        self.model = model
        self.device = device

    def client_unlearn(self,clients,server, unlearn_clients):
        _clients = deepcopy(clients)
        _server = deepcopy(server)
        new_message_pool = deepcopy(_server.message_pool)
        _server.message_pool = new_message_pool
        for client in _clients:
            client.message_pool = new_message_pool
        
        fused_model = Lora(self.args, _server.task.model)
        # for name, param in fused_model.named_parameters():
        #     print(name, param.data.shape)
        _server.task.model = fused_model
        for client in _clients:
            client.task.model = deepcopy(fused_model)

        
        for round_id in range(self.args.num_rounds):
            fused_model.train()
            sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in unlearn_clients]

            _server.send_message()
            for client_id in sampled_clients:
                _clients[client_id].execute()
                _clients[client_id].send_message()
            local_models = [_clients[client_id].task.model for client_id in sampled_clients]
            _server.task.model = self.fedavg(local_models)
            
        return _clients,_server
    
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