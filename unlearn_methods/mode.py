import torch
from copy import deepcopy




class MoDe:
    def __init__(self, args, model, device):
        self.args = args
        self.model = model
        self.device = device
        self.model = self.model.to(self.device)
        self.degradation_model = deepcopy(self.model)
        self.degradation_model.reset_parameters()

    def client_unlearn(self, clients, server, unlearn_clients):
        _clients = clients
        _server = server
        new_message_pool = _server.message_pool.copy()
        _server.message_pool = new_message_pool
        for client in _clients:
            client.message_pool = new_message_pool

        sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in unlearn_clients]
        
        for round_id in range(self.args.num_rounds):
            # MoDe stage on degradation model
            if round_id < self.args.num_rounds//2+1:
                # send degradation_model to remaining clients
                local_models = []
                _server.task.model = deepcopy(self.degradation_model)
                _server.send_message()
                for cid in sampled_clients:
                    _clients[cid].execute()
                    local_models.append(_clients[cid].task.model)
                self.degradation_model = self.fedavg(local_models)
                # momentum degradation step on main model
                self._momentum_degradation()
            # Memory guidance stage on main model
            # send main to all, degradation to revoked if any
            _server.task.model = deepcopy(self.model)
            _server.send_message()
            for cid in range(self.args.num_clients):
                _clients[cid].task.model = deepcopy(self.model)
                if cid in unlearn_clients:
                    # client fine-tunes on its data with pseudo-labels
                    _clients[cid].task.memory_guided_update(self.degradation_model)
                else:
                    # normal FL training
                    _clients[cid].execute()

            _server.task.model = self.fedavg([_clients[cid].task.model for cid in sampled_clients])
            for client_id in sampled_clients:
                _clients[client_id].task.model = deepcopy(_server.task.model)

        return _clients, _server
    
    def _momentum_degradation(self):
        # W_main = lambda * W_main + (1-lambda) * W_de
        main_dict = self.model.state_dict()
        de_dict = self.degradation_model.state_dict()
        for k in main_dict:
            main_dict[k] = self.args.lambda_m * main_dict[k] + (1 - self.args.lambda_m) * de_dict[k]
        self.model.load_state_dict(main_dict)


    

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