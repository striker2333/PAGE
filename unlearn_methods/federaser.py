import copy
import numpy as np
import random
import torch
class FedEraser:
    def __init__(self, args, model, device):
        self.args = args
        self.old_GMs = model[0]
        self.old_CMs = model[1]
        self.device = device
        # if self.args.dataset[0] =="Photo":
        #     self.args.lr = 1e-4


    def unlearn(self, clients,server,forget_client):
        _clients = copy.deepcopy(clients)
        _server = copy.deepcopy(server)
        new_message_pool = copy.deepcopy(_server.message_pool)
        _server.message_pool = new_message_pool
        for client in _clients:
            client.message_pool = new_message_pool
        CONST_global_epoch = copy.deepcopy(self.args.num_rounds)
        # self.args.num_rounds = CONST_global_epoch
        print("Forget Client = {}".format(forget_client))

        old_global_models = copy.deepcopy(self.old_GMs)
        old_client_models = copy.deepcopy(self.old_CMs)
        
        
        # forget_client = self.args.forget_client_idx
        for ii in range(self.args.num_rounds):
            temp = old_client_models[ii*self.args.num_clients : ii*self.args.num_clients+self.args.num_clients]
            temp.pop(forget_client)#During Unlearn, the model saved by the forgotten user pops up
            old_client_models.append(temp)
        old_client_models = old_client_models[-self.args.num_rounds:]
            
        
        
        GM_intv = np.arange(0,self.args.num_rounds+1, self.args.unlearn_interval, dtype=np.int16())
        CM_intv  = GM_intv -1
        CM_intv = CM_intv[1:]
        
        selected_GMs = [old_global_models[ii] for ii in GM_intv]
        selected_CMs = [old_client_models[jj] for jj in CM_intv]
        
        
        """1. First, complete the model overlay from the initial model to the first round of global train"""
        """
        Since the inIT_model does not contain any information about the forgotten user at the start of the FL training, you just need to overlay the local Model of the other retained users, You can get the Global Model after the first round of global training.
        """
        epoch = 0
        unlearn_global_models = list()
        unlearn_global_models.append(copy.deepcopy(selected_GMs[0]))
        print(len(unlearn_global_models))
        new_global_model = self.fedavg(selected_CMs[epoch])
        unlearn_global_models.append(copy.deepcopy(new_global_model))
        # print(len(unlearn_global_models))
        print("Federated Unlearning Global Epoch  = {}".format(epoch))
        
        CONST_local_epoch = copy.deepcopy(self.args.num_epochs)
        # self.args.num_epochs = np.ceil(self.args.num_epochs*0.5)
        self.args.num_epochs = np.int16(self.args.num_epochs)

        
        self.args.num_rounds = CM_intv.shape[0]
        
        
        print('Local Calibration Training epoch = {}'.format(self.args.num_epochs))
        for epoch in range(self.args.num_rounds):
            if(epoch == 0):
                continue
            print("Federated Unlearning Global Epoch  = {}".format(epoch))
            global_model = unlearn_global_models[epoch]
            
            _server.task.model = global_model
            _server.send_message()
            sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
            retain_clients = [client_id for client_id in sampled_clients if client_id != forget_client]
            new_client_models = list()
            for client_id in retain_clients:
                _clients[client_id].execute()
                # clients[client_id].send_message()
                new_client_models.append(copy.deepcopy(clients[client_id].task.model))
            # server.execute()
            # new_client_models  = global_train_once(global_model, client_data_loaders, test_loader, FL_params)

            new_GM = self.unlearning_step_once(selected_CMs[epoch], new_client_models, selected_GMs[epoch+1], global_model)
            
            unlearn_global_models.append(new_GM)
        # unlearn_global_models.append(ori_GM)
        self.args.num_epochs = CONST_local_epoch
        self.args.num_rounds = CONST_global_epoch
        return unlearn_global_models,_clients,_server

    def unlearning_step_once(self,old_client_models, new_client_models, global_model_before_forget, global_model_after_forget):
        """
        

        Parameters
        ----------
        old_client_models : list of DNN models
            When there is no choice to forget (if_forget=False), use the normal continuous learning training to get each user's local model.The old_client_models do not contain models of users that are forgotten.
            Models that require forgotten users are not discarded in the Forget function
        ref_client_models : list of DNN models
            When choosing to forget (if_forget=True), train with the same Settings as before, except that the local epoch needs to be reduced, other parameters are set in the same way.
            Using the above training Settings, the new global model is taken as the starting point and the reference model is trained.The function of the reference model is to identify the direction of model parameter iteration starting from the new global model
            
        global_model_before_forget : The old global model
            DESCRIPTION.
        global_model_after_forget : The New global model
            DESCRIPTION.

        Returns
        -------
        return_global_model : After one iteration, the new global model under the forgetting setting

        """
        old_param_update = dict()#Model Params： oldCM - oldGM_t
        new_param_update = dict()#Model Params： newCM - newGM_t
        
        new_global_model_state = global_model_after_forget.state_dict()#newGM_t
        
        return_model_state = dict()#newGM_t + ||oldCM - oldGM_t||*(newCM - newGM_t)/||newCM - newGM_t||
        
        assert len(old_client_models) == len(new_client_models)
        
        for layer in global_model_before_forget.state_dict().keys():
            old_param_update[layer] = 0*global_model_before_forget.state_dict()[layer]
            new_param_update[layer] = 0*global_model_before_forget.state_dict()[layer]
            
            return_model_state[layer] = 0*global_model_before_forget.state_dict()[layer]
            
            for ii in range(len(new_client_models)):
                old_param_update[layer] += old_client_models[ii].state_dict()[layer]
                new_param_update[layer] += new_client_models[ii].state_dict()[layer]
            old_param_update[layer] /= (ii+1)#Model Params： oldCM
            new_param_update[layer] /= (ii+1)#Model Params： newCM
            
            old_param_update[layer] = old_param_update[layer] - global_model_before_forget.state_dict()[layer]#参数： oldCM - oldGM_t
            new_param_update[layer] = new_param_update[layer] - global_model_after_forget.state_dict()[layer]#参数： newCM - newGM_t
            
            step_length = torch.norm(old_param_update[layer])#||oldCM - oldGM_t||
            step_direction = new_param_update[layer]/torch.norm(new_param_update[layer])#(newCM - newGM_t)/||newCM - newGM_t||
            
            return_model_state[layer] = new_global_model_state[layer] + step_length*step_direction
        
        
        
        
        
        return_global_model = copy.deepcopy(global_model_after_forget)
        
        return_global_model.load_state_dict(return_model_state)
        
        return return_global_model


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
      