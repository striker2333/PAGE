import random
import torch
import time
import numpy as np
from sklearn.metrics import roc_auc_score
import torch.nn.functional as F
import copy
from unlearn_methods.utils import evaluate_forgotten_node_attacks
def load_method(args,model,device):
    unlearn_method_name = args.unlearn_method_name
    if unlearn_method_name == "Retrain":
        from unlearn_methods.retrain import Retrain
        return Retrain(args,model,device)
    elif unlearn_method_name == "D2DGN":
        from unlearn_methods.d2dgn import D2DGN
        return D2DGN(args,model,device)
    elif unlearn_method_name == "GIF":
        from unlearn_methods.gif import GIF
        return GIF(args,model,device)
    elif unlearn_method_name =="MEGU":
        from unlearn_methods.megu import MEGU
        return MEGU(args,model,device)
    elif unlearn_method_name == "D2DGN":
        from unlearn_methods.d2dgn import D2DGN
        return D2DGN(args,model,device)
    elif unlearn_method_name == "CEU":
        from unlearn_methods.ceu import CEU
        return CEU(args,model,device)
    elif unlearn_method_name == "FedEraser":
        from unlearn_methods.federaser import FedEraser
        return FedEraser(args,model,device)
    elif unlearn_method_name == "FedGU":
        from unlearn_methods.fedgu import FedGU
        return FedGU(args,model,device)
    elif unlearn_method_name == "FedLU":
        from unlearn_methods.fedlu import FedLU
        return FedLU(args,model,device)
    elif unlearn_method_name == "Fused":
        from unlearn_methods.fused import Fused
        return Fused(args,model,device)
    elif unlearn_method_name == "FedDM":
        from unlearn_methods.feddm import FedDM
        return FedDM(args,model,device)
    elif unlearn_method_name == "RFPS":
        from unlearn_methods.rfps import RFPS
        return RFPS(args,model,device)
    elif unlearn_method_name == "MoDe":
        from unlearn_methods.mode import MoDe
        return MoDe(args,model,device)
    else:
        raise ValueError(f"Unlearn method {unlearn_method_name} not supported.")

class UnlearnManager:
    """
    This class manages the unlearning process for a given model and dataset.
    It handles the initialization of the unlearning process, the execution of
    unlearning methods, and the evaluation of the model after unlearning.
    """

    def __init__(self, trainer):
        
        self.args = copy.deepcopy(trainer.args)
        self.device = trainer.device
        self.message_pool = copy.deepcopy(trainer.message_pool)
        self.unlearn_message_pool = {}
        self.clients = copy.deepcopy(trainer.clients)
        self.server = copy.deepcopy(trainer.server)
        self.server.message_pool = copy.deepcopy(trainer.server.message_pool)
        self.server.unlearn_message_pool = self.unlearn_message_pool
        for client in self.clients:
            client.message_pool = copy.deepcopy(trainer.server.message_pool)
            client.unlearn_message_pool = self.unlearn_message_pool
            client.ori_model = copy.deepcopy(client.task.model)
        self.evaluation_result = {"best_round":0}

        if self.args.unlearn_task == "client":
            self.args.evaluation_mode = "global_model_on_local_data"

        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_val_{metric}"] = 0
                self.evaluation_result[f"best_test_{metric}"] = 0
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                self.evaluation_result[f"best_{metric}"] = 0
        self.logger = trainer.logger
    # def unlearn_request(self, client_id):
    #     """
    #     Handle unlearning requests from clients.
        
    #     Args:
    #         client_id (int): The ID of the client requesting unlearning.
    #         data (dict): The data to be unlearned.
    #     """
    #     data = self.clients[client_id].task.processed_data
    #     if self.args.unlearn_task == "node":
    #         from openfgl.data.simulation import node_unlearn
    #         unlearn_data,retain_data = node_unlearn(self.args, data)
    #     elif self.args.unlearn_task == "edge":
    #         from openfgl.data.simulation import edge_unlearn
    #         unlearn_data,retain_data = edge_unlearn(self.args, data)
    #     elif self.args.unlearn_task == "graph":
    #         from openfgl.data.simulation import graph_unlearn
    #         unlearn_data,retain_data = graph_unlearn(self.args, data)
    #     elif self.args.unlearn_task == "client":
    #         from openfgl.data.simulation import client_unlearn
    #         unlearn_data,retain_data = client_unlearn(self.args, data)
    #     return unlearn_data,retain_data

    
    def unlearn(self,**kwargs):
        # for round_id in range(self.args.num_rounds):
        if self.args.unlearn_task == "client":
            self.unlearn_clients = sorted(random.sample(list(range(self.args.num_clients)), max(int(self.args.num_clients * self.args.unlearn_ratio),1)))
            print("Unlearn Clients:",self.unlearn_clients)
            sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in self.unlearn_clients]
            avg_mia_auc_before = self.evaluate_client_unlearn(sampled_clients)
            self.message_pool["round"] = 0
            self.message_pool["sampled_clients"] = sampled_clients
            start_time = time.process_time()
            if self.args.unlearn_method_name == "FedEraser":
                old_GMs, old_CMs = kwargs.get("old_GMs", None), kwargs.get("old_CMs", None)
                federaser = load_method(self.args, [old_GMs, old_CMs], self.device)
                for forget_client in self.unlearn_clients:
                    unlearn_GMs,_clients,_server = federaser.unlearn(self.clients, self.server, forget_client)
                    self.clients = _clients
                    self.server = _server
                self.server.task.model = unlearn_GMs[-1]

                # for unlearn_GM in unlearn_GMs:
                #     self.server.task.model = unlearn_GM
                #     self.evaluate(sampled_clients)
                #     print("-"*50)
           
            else:
                unlearn_method = load_method(self.args, self.server.task.model, self.device)
                _clients,_server = unlearn_method.client_unlearn(self.clients, self.server, self.unlearn_clients)
                self.server.task.model = _server.task.model
                for client_id in sampled_clients:
                    self.clients[client_id].task.model = _clients[client_id].task.model
            time_all = time.process_time() - start_time
            with torch.no_grad():
                evaluation_result = self.evaluate(sampled_clients)
                # self.evaluate_unlearn()
                avg_mia_auc = self.evaluate_client_unlearn(sampled_clients)
            auc_kp_before = 0
            auc_kp = 0
            print("-"*50)
        
        else:
            sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
            # print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round"] = 0
            self.message_pool["sampled_clients"] = sampled_clients
            
            for client_id in sampled_clients:
                self.clients[client_id].unlearn_request()
            if self.args.unlearn_task =="node":
                with torch.no_grad():
                    avg_mia_auc_before = self.evaluate_meta_unlearn()
                    auc_kp_before = self.evaluate_kp()
            else:
                avg_mia_auc_before = 0
                auc_kp_before = 0
            time_local_unlearn = 0
            time_gen = 0
            time_inf = 0
            
            for client_id in sampled_clients:
                # self.clients[client_id].unlearn_request()
                start_time = time.process_time()
                influenced_clients = None
                if self.args.unlearn_method_name == "FedGU":
                    influenced_clients,prototypes,aggregated_global_prototype = self.influence_select(client_id, sampled_clients)
                    unlearn_prototype = self.clients[client_id].get_prototype("unlearn")
                    prototype_grad = self.server.compute_multiclass_p_guide(unlearn_prototype,prototypes)
                    # print(prototype_grad)
                    self.clients[client_id].local_unlearn(prototype_grad,aggregated_global_prototype)
                else:
                    self.clients[client_id].local_unlearn()
                time_local_unlearn += time.process_time() - start_time
            
                # self.clients[client_id].send_message()
            
            # for client_id in sampled_clients:
                if self.args.influenced_unlearn:
                    start_time = time.process_time()
                    self.clients[client_id].send_unlearn_message()
                    # print(self.clients[client_id].unlearn_message_pool)
                    self.server.generate_adversarial_data(client_id)
                    
                    self.server.send_unlearn_message(client_id)
                    time_gen += time.process_time() - start_time
                    
                    if influenced_clients == None:
                        influenced_clients = sampled_clients
                    t_max = 0
                    for influenced_client_id in influenced_clients:
                        if influenced_client_id != client_id:
                            start_time = time.process_time()
                            self.clients[influenced_client_id].influence_unlearn()
                            self.clients[influenced_client_id].send_message()
                            _time = time.process_time() - start_time
                            if _time>time_inf:
                                t_max = _time
                    time_inf+=t_max      
                
            print(time_local_unlearn,time_gen,time_inf)
            time_all = time_local_unlearn + time_gen + time_inf
            self.server.execute()
            
            with torch.no_grad():
                evaluation_result = self.evaluate(sampled_clients)
                # unlearn_evaluation_result = evaluate_forgotten_node_attacks(self.args,self.clients)
                # print(unlearn_evaluation_result)
                if self.args.unlearn_task =="node":
                    avg_mia_auc = self.evaluate_meta_unlearn()
                    auc_kp = self.evaluate_kp()
                else:
                    avg_mia_auc = 0
                    auc_kp = 0
            print("Delta AUC of KP",auc_kp_before,auc_kp,auc_kp_before-auc_kp)
            print("-"*50)
        return evaluation_result,avg_mia_auc,avg_mia_auc_before,time_all,auc_kp_before-auc_kp
    
    def influence_select(self, client_id, sampled_clients):
        prototypes = []
        for client in sampled_clients:
            prototype = self.clients[client].get_prototype()
            prototypes.append(prototype)
        prototypes = torch.stack(prototypes, dim=0)
        influenced_clients, aggregated_global_prototype= self.server.influence_select(client_id,sampled_clients, prototypes)
        return influenced_clients,prototypes,aggregated_global_prototype


    def evaluate(self,sampled_clients):
        evaluation_result = None
        evaluation_result = {"current_round": self.message_pool["round"]}
        
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] = 0
                evaluation_result[f"current_test_{metric}"] = 0
        elif self.args.task in ["node_clust"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] = 0

        tot_samples = 0
        one_time_infer = False
        
        # if self.args.unlearn_task == "client":
        #     sampled_clients = [client_id for client_id in list(range(self.args.num_clients)) if client_id not in self.unlearn_clients]
        # else:
        #     sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
        for client_id in sampled_clients:
            if self.args.evaluation_mode == "local_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.clients[client_id].task.evaluate()
            elif self.args.evaluation_mode == "local_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.clients[client_id].task.evaluate(self.server.task.splitted_data)
            elif self.args.evaluation_mode == "global_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                if self.server.personalized:
                    raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
                result = self.server.task.evaluate(self.clients[client_id].task.splitted_data)
            elif self.args.evaluation_mode == "global_model_on_global_data":
                num_samples = self.server.task.num_samples
                if self.server.personalized:
                    raise ValueError(f"personalized algorithm {self.args.fl_algorithm} doesn't support global model evaluation.")
                # only one-time infer
                one_time_infer = True
                result = self.server.task.evaluate()
            
            if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
                for metric in self.args.metrics:
                    val_metric, test_metric = result[f"{metric}_val"], result[f"{metric}_test"]
                    evaluation_result[f"current_val_{metric}"] += val_metric * num_samples
                    evaluation_result[f"current_test_{metric}"] += test_metric * num_samples
            elif self.args.task in ["node_clust"]:
                for metric in self.args.metrics:
                    metric_value = result[f"{metric}"]
                    evaluation_result[f"current_{metric}"] += metric_value * num_samples
                
            if one_time_infer:
                tot_samples = num_samples
                break
            else:
                tot_samples += num_samples
        
        
        
        if self.args.task in ["graph_cls", "graph_reg", "node_cls", "link_pred"]:
            for metric in self.args.metrics:
                evaluation_result[f"current_val_{metric}"] /= tot_samples
                evaluation_result[f"current_test_{metric}"] /= tot_samples
                
            if evaluation_result[f"current_val_{self.args.metrics[0]}"] > self.evaluation_result[f"best_val_{self.args.metrics[0]}"]:
                for metric in self.args.metrics:
                    self.evaluation_result[f"best_val_{metric}"] = evaluation_result[f"current_val_{metric}"]
                    self.evaluation_result[f"best_test_{metric}"] = evaluation_result[f"current_test_{metric}"]
                self.evaluation_result[f"best_round"] = evaluation_result[f"current_round"]
            
            current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
                "\t".join([f"curr_val_{metric}: {evaluation_result[f'current_val_{metric}']:.4f}\tcurr_test_{metric}: {evaluation_result[f'current_test_{metric}']:.4f}" for metric in self.args.metrics])
        
            best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
                "\t".join([f"best_val_{metric}: {self.evaluation_result[f'best_val_{metric}']:.4f}\tbest_test_{metric}: {self.evaluation_result[f'best_test_{metric}']:.4f}" for metric in self.args.metrics])
    
            print(current_output)
            print(best_output)
        else:
            for metric in self.args.metrics:
                evaluation_result[f"current_{metric}"] /= tot_samples
        
            if evaluation_result[f"current_{self.args.metrics[0]}"] > self.evaluation_result[f"best_{self.args.metrics[0]}"]:
                for metric in self.args.metrics:
                    self.evaluation_result[f"best_{metric}"] = evaluation_result[f"current_{metric}"]
                self.evaluation_result[f"best_round"] = evaluation_result[f"current_round"]
            
            current_output = f"curr_round: {evaluation_result['current_round']}\t" + \
                "\t".join([f"curr_{metric}: {evaluation_result[f'current_{metric}']:.4f}" for metric in self.args.metrics])
        
            best_output = f"best_round: {self.evaluation_result['best_round']}\t" + \
                "\t".join([f"best_{metric}: {self.evaluation_result[f'best_{metric}']:.4f}" for metric in self.args.metrics])
        
            print(current_output)
            print(best_output)
            
        self.logger.add_log(evaluation_result)
        
        return self.evaluation_result
    
    def evaluate_meta_unlearn(self):
        aucs = 0
        for client_id in range(self.args.num_clients):
            unlearn_mask = self.clients[client_id].unlearn_processed_data["unlearn_mask"]
            test_mask = self.clients[client_id].task.processed_data["test_mask"]
            mia_num = min(unlearn_mask.sum(),test_mask.sum())
            ori_emb, original_logits = self.clients[client_id].ori_model(self.clients[client_id].task.processed_data["data"])
            unlearn_emb, unlearn_logits = self.clients[client_id].task.model(self.clients[client_id].unlearn_processed_data["data"])
            
            original_logits = F.softmax(original_logits, dim=1)
            unlearn_logits = F.softmax(unlearn_logits, dim=1)
            
            ori_logits_member = original_logits[unlearn_mask][:mia_num]
            ori_logits_non = original_logits[test_mask][:mia_num]
            unlearn_logits_member = unlearn_logits[unlearn_mask][:mia_num]
            unlearn_logits_non = unlearn_logits[test_mask][:mia_num]
            
            mia_test_y = torch.cat([torch.ones(mia_num).to(self.device), torch.zeros(mia_num).to(self.device)])
            posterior1 = torch.cat((ori_logits_member, ori_logits_non), dim=0).cpu().detach()
            posterior2 = torch.cat((unlearn_logits_member, unlearn_logits_non), dim=0).cpu().detach()
            
            posterior = np.array([np.linalg.norm(posterior1[i] - posterior2[i]) for i in range(mia_num * 2)])
            # print(client_id,posterior)
            auc = roc_auc_score(mia_test_y.cpu().numpy(), posterior.reshape(-1,1))
            aucs += abs(auc-0.5)
            # print(f"client {client_id} auc: {auc}, mia_num: {mia_num}")
        print("avg_auc: ", aucs / self.args.num_clients)
        return aucs / self.args.num_clients

    # def evaluate_attack(self):
    #     attack_model = train_attack_model

    def evaluate_client_unlearn(self,sampled_clients):
        aucs = 0
        for unlearn_client_id in self.unlearn_clients:
            for client_id in sampled_clients:
                if client_id == unlearn_client_id:
                    continue
                unlearn_mask = self.clients[unlearn_client_id].task.processed_data["train_mask"]
                test_mask = self.clients[client_id].task.processed_data["test_mask"]
                mia_num = min(unlearn_mask.sum(),test_mask.sum())

                ori_emb, original_logits_mem = self.clients[client_id].ori_model(self.clients[unlearn_client_id].task.processed_data["data"])
                unlearn_emb, unlearn_logits_mem = self.clients[client_id].task.model(self.clients[unlearn_client_id].task.processed_data["data"])
                _,original_logits_non = self.clients[client_id].ori_model(self.clients[client_id].task.processed_data["data"])
                _,unlearn_logits_non = self.clients[client_id].task.model(self.clients[client_id].task.processed_data["data"])
                
                ori_logits_member = F.softmax(original_logits_mem, dim=1)[unlearn_mask][:mia_num]
                ori_logits_non = F.softmax(original_logits_non, dim=1)[test_mask][:mia_num]
                unlearn_logits_member = F.softmax(unlearn_logits_mem, dim=1)[unlearn_mask][:mia_num]
                unlearn_logits_non = F.softmax(unlearn_logits_non, dim=1)[test_mask][:mia_num]

                mia_test_y = torch.cat([torch.ones(mia_num).to(self.device), torch.zeros(mia_num).to(self.device)])
                posterior1 = torch.cat((ori_logits_member, ori_logits_non), dim=0).cpu().detach()
                posterior2 = torch.cat((unlearn_logits_member, unlearn_logits_non), dim=0).cpu().detach()
                
                posterior = np.array([np.linalg.norm(posterior1[i] - posterior2[i]) for i in range(mia_num * 2)])
                
                auc = roc_auc_score(mia_test_y.cpu().numpy(), posterior.reshape(-1,1))
                aucs += abs(auc-0.5)

        return aucs / (len(self.unlearn_clients) * len(sampled_clients))
    
    def evaluate_kp(self):
        aucs = 0
        for unlearn_client_id in range(self.args.num_clients):
            auc = 0
            for client_id in range(self.args.num_clients):
                if client_id == unlearn_client_id:
                    continue
                unlearn_mask = self.clients[unlearn_client_id].unlearn_processed_data["train_mask"]
                test_mask = self.clients[unlearn_client_id].unlearn_processed_data["test_mask"]
                mia_num = min(unlearn_mask.sum(),test_mask.sum())

                
                unlearn_emb, unlearn_logits_mem = self.clients[client_id].task.model(self.clients[unlearn_client_id].unlearn_processed_data["data"])
                
                _,unlearn_logits_non = self.clients[client_id].task.model(self.clients[unlearn_client_id].unlearn_processed_data["data"])
                
                unlearn_logits_member = F.softmax(unlearn_logits_mem, dim=1)[unlearn_mask][:mia_num]
                unlearn_logits_non = F.softmax(unlearn_logits_non, dim=1)[test_mask][:mia_num]

                mia_test_y = torch.cat([torch.ones(mia_num).to(self.device), torch.zeros(mia_num).to(self.device)])
                
                # posterior1 = torch.cat((unlearn_logits_member, unlearn_logits_non), dim=0).cpu().detach()
                
                # posterior = np.array([np.linalg.norm(posterior1[i]) for i in range(mia_num*2)])
                member_confidence, _ = torch.max(unlearn_logits_member, dim=1)
                non_member_confidence, _ = torch.max(unlearn_logits_non, dim=1)
                posterior = torch.cat((member_confidence, non_member_confidence), dim=0).cpu().detach().numpy()
                
                auc += abs(roc_auc_score(mia_test_y.cpu().numpy(), posterior.reshape(-1,1))-0.5)

            aucs += auc/(self.args.num_clients-1)

        return aucs / self.args.num_clients
            
        

    