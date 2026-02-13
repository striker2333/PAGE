import torch
import torch.nn.functional as F
from torch.autograd import grad
import copy
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

class GIF:
    def __init__(self, args, model, device):
        """
        In the GIF process, we need to use the complete data from the model's last training 
        before data forgetting as input for model forward propagation to obtain the last 
        training response results for gradient updates. Therefore, the input 'data' should 
        be the complete data from the model's last training before any forgetting occurs.
        
        Args:
            args: Arguments for GIF configuration.
            model: The model to be unlearned.
            device: Device to run the computations on.
        """
        self.args = args
        self.model = model.to(device)
        self.device = device
        
    def unlearn(self, unlearn_processed_data,processed_data):
        """
        Execute the GIF unlearning process.
    
        Args:
            unlearn_processed_data (dict): Dictionary containing data masks for unlearning.      
            data(dict): Dictionary containing the complete data from the model's last training before forgetting.The data should include the full graph structure and node features.    
        Returns:
            model: The model after completing the unlearning process
        """
        self.data=processed_data
        self.unlearn_processed_data = unlearn_processed_data
        retain_mask = unlearn_processed_data["train_mask"].to(self.device)
        forget_mask = unlearn_processed_data["unlearn_mask"].to(self.device)

        result_tuple = self.compute_gradient(retain_mask, forget_mask)
        
        self.gif_approxi(result_tuple)
        return self.model

    def compute_gradient(self, retain_mask, forget_mask):
        graph = self.data["data"].to(self.device)  
        self.model.train()
        if self.args.unlearn_task in ["node","feature"]:
            _, logits = self.model(graph)
            
            full_mask = self.data["train_mask"].to(self.device)
            loss_all = F.cross_entropy(logits[full_mask], graph.y[full_mask].long())
            grad_all = grad(loss_all, self.model.parameters(), create_graph=True,retain_graph=True)

            loss_retain = F.cross_entropy(logits[retain_mask], graph.y[retain_mask].long())
            grad_retain = grad(loss_retain, self.model.parameters(),create_graph=True, retain_graph=True)

            loss_forget = F.cross_entropy(logits[forget_mask], graph.y[forget_mask].long())
            grad_forget = grad(loss_forget, self.model.parameters(),create_graph=True,retain_graph=True)
        elif self.args.unlearn_task in ["edge"]:
            _, logits = self.model(graph)
            
            full_mask = self.data["train_mask"].to(self.device)
            loss_all = F.cross_entropy(logits[full_mask], graph.y[full_mask].long())
            grad_all = grad(loss_all, self.model.parameters(), create_graph=True,retain_graph=True)
            
            retain_graph = self.unlearn_processed_data["data"].to(self.device)
            _, retain_logits = self.model(retain_graph)
            loss_retain = F.cross_entropy(retain_logits[full_mask], graph.y[full_mask].long())
            grad_retain = grad(loss_retain, self.model.parameters(),create_graph=True, retain_graph=True)

            unlearn_graph = copy.deepcopy(self.unlearn_processed_data["data"])

            unlearn_graph.edge_index = self.unlearn_processed_data["unlearn_edges"]
            unlearn_graph = unlearn_graph.to(self.device)

            _, unlearn_logits = self.model(unlearn_graph)
            loss_forget = F.cross_entropy(unlearn_logits[full_mask], graph.y[full_mask].long())
            grad_forget = grad(loss_forget, self.model.parameters(),create_graph=True, retain_graph=True)
        
        
        return (grad_all, grad_retain, grad_forget)

    def gif_approxi(self, res_tuple):
        iteration = 100
        damp =0.1
        scale = 100
        if self.args.dataset[0] in ["Amazon-ratings"]:
            scale = 1e3

        grad_all, grad_retain, grad_forget = res_tuple
        v = [r - f for r, f in zip(grad_retain, grad_forget)]
        h_estimate = [torch.zeros_like(p) for p in self.model.parameters()]

        for _ in range(iteration):
            hv = self.hvps(grad_all, list(self.model.parameters()), h_estimate)
            with torch.no_grad():
                h_estimate = [
                    v_i + (1 - damp) * h_est_i - hv_i / scale
                    for v_i, h_est_i, hv_i in zip(v, h_estimate, hv)
                ]

        params_change = [h_est / scale for h_est in h_estimate]
        with torch.no_grad():
            for param, delta in zip(self.model.parameters(), params_change):
                param.data += delta

    def hvps(self, grad_all, model_params, h_estimate):
        element_product = 0
        for grad_elem, v_elem in zip(grad_all, h_estimate):
            element_product += torch.sum(grad_elem * v_elem)

        return_grads = grad(element_product, model_params, create_graph=True)
        return return_grads
