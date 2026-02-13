import torch
import copy
import torch.nn.functional as F
import torch.nn as nn

class D2DGN():
    
    def __init__(self,args,model,device):
        self.args = args
        self.strategy = 1
        self.model = model
        self.device = device
    
        
    def unlearn(self,unlearn_processed_data,processed_data):
        """
        Handles the unlearning process by updating the model to eliminate the influence of specified nodes or edges.
        This method supports different unlearning strategies, measures the time taken for training and unlearning,
        and updates the model's performance metrics accordingly.
        """

        preserver = copy.deepcopy(self.model)
        destroyer = copy.deepcopy(self.model)
        # destroyer = self.reset_model_parameters(destroyer)
        destroyer.reset_parameters()

        alpha = 0.5
        graph = unlearn_processed_data["data"].to(self.device)
        train_mask = unlearn_processed_data["train_mask"].to(self.device)
        unlearn_mask = unlearn_processed_data["unlearn_mask"].to(self.device)
        _,preserver_knowledge = preserver.forward(graph)
        _,destroyer_knowledge = destroyer.forward(graph)

        preserver_knowledge = F.softmax(preserver_knowledge.detach(),dim=-1).to(self.device)
        destroyer_knowledge = F.softmax(destroyer_knowledge.detach(),dim=-1).to(self.device)


        self.model.train()
        self.model = self.model.to(self.device)
        optim = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        for epoch in range(self.args.num_epochs):
            optim.zero_grad()
            _,logits = self.model.forward(graph)
            # print(logits.shape,graph.y.shape,train_mask.shape,logits)
            out_logits = F.log_softmax(logits, dim=-1)
            loss1 = F.kl_div(out_logits[train_mask],preserver_knowledge[train_mask],reduction='mean')
            loss2 = F.kl_div(out_logits[unlearn_mask],destroyer_knowledge[unlearn_mask],reduction='mean')
            
            loss = alpha * loss1 + (1 - alpha) * loss2
            loss.backward()
            optim.step()
        
        return self.model
    
        