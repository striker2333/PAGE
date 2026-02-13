from copy import deepcopy
from torch.optim import Adam
import torch.nn.functional as F
class FedLU:
    def __init__(self, args, model, device):
        self.args = args
        self.model = model[0]
        self.global_model = model[1]
        self.device = device
        for param in self.global_model.parameters():
            param.requires_grad = False


    def unlearn(self, unlearn_processed_data,processed_data):
        self.model = self.model.to(self.device)
        # unlearn_processed_data["data"] = unlearn_processed_data["data"].to(self.device)
        # unlearn_processed_data["data"].y = unlearn_processed_data["data"].y.to(self.device)
        
        graph = unlearn_processed_data["data"].to(self.device)
        train_mask = unlearn_processed_data["train_mask"].to(self.device)
        
        self.model.train()
        optim = Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        for epoch in range(self.args.num_epochs):
            optim.zero_grad()
            _,logits = self.model.forward(graph)
            _,global_logits = self.global_model.forward(graph)
            # print(logits.shape,graph.y.shape,train_mask.shape,logits)
            loss_train = self.loss_fn(logits,graph.y,train_mask)
            loss_kd = self.loss_fn(logits,global_logits.argmax(dim=1),train_mask)
            loss_all = loss_train + 0.5 * loss_kd
            loss_all.backward()
            optim.step()
        
        return self.model

    def loss_fn(self, logits, labels, mask):
        loss = F.cross_entropy(logits[mask], labels[mask].long())
        return loss
                