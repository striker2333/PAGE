import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionModel(nn.Module):
    def __init__(self,args,device):
        super(DiffusionModel, self).__init__()
        self.args = args
        self.noise_predictor = nn.Sequential(
            nn.Linear(args.hid_dim, 128),
            nn.ReLU(),
            # 对称处理层
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, args.hid_dim)
        )
        self.betas = self._cosine_beta_schedule(args.num_timesteps)
        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0).to(device)

    def _cosine_beta_schedule(self, num_timesteps, s=0.008):
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps)
        alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)
    
    def forward_diffusion(self, x0, t):
        noise = torch.randn_like(x0)
        # 对无向图使用更强的噪声
        sqrt_alpha_cum = torch.sqrt(self.alpha_cum_prod[t]).unsqueeze(1)
        sqrt_one_minus_alpha = torch.sqrt(1.0 - self.alpha_cum_prod[t]).unsqueeze(1)
        # print(x0.shape, noise.shape, sqrt_alpha_cum.shape, sqrt_one_minus_alpha.shape)
        xt = sqrt_alpha_cum * x0 + sqrt_one_minus_alpha * noise

        return xt, noise
    
    def symmetric_reverse_diffusion(self, xt, t):

        time_emb = (t.float() / self.args.num_timesteps).to(xt.device)
        time_emb = time_emb.repeat(xt.size(0), 1)
        
        
        # sym_xt = 0.5 * (xt + xt.t()) if len(xt.shape) == 2 else xt
        # model_input = torch.cat([xt, time_emb], dim=1)
        model_input = xt
        return self.noise_predictor(model_input)
    
    def compute_symmetric_loss(self, x0):

        t = torch.randint(0, self.args.num_timesteps, (x0.size(0),)).to(x0.device)

        xt, true_noise = self.forward_diffusion(x0, t)
        pred_noise = self.symmetric_reverse_diffusion(xt, t)
        return F.mse_loss(pred_noise, true_noise)
    
    def generate_symmetric_noise(self, emb, num_steps=None):
        self.eval()
        with torch.no_grad():
            num_steps = num_steps or self.args.num_timesteps
            

            x = emb.clone()
            for t in range(num_steps):
                x, _ = self.forward_diffusion(x, torch.tensor([t]))


            for t in reversed(range(num_steps)):
                pred_noise = self.symmetric_reverse_diffusion(x, torch.tensor([t]))
                x = (1. / torch.sqrt(self.alphas[t])) * (
                    x - ((1. - self.alphas[t]) / torch.sqrt(1. - self.alpha_cum_prod[t])) * pred_noise
                )
                if t > 0:
                    z = torch.randn_like(x)
                    x += torch.sqrt(self.betas[t]) * z
        return x

class FedDM:
    def __init__(self, args, model, device):
        self.args = args
        self.model = model
        self.device = device
        self.diffusion_model = DiffusionModel(self.args,self.device).to(self.device)
        self.model = self.model.to(self.device)
    def unlearn(self,unlearn_processed_data,processed_data):
        graph = unlearn_processed_data["data"].to(self.device)
        self.train_diffusion_model(unlearn_processed_data)
        with torch.no_grad():
            emb,logits = self.model.forward(graph)
            noisy_emb = self.diffusion_model.generate_symmetric_noise(emb, num_steps=self.args.num_timesteps)
        
        train_mask = unlearn_processed_data["train_mask"].to(self.device)
        unlearn_mask = unlearn_processed_data["unlearn_mask"].to(self.device)

        self.model.train()
        optim = torch.optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        for epoch in range(self.args.num_epochs):
            optim.zero_grad()
            embedding,logits = self.model.forward(graph)
            loss = F.kl_div(embedding[unlearn_mask], noisy_emb[unlearn_mask], reduction='batchmean')
            loss.backward()
            optim.step()
        
        return self.model
    

    def train_diffusion_model(self, unlearn_processed_data):
        with torch.no_grad():
            graph = unlearn_processed_data["data"].to(self.device)
            embedding,logits = self.model.forward(graph)
            unlearn_embedding = embedding[unlearn_processed_data["unlearn_mask"]].to(self.device)
        self.diffusion_model.train()
        optim = torch.optim.Adam(self.diffusion_model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        for epoch in range(self.args.num_epochs):
            optim.zero_grad()
            loss = self.diffusion_model.compute_symmetric_loss(unlearn_embedding)
            loss.backward()
            optim.step()