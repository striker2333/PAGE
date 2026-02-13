import os
import random
import numpy as np
import torch
import openfgl.config as config
from openfgl.flcore.federaser_trainer import FedEraserTrainer
from unlearn_methods.unlearn_manager import UnlearnManager

def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


args = config.args
seed_everything(args.seed)

args.root = "logs"


args.dataset = ["Cora"]
args.simulation_mode = "subgraph_fl_louvain"
args.num_clients = 5
args.unlearn_method_name = "FedEraser"
args.influenced_unlearn = False

args.num_rounds = 20
args.lr = 1e-3
args.weight_decay = 5e-4
args.num_epochs = 10

args.unlearn_task = "client"
args.evaluation_mode = "global_model_on_local_data"
args.unlearn_ratio = 0.2

args.fl_algorithm = "fedavg"
args.model = ["gcn"]

args.metrics = ["accuracy"]

accuracy = []
trainer = FedEraserTrainer(args)

old_GMs, old_CMs = trainer.train()

print("-"*10+"Start to Unlearn"+"-"*10)


# unlearn_manager = UnlearnManager(trainer)
# unlearn_manager.unlearn(old_GMs=old_GMs, old_CMs=old_CMs)

for run in range(args.num_runs):
    print(f"Run {run+1}/{args.num_runs}")
    unlearn_manager = UnlearnManager(trainer)
    evaluation_result = unlearn_manager.unlearn(old_GMs=old_GMs, old_CMs=old_CMs)
    # print(evaluation_result)
    accuracy.append(evaluation_result["best_test_accuracy"])
print(f"Average Accuracy after Unlearning: {np.mean(accuracy):.4f} ± {np.std(accuracy):.4f}")
