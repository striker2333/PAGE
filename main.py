import os
import time
import random
import numpy as np
import torch
import openfgl.config as config
from openfgl.flcore.trainer import FGLTrainer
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

# client = ["FedEraser","Fused","MoDe","RFPS","PAGE"]
# meta = ["Retrain","GIF","CEU","D2DGN","MEGU","FedLU","FedDM","PAGE"]

args.dataset = ["Cora"]
args.simulation_mode = "subgraph_fl_louvain"

args.num_clients = 20
args.unlearn_method_name = "PAGE"
args.influenced_unlearn = 1

args.num_rounds = 20
args.lr = 5e-3
args.weight_decay = 5e-4    
args.num_epochs = 50
args.unlearn_lambda = 1.0

# args.unlearn_task = "edge"
# args.edge_poison = True
# args.unlearn_task = "client"
# args.evaluation_mode = "global_model_on_local_data"
# args.unlearn_ratio = 0.2


args.fl_algorithm = "fedavg"
args.model = ["gcn"]

args.metrics = ["accuracy"]

if args.unlearn_method_name == "FedLU":
    args.fl_algorithm = "fedlu"
if args.unlearn_method_name == "Fused":
    args.model = ["mlp"]

accuracy = []
mia_auc = []
mia_auc_before = []
times = []
auc_kps = []
if args.unlearn_method_name == "FedEraser":
    trainer = FedEraserTrainer(args)
    old_GMs, old_CMs = trainer.train()
    print("-"*10+"Start to Unlearn"+"-"*10)
    
    for run in range(args.num_runs):
        print(f"Run {run+1}/{args.num_runs}")
        
        unlearn_manager = UnlearnManager(trainer)
        evaluation_result,avg_mia_auc,avg_mia_auc_before,time_all,auc_kp = unlearn_manager.unlearn(old_GMs=old_GMs, old_CMs=old_CMs)
        # print(evaluation_result)
        times.append(time_all)
        accuracy.append(evaluation_result["best_test_accuracy"]*100)
else:
    trainer = FGLTrainer(args)
    trainer.train()
    print("-"*10+"Start to Unlearn"+"-"*10)
    # unlearn_manager = UnlearnManager(trainer)
    # evaluation_result = unlearn_manager.unlearn()
    
    for run in range(args.num_runs):
        print(f"Run {run+1}/{args.num_runs}")
        unlearn_manager = UnlearnManager(trainer)
        evaluation_result,avg_mia_auc,avg_mia_auc_before,time_all,auc_kp = unlearn_manager.unlearn()
        times.append(time_all)
        # print(evaluation_result)
        accuracy.append(evaluation_result["best_test_accuracy"]*100)

print(f"Average Accuracy after Unlearning: {np.mean(accuracy):.2f} ± {np.std(accuracy):.2f}")
print(f"Average Time: {np.mean(times):.2f} ± {np.std(times):.2f}")
