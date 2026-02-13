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

# client = ["FedEraser","Fused","MoDe","RFPS","FedGU"]
# meta = ["Retrain","GIF","CEU","D2DGN","MEGU","FedLU","FedDM","FedGU"]
# Computers Physics Photo
# subgraph_fl_label_skew subgraph_fl_louvain
args.dataset = ["Amazon-ratings"]
args.simulation_mode = "subgraph_fl_louvain"

args.num_clients = 20
args.unlearn_method_name = "FedGU"

args.influenced_unlearn = 1

# args.train_val_test = "0.7-0.1-0.2"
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
        mia_auc.append(avg_mia_auc*100)
        mia_auc_before.append(avg_mia_auc_before*100)
        auc_kps.append(auc_kp*100)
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
        mia_auc.append(avg_mia_auc*100)
        mia_auc_before.append(avg_mia_auc_before*100)
        auc_kps.append(auc_kp*100)
        # print(evaluation_result)
        accuracy.append(evaluation_result["best_test_accuracy"]*100)

print(f"Average Accuracy after Unlearning: {np.mean(accuracy):.2f} ± {np.std(accuracy):.2f}")
print(f"Before Unlearn Average MIA AUC: {np.mean(mia_auc_before):.2f} ± {np.std(mia_auc_before):.2f}")
print(f"Average MIA AUC: {np.mean(mia_auc):.2f} ± {np.std(mia_auc):.2f}")
print(f"Average Time: {np.mean(times):.2f} ± {np.std(times):.2f}")
print(f"Average KP AUC: {np.mean(auc_kps):.2f} ± {np.std(auc_kps):.2f}")
    # unlearn_manager.unlearn()