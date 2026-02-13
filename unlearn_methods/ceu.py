import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import grad
from collections import defaultdict
from functools import reduce
from pickletools import optimize
import time
import math
import random
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report
from scipy.optimize import fmin_ncg, fmin_l_bfgs_b, fmin_cg
from unlearn_methods.utils import hessian_vector_product
from torch_geometric.data import Data
def remove_undirected_edges(edges, edges_to_remove):
    temp_edges = copy.deepcopy(edges)
    _edges = set(map(tuple, temp_edges.T.tolist()))
    for e in edges_to_remove:
        if not isinstance(e, tuple):
            e = tuple(e)
        if e in _edges:
            _edges.remove(e)
        if (e[1], e[0]) in _edges:
            _edges.remove((e[1], e[0]))
    return list(_edges)
class CEU:
    def __init__(self,args,model,device):
        self.args = args
        self.model = model
        self.device = device
    def unlearn(self, unlearn_processed_data,processed_data):
        _model = copy.deepcopy(self.model)
        parameters = [p for p in _model.parameters() if p.requires_grad]
        edge_index = processed_data["data"].edge_index
        # print("Edge index shape:", edge_index[0].shape)
        unlearn_nodes = unlearn_processed_data["unlearn_mask"].nonzero(as_tuple=False).squeeze().to(self.device)

        src_mask = torch.isin(edge_index[0], unlearn_nodes)
        dst_mask = torch.isin(edge_index[1], unlearn_nodes)
        edges_to_forget_mask = src_mask | dst_mask

        edges_to_forget = edge_index[:, edges_to_forget_mask]
        _edges = remove_undirected_edges(processed_data["data"].edge_index, edges_to_forget)
        data = copy.deepcopy(unlearn_processed_data["data"])
        data.edge_index = torch.tensor(_edges, dtype=torch.long).t().contiguous()

        infl = _influence(self.args,data,unlearn_processed_data["train_mask"], _model, parameters, _edges, device=self.device)
        new_parameters = _update_model_weight(parameters, infl)
        for p, new_p in zip(_model.parameters(), new_parameters):
            p.data = new_p.data
        return _model

def to_vector(v):
    if isinstance(v, tuple) or isinstance(v, list):
        # return v.cpu().numpy().reshape(-1)
        return np.concatenate([vv.cpu().numpy().reshape(-1) for vv in v])
    else:
        return v.cpu().numpy().reshape(-1)


def to_list(v, sizes, device):
    _v = v
    result = []
    for size in sizes:
        total = reduce(lambda a, b: a*b, size)
        result.append(torch.from_numpy(_v[:total].reshape(size)).float().to(device))
        _v = _v[total:]
    return tuple(result)
    # return torch.tensor(v.reshape(sizes[0]), dtype=torch.float, device=device)


def _mini_batch_hvp(x, **kwargs):
    model = kwargs['model']
    data= kwargs['data']
    # edge_index_prime = kwargs['edge_index_prime'],
    damping = kwargs['damping']
    device = kwargs['device']
    sizes = kwargs['sizes']
    p_idx = kwargs['p_idx']

    # hvp = None
    edge_index = data.edge_index.to(device)
    nodes = data.x.to(device)
    labels = data.y.to(device)
    hvp, L = hessian_vector_product(model, edge_index, nodes, labels, (x.view(sizes[0]),), device, p_idx)

    return hvp[0].view(-1) + damping * x, L


def _hessain_hvp(x, **kwargs):

    damping = kwargs['damping']
    device = kwargs['device']
    B = kwargs['H'].view(x.shape[0], x.shape[0])
    hvp = torch.mm(B, x.view(-1, 1)).view(-1)
    return hvp + damping * x


def _get_fmin_loss_fn2(v, **kwargs):
    device = kwargs['device']

    def get_fmin_loss(x):
        with torch.no_grad():
            x = torch.tensor(x, dtype=torch.float, device=device)
            hvp, _ = _mini_batch_hvp(x, **kwargs)
            obj = torch.norm(hvp - v)
        return obj.detach().cpu().numpy()

    return get_fmin_loss


def _get_fmin_prime_fn(v, **kwargs):
    device = kwargs['device']

    def get_fmin_grad(x):
        x = torch.tensor(x, dtype=torch.float, device=device)
        hvp, _ = _mini_batch_hvp(x, **kwargs)

        return to_vector(hvp - v.view(-1))


def _get_fmin_loss_fn(v, **kwargs):
    device = kwargs['device']

    def get_fmin_loss(x):
        x = torch.tensor(x, dtype=torch.float, device=device)
        if kwargs['H'] is None:
            hvp, L = _mini_batch_hvp(x, **kwargs)
            obj = 0.5 * torch.dot(hvp, x) - torch.dot(v.view(-1), x)
            return obj.detach().cpu().numpy()
        else:
            # _v = torch.from_numpy(v).to(device)
            hvp = _hessain_hvp(x, **kwargs)
            obj = 0.5 * torch.dot(hvp, x) - torch.dot(v.view(-1), x)
            return to_vector(obj)
    return get_fmin_loss


def _get_fmin_grad_fn(v, **kwargs):
    device = kwargs['device']

    def get_fmin_grad(x):
        x = torch.tensor(x, dtype=torch.float, device=device)
        if kwargs['H'] is None:
            hvp, _ = _mini_batch_hvp(x, **kwargs)
            return to_vector(hvp - v.view(-1))
        else:
            hvp = _hessain_hvp(x, **kwargs)
            return to_vector(hvp - v.view(-1))
    return get_fmin_grad


def _get_fmin_hvp_fn(v, **kwargs):
    device = kwargs['device']

    def get_fmin_hvp(x, p):
        p = torch.tensor(p, dtype=torch.float, device=device)
        if kwargs['H'] is None:
            hvp, _ = _mini_batch_hvp(p, **kwargs)
            return to_vector(hvp)
        else:
            hvp = _hessain_hvp(p, **kwargs)
            return to_vector(hvp)
    return get_fmin_hvp



def inverse_hvp_cg(data, model, edge_index, vs, damping, device, H=None):
    inverse_hvp = []
    status = []
    cg_loss = []
    err = 0.
    # for i, hv in enumerate(zip(H, vs)):
    # h, v = hv
    # h = h.to(device)
    for i, (v, p) in enumerate(zip(vs, model.parameters())):
        h = None
        sizes = [v.size()]
        fmin_loss_fn = _get_fmin_loss_fn(v, model=model, data=data, damping=damping,
                                         sizes=sizes, p_idx=i, device=device,
                                         H=h, p=p.data.detach())
        fmin_grad_fn = _get_fmin_grad_fn(v, model=model, data=data, damping=damping,
                                         sizes=sizes, p_idx=i, device=device,
                                         H=h, p=p.data.detach())
        res = fmin_cg(
            f=fmin_loss_fn,
            x0=to_vector(v),
            fprime=fmin_grad_fn,
            gtol=1E-4,
            # norm='fro',
            # callback=cg_callback,
            disp=False,
            full_output=True,
            maxiter=10,
        )
        inverse_hvp.append(to_list(res[0], sizes, device)[0])
        # print('-----------------------------------')
        status.append(res[4])
        cg_loss.append(res[1])

    return inverse_hvp, np.mean(cg_loss), status

def _influence(args, data,train_mask, model, parameters, edges_prime, device=torch.device('cpu')):
    # edge_index = torch.tensor(data.edge_index, device=device).t()
    edge_index_prime = torch.tensor(edges_prime, dtype=torch.long, device=device).t()
    
    # print(train_mask)
    model.eval()
    data = data.to(device)
    # x_train = data.x.to(device)
    # y_train = data.y.to(device)
    # graph = Data(x=x_train, edge_index=edge_index_prime, y=y_train)
    _,y_hat = model.forward(data)

    loss_prime = F.cross_entropy(y_hat[train_mask], data.y[train_mask])
    v = grad(loss_prime, parameters)

    H = None

    influence, loss, status = inverse_hvp_cg(data, model, edge_index_prime, v, 0.1, device, H)

    return influence



def _update_model_weight(parameters, inverse_hvps):
    with torch.no_grad():
        # delta = [p + infl for p, infl in zip(parameters, inverse_hvps)]
        delta = [p - infl for p, infl in zip(parameters, inverse_hvps)]
        for i, p in enumerate(parameters):
            p.copy_(delta[i])
    return parameters
