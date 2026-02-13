import torch
from typing import Tuple, List
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np
def _as_tuple_nocheck(x):
    if isinstance(x, tuple):
        return x
    elif isinstance(x, list):
        return tuple(x)
    else:
        return x,


def _as_tuple(inp, arg_name=None, fn_name=None):
    # Ensures that inp is a tuple of Tensors
    # Returns whether or not the original inp was a tuple and the tupled version of the input
    if arg_name is None and fn_name is None:
        return _as_tuple_nocheck(inp)

    is_inp_tuple = True
    if not isinstance(inp, tuple):
        inp = (inp,)
        is_inp_tuple = False

    for i, el in enumerate(inp):
        if not isinstance(el, torch.Tensor):
            if is_inp_tuple:
                raise TypeError("The {} given to {} must be either a Tensor or a tuple of Tensors but the"
                                " value at index {} has type {}.".format(arg_name, fn_name, i, type(el)))
            else:
                raise TypeError("The {} given to {} must be either a Tensor or a tuple of Tensors but the"
                                " given {} has type {}.".format(arg_name, fn_name, arg_name, type(el)))

    return is_inp_tuple, inp


def _fill_in_zeros(grads, refs, strict, create_graph, stage):
    # Used to detect None in the grads and depending on the flags, either replace them
    # with Tensors full of 0s of the appropriate size based on the refs or raise an error.
    # strict and create graph allow us to detect when it is appropriate to raise an error
    # stage gives us information of which backward call we consider to give good error message
    if stage not in ["back", "back_trick", "double_back", "double_back_trick"]:
        raise RuntimeError("Invalid stage argument '{}' to _fill_in_zeros".format(stage))

    res = tuple()
    for i, grads_i in enumerate(grads):
        if grads_i is None:
            if strict:
                if stage == "back":
                    raise RuntimeError("The output of the user-provided function is independent of "
                                       "input {}. This is not allowed in strict mode.".format(i))
                elif stage == "back_trick":
                    raise RuntimeError("The gradient with respect to the input is independent of entry {}"
                                       " in the grad_outputs when using the double backward trick to compute"
                                       " forward mode gradients. This is not allowed in strict mode.".format(i))
                elif stage == "double_back":
                    raise RuntimeError("The jacobian of the user-provided function is independent of "
                                       "input {}. This is not allowed in strict mode.".format(i))
                else:
                    raise RuntimeError("The hessian of the user-provided function is independent of "
                                       "entry {} in the grad_jacobian. This is not allowed in strict "
                                       "mode as it prevents from using the double backward trick to "
                                       "replace forward mode AD.".format(i))

            grads_i = torch.zeros_like(refs[i])
        else:
            if strict and create_graph and not grads_i.requires_grad:
                if "double" not in stage:
                    raise RuntimeError("The jacobian of the user-provided function is independent of "
                                       "input {}. This is not allowed in strict mode when create_graph=True.".format(i))
                else:
                    raise RuntimeError("The hessian of the user-provided function is independent of "
                                       "input {}. This is not allowed in strict mode when create_graph=True.".format(i))

        res += (grads_i,)

    return res


def _grad_postprocess(inputs, create_graph):
    # Postprocess the generated Tensors to avoid returning Tensors with history when the user did not
    # request it.
    if isinstance(inputs[0], torch.Tensor):
        if not create_graph:
            return tuple(inp.detach() for inp in inputs)
        else:
            return inputs
    else:
        return tuple(_grad_postprocess(inp, create_graph) for inp in inputs)


def _autograd_grad(outputs, inputs, grad_outputs=None, create_graph=False, retain_graph=None):
    # Version of autograd.grad that accepts `None` in outputs and do not compute gradients for them.
    # This has the extra constraint that inputs has to be a tuple
    assert isinstance(outputs, tuple)
    if grad_outputs is None:
        grad_outputs = (None,) * len(outputs)
    assert isinstance(grad_outputs, tuple)
    assert len(outputs) == len(grad_outputs)

    new_outputs: Tuple[torch.Tensor, ...] = tuple()
    new_grad_outputs: Tuple[torch.Tensor, ...] = tuple()
    for out, grad_out in zip(outputs, grad_outputs):
        if out is not None and out.requires_grad:
            new_outputs += (out,)
            new_grad_outputs += (grad_out,)

    if len(new_outputs) == 0:
        # No differentiable output, we don't need to call the autograd engine
        return (None,) * len(inputs)
    else:
        return torch.autograd.grad(new_outputs, inputs, new_grad_outputs, allow_unused=True,
                                   create_graph=create_graph, retain_graph=retain_graph)


def hessian_vector_product(model, edge_index, x, y, v, device, p_idx=None):
    parameters = [p for p in model.parameters() if p.requires_grad]
    if p_idx is not None:
        parameters = parameters[p_idx:p_idx+1]
    graph = Data(x=x, edge_index=edge_index, y=y)
    _,y_hat = model.forward(graph)
    # train_loss = model.loss(y_hat, y)
    train_loss = F.cross_entropy(y_hat, y,reduction='sum')

    _, train_loss = _as_tuple(train_loss, "outputs of the user-provided function", "hvp")

    with torch.enable_grad():
        jac = _autograd_grad(train_loss, parameters, create_graph=True)
        grad_jac = tuple(
            torch.zeros_like(p, requires_grad=True, device=device) for p in parameters
        )
        double_back = _autograd_grad(jac, parameters, grad_jac, create_graph=True)

    grad_res = _autograd_grad(double_back, grad_jac, v, create_graph=False)
    hvp = _fill_in_zeros(grad_res, parameters, False, False, "double_back_trick")
    hvp = _grad_postprocess(hvp, False)
    return hvp, train_loss[0]


def hessian(model, edge_index, x, y, parameters, lam=0.001):
    # parameters = [p for p in model.parameters() if p.requires_grad]
    # if p_idx is not None:
    #     parameters = parameters[p_idx: p_idx + 1]

    y_hat = model(x, edge_index)
    train_loss = model.loss_sum(y_hat, y)

    grads = _autograd_grad((train_loss, ), parameters, retain_graph=True, create_graph=True)

    H = []
    for g, p in zip(grads, parameters):
        jac_i = []
        for j in range(g.nelement()):
            vj = _autograd_grad((g.reshape(-1)[j], ), p, retain_graph=True, create_graph=False)
            assert len(vj) == 1
            jac_i.append(vj[0].detach().cpu())
        H.append(torch.stack(jac_i, dim=0).view(g.size() + p.size()))

    return H, [g.detach() for g in grads]


from sklearn.metrics import precision_score, f1_score

def evaluate_forgotten_node_attacks(args, clients):
    results = {}
    results_unlearn_f1 = []
    results_ori_f1 = []
    results_ori_acc = []
    results_unlearn_acc = []
    for client_id in range(args.num_clients):
        unlearn_data = clients[client_id].unlearn_processed_data["data"]
        unlearn_mask = clients[client_id].unlearn_processed_data["unlearn_mask"]
        forgotten_nodes = torch.where(unlearn_mask)[0]

        true_labels = unlearn_data.y[forgotten_nodes].cpu().numpy()

        original_model = clients[client_id].ori_model
        unlearned_model = clients[client_id].task.model

        # 基准评估
        with torch.no_grad():
            _, original_logits = original_model(unlearn_data)
            original_preds = original_logits.argmax(dim=1)
            original_preds_np = original_preds[forgotten_nodes].cpu().numpy()  

            _, unlearned_logits = unlearned_model(unlearn_data)
            unlearned_preds = unlearned_logits.argmax(dim=1)
            unlearned_preds_np = unlearned_preds[forgotten_nodes].cpu().numpy() 

            original_acc = (original_preds[forgotten_nodes] == unlearn_data.y[forgotten_nodes]).float().mean().item()
            unlearned_acc = (unlearned_preds[forgotten_nodes] == unlearn_data.y[forgotten_nodes]).float().mean().item()

            original_precision = precision_score(true_labels, original_preds_np, average='weighted', zero_division=1)
            unlearned_precision = precision_score(true_labels, unlearned_preds_np, average='weighted', zero_division=1)

            original_f1 = f1_score(true_labels, original_preds_np, average='weighted', zero_division=1)
            unlearned_f1 = f1_score(true_labels, unlearned_preds_np, average='weighted', zero_division=1)

        attacked_data = apply_attack(unlearn_data, forgotten_nodes)

        with torch.no_grad():
            _, original_attacked_logits = original_model(attacked_data)
            original_attacked_preds = original_attacked_logits.argmax(dim=1)
            original_attacked_preds_np = original_attacked_preds[forgotten_nodes].cpu().numpy()

            _, unlearned_attacked_logits = unlearned_model(attacked_data)
            unlearned_attacked_preds = unlearned_attacked_logits.argmax(dim=1)
            unlearned_attacked_preds_np = unlearned_attacked_preds[forgotten_nodes].cpu().numpy()

            original_attacked_acc = (original_attacked_preds[forgotten_nodes] == unlearn_data.y[forgotten_nodes]).float().mean().item()
            unlearned_attacked_acc = (unlearned_attacked_preds[forgotten_nodes] == unlearn_data.y[forgotten_nodes]).float().mean().item()


            original_attacked_precision = precision_score(true_labels, original_attacked_preds_np, average='weighted', zero_division=1)
            unlearned_attacked_precision = precision_score(true_labels, unlearned_attacked_preds_np, average='weighted', zero_division=1)


            original_attacked_f1 = f1_score(true_labels, original_attacked_preds_np, average='weighted', zero_division=1)
            unlearned_attacked_f1 = f1_score(true_labels, unlearned_attacked_preds_np, average='weighted', zero_division=1)

        results[client_id] = {
            "attacked": {
                "original_accuracy": original_attacked_acc,
                "unlearned_accuracy": unlearned_attacked_acc,
                "original_f1": original_attacked_f1,
                "unlearned_f1": unlearned_attacked_f1,
            },
            "improvement": {
                "accuracy": (original_acc - original_attacked_acc) - (unlearned_acc - unlearned_attacked_acc),
                "precision": (original_precision - original_attacked_precision) - (unlearned_precision - unlearned_attacked_precision),
                "f1": (original_f1 - original_attacked_f1) - (unlearned_f1 - unlearned_attacked_f1)
            }
        }
        results_ori_acc.append(original_acc)
        results_unlearn_acc.append(unlearned_acc)
        results_unlearn_f1.append(unlearned_attacked_f1)
        results_ori_f1.append(original_attacked_f1)
    # print(results_ori_f1,results_unlearn_f1)

    print(f"Attack F1 befor Unlearning: {np.mean(results_ori_f1):.4f} ± {np.std(results_ori_f1):.4f}")
    print(f"Attack F1 after Unlearning: {np.mean(results_unlearn_f1):.4f} ± {np.std(results_unlearn_f1):.4f}")
    print(f"Acc befor Unlearning: {np.mean(results_ori_acc):.4f} ± {np.std(results_ori_acc):.4f}")
    print(f"Acc after Unlearning: {np.mean(results_unlearn_acc):.4f} ± {np.std(results_unlearn_acc):.4f}")
    return results


def apply_attack(data, target_nodes, epsilon=0.1):
    attacked_data = data.clone()

    perturbation = torch.randn_like(attacked_data.x[target_nodes]) * epsilon

    attacked_data.x[target_nodes] += perturbation
    # attacked_data.x = torch.clamp(attacked_data.x, 0, 1)

    return attacked_data


