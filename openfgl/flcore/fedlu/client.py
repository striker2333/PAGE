import os
import torch
from copy import deepcopy
from openfgl.flcore.base import BaseClient



class FedLUClient(BaseClient):
    """
    FedLUClient implements the client-side logic for the Federated Learning with Local Updates (FedLu) algorithm.
    This class is responsible for performing local updates on the model and sending the updated model back to the server.
    """

    def __init__(self, args, client_id, local_data, data_dir, message_pool, device):
        """
        Initializes the FedLUClient.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): Unique identifier for the client.
            local_data (object): Local dataset accessible by the client.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between server and clients.
            device (torch.device): Device to run the computations on.
        """
        super(FedLUClient, self).__init__(args, client_id, local_data, data_dir, message_pool, device)

    def execute(self):
        """
        Executes the local training process. This method first synchronizes the local model
        with the global model parameters received from the server, and then trains the model
        on the client's local data.
        """

        global_model = deepcopy(self.task.model)
        with torch.no_grad():
            for (global_param, _gmp) in zip(global_model.parameters(), self.message_pool["server"]["weight"]):
                global_param.data.copy_(_gmp)
        

        self.task.kd_train(global_model)

    def send_message(self):
        """
        Sends a message to the server containing the model parameters after training
        and the number of samples in the client's dataset.
        """
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters())
            }