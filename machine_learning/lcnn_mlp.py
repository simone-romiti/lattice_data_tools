"""
This file contains the implementation of a prototype of a gauge-invariant wavefunction \\psi(U) (pure-gauge SU(N) theory),
as a combination of a L-CNN and a MLP networks
"""


import typing
import torch

import lattice_data_tools.links.suN as suN
from lattice_data_tools.machine_learning.lcnn import LCNN
from lattice_data_tools.links.configuration import GaugeConfiguration


class LCNN_MLP(torch.nn.Module):
    """
    Network combining L-CNN (https://arxiv.org/pdf/2012.12901)
    and a Multi-Layer Perceptron (MLP).

    The output is automatically gauge-invariant because of the L-CNN
    """
    def __init__(
            self,
            U: GaugeConfiguration,
            LCNN_layer: LCNN,
            LCNN_N_out: int,
            N_hidden: int, N_neurons: typing.List[int],
            seed: int,
            act_fun_MLP: typing.Callable = torch.nn.Tanh()
    ):
        super(LCNN_MLP, self).__init__()

        self.LCNN_layer = LCNN_layer
        self.beta  = LCNN_layer.gen_random_beta(N_out=LCNN_N_out, seed=seed)

        W = LCNN_layer.get_W(U=U)
        LCNN_N_in = W.shape[-3] # automatically deduced from the output of the LCNN
        
        self.omega_CB = LCNN_layer.gen_random_omega_CB(N_out=LCNN_N_out, N_in=LCNN_N_in, seed=seed)
        dtype = self.omega_CB.dtype

        # registering omega_CB and beta as parameters
        self.omega_CB = torch.nn.Parameter(self.omega_CB)
        self.beta     = torch.nn.Parameter(self.beta)
        
        example_output = LCNN_layer.all_layers_with_CB_AND_Tr(U=U, omega_CB=self.omega_CB, beta=self.beta).flatten(start_dim=1)
        N_input_MLP = 2 * example_output.shape[1] # real and imaginary parts are fed as separate real features

        if N_hidden == 0:
            # No hidden layers: direct linear mapping from LCNN features to output
            self.MLP_layer = torch.nn.Linear(N_input_MLP, 1, dtype=dtype).to(device=U.device)
        else:
            self.MLP_layer = torch.nn.Sequential(
                torch.nn.Linear(N_input_MLP, N_neurons[0], dtype=dtype),
                act_fun_MLP,
                *[torch.nn.Sequential(torch.nn.Linear(N_neurons[i], N_neurons[i+1], dtype=dtype), act_fun_MLP) for i in range(N_hidden - 1)],
                torch.nn.Linear(N_neurons[-1], 1, dtype=dtype)
            ).to(device=U.device)

    def forward(self, U: GaugeConfiguration):
        after_LCNN = self.LCNN_layer.all_layers_with_CB_AND_Tr(U=U, omega_CB=self.omega_CB, beta=self.beta)
        # the MLP parameters are real: feed real and imaginary parts as separate real features
        after_LCNN_flat = torch.cat((after_LCNN.real, after_LCNN.imag), dim=-1).flatten(start_dim=1)
        after_MLP = self.MLP_layer(after_LCNN_flat.to_tensor())
        return after_MLP
#-------
    
