"""
Implementation of Lie derivatives on functions of the gauge links,
using autodifferentiation:

$${ L_a f(U) = -i\\frac{d}{d \\omega} f( e^{-i \\omega \\tau_a } U ) |_{\\omega = 0} }$$
$${ R_a f(U) = +i\\frac{d}{d \\omega} f( U e^{-i \\omega \\tau_a } ) |_{\\omega = 0} }$$

The $L_a$ and $R_a$ are the canonical momenta associated to the link $U$,
and satisfy:

$${ [L_a , U] = - \\tau_a U }$$
$${ [R_a , U] = + U \\tau_a }$$

"""

import typing

import torch
from torch._functorch.vmap import _flat_vmap
from torch.distributions import laplace
from torch.nn.functional import relu

import lattice_data_tools.links.suN as suN
from lattice_data_tools.links.configuration import GaugeConfiguration, ColorMatrix
from lattice_data_tools.links.canonical_momenta import CanonicalMomenta


class LieDerivatives:
    """
    Class for the calculation of the Lie derivatives (canonical momenta of gauge links)
    """
    def __init__(self, U: GaugeConfiguration):
        """
        Initialization of tensors needed
        
        Main idea: this object is initialized before the training,
        and allows to compute efficiently the derivatives with respect to $\\omega_a(x,\\mu)$ in $0$.
        For instance:

        $${ L_a(x,\\mu) f(..., U(x,\\mu), ...) = \\frac{d}{d\\omega} f(..., V_a U(x,\\mu), ...)|_{\\omega=0} }$$

        where ${ V_a = exp(-i \\omega_a(x,\\mu) \\tau_a) }$

        Input:
            U: GaugeConfiguration object, used only to infer the shape of `omega`, `dtype` and `device`.

        where `Ng` is the number of generators of `SU(Nc)`.
        """
        self.Nc = U.Nc # number of colors of the group
        self.Ng = U.Ng # number of generators in the algebra
        self.omega_shape = (*U.shape[1:-2],) # (L1,...,Ld, d): one omega per link, no batch, no color
        self.omega = torch.zeros(size=self.omega_shape, dtype=U.real.dtype, device=U.device, requires_grad=True)
        self.tau = suN.get_generators(Nc=self.Nc, device=U.device, dtype=U.dtype)
        # list of exponentials exp(-i*omega*tau_a)
        self.V = suN.get_exp_i_omega_tau_a(
            omega = - self.omega,
            tau_a =   self.tau
        ) # exp(-i*omega*tau_a)
    #---

    def L_a_chain_rule(self, a: int, f: typing.Callable, U: GaugeConfiguration, f_is_real: bool):
        """
        Left canonical momenta using the chain rule:

        $$
        -i (d/d omega) f(e^{-i* omega *tau_a} @ U) |_{omega=0} =
        -i * (-i*\\tau_a U)_{ab} (\\partial f / \\partial U_{ab})
        $$

         Notes:
         1. `df/dU=df(U+\\delta)/d\\delta |_{\\delta=0}`
         2. If `w=w1+i*w2`, `z=z1+iz2` --> `w1*z1+w2+z2=Re(w*conj(z))`

         3. Here we compute -i d/domega with the chain rule over the real and imaginary parts of the color indices of the arguments

         For `f=f_1+i*f_2`, `i=1,2`, this gives:

        $$
           (df_i/d_\\omega)|_{\\omega=0} =
           dRe(-1j*\\tau_a*U)_{ab} Re( df_i/dRe(U_{ab})) + dIm(-1j*\\tau_a*U_{ab}) Im( df_i/dIm(U_{ab})) =
           Re[ (-1j*\\tau_a*U) * conj(df_i/dU) ]
        $$
        """
        tau_a = self.tau[a]  # (Nc, Nc)
        delta = torch.zeros(size=U.shape[1:], dtype=U.dtype, device=U.device, requires_grad=True) # Note: delta should be complex
        f_U = f(GaugeConfiguration(U + delta.unsqueeze(0))) # f(U+delta)
        f_U_flat = f_U.view(-1) # flattened view
        batchsize = f_U_flat.numel() # f(U) is a scalar --> one element for each batch

        A = -1j * torch.einsum("ij,...jk->...ik", tau_a, U.as_subclass(torch.Tensor)) # d(e^{-i*omega*tau_a})/domega at omega==0

        df_domega_list = []
        for i in range(batchsize):
            if f_is_real:
                df_dU_i = torch.autograd.grad(
                    outputs=f_U_flat[i].real,
                    inputs=delta,
                    create_graph=False, # graph not needed later
                )[0] # real part of df(U)/dU
                df = (df_dU_i.conj() * A[i,:]).sum(dim=(-2, -1)).real # df/domega
            else:
                Re_df_dU_i = torch.autograd.grad(
                    outputs=f_U_flat[i].real,
                    inputs=delta,
                    create_graph=True,
                    retain_graph=True,
                )[0] # real part of df(U)/dU
                Im_df_dU_i = torch.autograd.grad(
                    outputs=f_U_flat[i].imag,
                    inputs=delta,
                    create_graph=True,
                    retain_graph=True,
                )[0] # imaginary part of df(U)/dU

                df_re = (Re_df_dU_i.conj() * A[i,:]).sum(dim=(-2, -1)).real # d Re(f)/domega
                df_im = (Im_df_dU_i.conj() * A[i,:]).sum(dim=(-2, -1)).real # d Im(f)/domega
                df = df_re + 1j * df_im
            #---
            df_domega_list.append(df)
        #---
        df_domega = torch.stack(df_domega_list, dim=0)
        return -1j * df_domega

    def L_a(self, a: int, f: typing.Callable, U: GaugeConfiguration, f_is_real: bool):
        """
        Left canonical momenta from the definition of the Lie derivative
        """
        f_U = f(GaugeConfiguration(self.V[...,a,:,:] @ U))
        f_U_flat = f_U.view(-1)
        batch_size = f_U_flat.numel() # f(U) is a scalar --> one component for each batch
        df_domega_list = []
        for i in range(batch_size):
            if f_is_real:
                df_domega_i = torch.autograd.grad(
                    outputs=f_U_flat[i],
                    inputs=self.omega,
                    create_graph=False, # no need to create graph
                    grad_outputs = torch.ones_like(f_U_flat[i]),
                )[0]
            else:
                Re_df_domega_i = torch.autograd.grad(
                    outputs=f_U_flat[i].real,
                    inputs=self.omega,
                    create_graph=True, # graph needed for imaginary part
                    grad_outputs = torch.ones_like(f_U_flat[i].real),
                )[0]
                Im_df_domega_i = torch.autograd.grad(
                    outputs=f_U_flat[i].imag,
                    inputs=self.omega,
                    create_graph=True,
                    grad_outputs = torch.ones_like(f_U_flat[i].imag),
                )[0]
                df_domega_i = Re_df_domega_i + 1j*Im_df_domega_i
            #---
            df_domega_list.append(df_domega_i)
        #---
        df_domega = torch.stack(df_domega_list, dim=0)
        return -1j*df_domega

    
    def La_squared_per_link(self, f: typing.Callable, U: GaugeConfiguration):
        """Per-link average ${ (1/n_links) \\sum_{x,\\mu} L_a^2(x,\\mu) f(U) }$.

        Delegates to the autograd implementation in
        ``canonical_momenta_squared.WithAutodifferentiation``.  The vmap
        implementation that used to live here had a different generator
        normalisation and divided by ``n_links``; delegation keeps one
        convention (GATE A: 4C_f = 2, 3, 16/3 before the e_g factor).
        """
        from .canonical_momenta_squared import WithAutodifferentiation
        return WithAutodifferentiation(U).get_La2_per_link(f, U)

    def La_squared_per_link_FD(self, f: typing.Callable, U: GaugeConfiguration, eps: float = 1e-8):
        """Per-link average via finite differences.

        Delegates to ``WithFiniteDifferences.get_La2_per_link`` so the FD and
        AD paths share one generator/batch convention.  The return shape is
        ``(batchsize, Ng)`` and the value is
        ``(1/n_links) sum_{x,mu} L_a^2 f``; multiply by ``n_links`` for the
        total electric term.
        """
        from .canonical_momenta_squared import WithFiniteDifferences
        return WithFiniteDifferences(U).get_La2_per_link(f, U, eps=eps)

    def La_squared_FD_expansion(self, f: typing.Callable, U: GaugeConfiguration, CM: CanonicalMomenta, eps: float = 1e-8):
        n_links = U.n_links
        f0 = f(U)
        Ng = U.Ng
        La_f = CM.La_chain_rule(f=f, U=U)
        theta = torch.zeros(*(*U.shape[0:-2], Ng), device=U.device, dtype=U.dtype)
        a = 0
        theta[...,a] = eps
        V = GaugeConfiguration.from_theta(theta=theta)
        Up = GaugeConfiguration(V @ U)
        fp = f(Up)
        La2_f = (fp - f0 - 1j*eps*La_f)/(eps**2/2.0)
        return La2_f
    
    def La_squared_per_link_FD_fast(self, a: int, f: typing.Callable, U: GaugeConfiguration, f_is_real: bool, eps: float = 1e-8):
        """ Faster implementation of La_squared_per_link_FD() but that uses more memory """
        Nc = U.Nc
        n_links = U.n_links
        batchsize = U.batch_size
        tau_a = self.tau[a, :, :]
        Id = torch.eye(Nc, dtype=U.dtype, device=U.device)

        # --- Precompute Va(±eps) once ---
        d, M = torch.linalg.eigh(tau_a)
        def make_Va(omega):
            exp_iD = torch.diag_embed(torch.exp(-1j * omega * d).to(dtype=U.dtype))
            return M.to(dtype=U.dtype) @ exp_iD @ M.adjoint().to(dtype=U.dtype)

        omega = torch.tensor(0.0, requires_grad=True, dtype=U.real.dtype, device=U.device)
        Va_plus  = make_Va(+eps+omega)
        Va_minus = make_Va(-eps+omega)

        # --- Build all perturbed link arrays at once ---
        # For each link i, apply Va to link i only.
        # Va_arr shape: (n_links, n_links, Nc, Nc)
        # Va_arr[i, j] = Va if i==j else Id
        Id_arr = Id.expand(n_links, Nc, Nc)  # (n_links, Nc, Nc)

        def make_Va_arr(Va):
            base = Id.expand(n_links, n_links, Nc, Nc).clone()  # (n_links, n_links, Nc, Nc)
            idx = torch.arange(n_links)
            base[idx, idx] = Va.expand(n_links, Nc, Nc)
            return base

        Va_arr_plus  = make_Va_arr(Va_plus)   # (n_links, n_links, Nc, Nc)
        Va_arr_minus = make_Va_arr(Va_minus)

        # --- Process all batch elements at once ---
        # U_all: (batchsize, n_links, Nc, Nc)
        U_all = U.data.reshape(batchsize, n_links, Nc, Nc)

        # Apply: (n_links, n_links, Nc, Nc) @ (batchsize, n_links, Nc, Nc)
        # → (batchsize, n_links, n_links, Nc, Nc)  [each config, each perturbed link]
        U_exp = U_all.unsqueeze(1)                          # (batchsize, 1, n_links, Nc, Nc)
        VaU_plus  = (Va_arr_plus  @ U_exp).reshape(batchsize * n_links, *U.shape[1:])
        VaU_minus = (Va_arr_minus @ U_exp).reshape(batchsize * n_links, *U.shape[1:])
        U_unpert  = U_all.unsqueeze(1).expand(-1, n_links, -1, -1, -1).reshape(batchsize * n_links, *U.shape[1:])

        # --- Single f() call for all configs ---
        # all_configs = torch.cat([VaU_plus, VaU_minus, U_unpert], dim=0)
        # f_plus_all, f_minus_all, f_0_all = all_results.chunk(3, dim=0)

        all_configs = torch.cat([VaU_plus, VaU_minus], dim=0)
        all_results = f(GaugeConfiguration(all_configs))   # (3 * batchsize * n_links, 1)
        f_plus_all, f_minus_all = all_results.chunk(2, dim=0)

        # Sum over links, then central difference
        f_plus_sum  = f_plus_all.reshape(batchsize, n_links).sum(dim=1)
        f_minus_sum = f_minus_all.reshape(batchsize, n_links).sum(dim=1)
        # f_0_sum     = f_0_all.reshape(batchsize, n_links).sum(dim=1)

        dir_der = (f_plus_sum - f_minus_sum)/(2.0*eps)
        if f_is_real:
            laplacian = torch.autograd.grad(dir_der.real, omega)[0]
        else:
            Re_laplacian = torch.autograd.grad(dir_der.real, omega, create_graph=True)[0]
            Im_laplacian = torch.autograd.grad(dir_der.imag, omega)[0]
            laplacian = Re_laplacian + 1j*Im_laplacian
           
        return (laplacian / n_links).unsqueeze(-1)  # per-link (batchsize, 1)


    def R_a(self, f: typing.Callable[[GaugeConfiguration], ColorMatrix], U: GaugeConfiguration):
        pass
        # f_prime_values = lambda V:  f(U @ V)
        # df_domega = componentwise_autodiff(y=f_prime_values, x=self.omega)
        # return +1j*df_domega



        
