"""
Entropic and Asymmetric Unbalanced Sinkhorn Optimal Transport for VDOT / VDOT++.

Implements frame-wise Sinkhorn OT (balanced squared-L2 for VDOT and asymmetric
unbalanced L1 for VDOT++) with multi-scale support.
"""

import torch
import torch.nn.functional as F


def safe_log(x, eps=1e-12):
    return torch.log(x + eps)


def pairwise_cost(x, y, p=2, cost_type="l2"):
    """
    Compute pairwise cost matrix.

    Args:
        x: [N, D] fake samples
        y: [M, D] real samples
        p: cost exponent (1 for Wasserstein-1, 2 for Wasserstein-2)
        cost_type: "l2" (default), "l1", or "huber"

    Returns:
        C: [N, M] cost matrix
    """
    # cdist requires float32 on CUDA (bfloat16 not supported)
    orig_dtype = x.dtype
    x = x.float()
    y = y.float()

    if cost_type == "l1":
        return torch.cdist(x, y, p=1)
    elif cost_type == "huber":
        d = torch.cdist(x, y, p=2)
        delta = 1.0
        return delta ** 2 * (torch.sqrt(1 + (d / delta) ** 2) - 1)

    # Default: L2
    d = torch.cdist(x, y, p=2)
    if p == 1:
        return d
    elif p == 2:
        return d ** 2
    else:
        return d ** p


def sinkhorn_logdomain(C, eps=0.05, iters=100, a=None, b=None, tau=None, tol=1e-6):
    """
    Log-domain Sinkhorn algorithm for entropic OT (Algorithm 2 / Proposition 1).

    Supports balanced, symmetric unbalanced, and asymmetric unbalanced OT.
    - tau=None: balanced OT (strict marginal constraints)
    - tau=float: symmetric unbalanced (same relaxation for both marginals)
    - tau=(tau_source, tau_target): asymmetric unbalanced
      tau_source controls fake/source marginal relaxation
      tau_target controls real/target marginal relaxation
      Based on Chizat et al., "Scaling Algorithms for Unbalanced Transport Problems", 2018.

    By the envelope property (Proposition 1, Danskin's theorem), dW/dC = T*, so
    the Sinkhorn iterations run under torch.no_grad() and the returned surrogate
    cost <sg(T*), C> yields the exact first-order gradient without backpropagating
    through Sinkhorn iterations.

    Args:
        C: [N, M] cost matrix
        eps: entropic regularization (smaller = closer to true OT)
        iters: maximum number of Sinkhorn iterations
        a: [N] source marginal (uniform if None)
        b: [M] target marginal (uniform if None)
        tau: None, float, or (tau_source, tau_target)
        tol: L1 convergence tolerance on dual potentials (||f - f_old||_1 + ||g - g_old||_1)

    Returns:
        cost: scalar surrogate <sg(P*), C> whose gradient w.r.t. C is P*
        converged_at: iteration count at convergence (or iters)
        marginal_err: max absolute source marginal residual
    """
    N, M = C.shape
    device, dtype = C.device, C.dtype

    # Unbalanced scaling factors: rho = tau / (tau + eps)
    if tau is None:
        rho_src, rho_tgt = 1.0, 1.0
    elif hasattr(tau, '__len__') and len(tau) == 2:
        tau_s, tau_t = float(tau[0]), float(tau[1])
        rho_src = tau_s / (tau_s + eps)
        rho_tgt = tau_t / (tau_t + eps)
    else:
        tau_val = float(tau)
        rho_src = tau_val / (tau_val + eps)
        rho_tgt = rho_src

    _converged_at = iters
    with torch.no_grad():
        if a is None:
            a = torch.full((N,), 1.0 / N, dtype=dtype, device=device)
        if b is None:
            b = torch.full((M,), 1.0 / M, dtype=dtype, device=device)

        K_log = -C.detach() / eps  # [N, M]
        loga = safe_log(a)
        logb = safe_log(b)

        f = torch.zeros(N, dtype=dtype, device=device)
        g = torch.zeros(M, dtype=dtype, device=device)

        check_interval = 5 if iters >= 5 else 1
        for i in range(iters):
            check_now = ((i + 1) % check_interval == 0)
            if check_now:
                f_prev = f.clone()
                g_prev = g.clone()

            f = rho_src * (loga - torch.logsumexp(K_log + g[None, :], dim=1))
            g = rho_tgt * (logb - torch.logsumexp(K_log.T + f[None, :], dim=1))

            if check_now:
                diff = ((f - f_prev).abs().sum() + (g - g_prev).abs().sum()).item()
                if diff < tol:
                    _converged_at = i + 1
                    break

        # Optimal transport plan T*
        logP = f[:, None] + K_log + g[None, :]
        P = torch.exp(logP)
        marginal_err = (P.sum(1) - a).abs().max().item()

    # Envelope property (Proposition 1): dW/dC = T* = P.detach()
    cost = torch.sum(P.detach() * C)

    return cost, _converged_at, marginal_err


def sinkhorn_divergence(
    fake_bchw, real_bchw,
    eps=0.05, iters=50, p=2, debias=True,
    cost_type="l2",
    tau=None,
):
    """
    (Debiased) Sinkhorn divergence.

    SD(x, y) = OT(x, y) - 0.5 * OT(x, x) - 0.5 * OT(y, y)

    Args:
        fake_bchw: [B', C, H, W] fake samples
        real_bchw: [B', C, H, W] real samples
        eps: entropic regularization
        iters: Sinkhorn iterations
        p: Wasserstein-p cost exponent
        debias: whether to use debiased Sinkhorn divergence
        cost_type: "l2", "l1", or "huber"
        tau: marginal relaxation (None=balanced, float=symmetric, tuple=asymmetric)

    Returns:
        cost: scalar Sinkhorn divergence
    """
    # Run Sinkhorn in float32 for numerical stability
    fake_bchw = fake_bchw.float()
    real_bchw = real_bchw.float()

    Bp, C, H, W = fake_bchw.shape
    x_bnd = fake_bchw.flatten(2).transpose(1, 2)  # [B', N, D]
    y_bnd = real_bchw.flatten(2).transpose(1, 2)

    total = torch.zeros(1, device=fake_bchw.device, dtype=fake_bchw.dtype, requires_grad=True)

    for b in range(Bp):
        x_b = x_bnd[b]  # [N, D]
        y_b = y_bnd[b]  # [M, D]

        C_cross = pairwise_cost(x_b, y_b, p=p, cost_type=cost_type)

        ab, conv_iter, marg_err = sinkhorn_logdomain(C_cross, eps=eps, iters=iters, tau=tau)
        # Print convergence info for first frame only
        if b == 0:
            print(f"  Sinkhorn: converged@{conv_iter}/{iters}, marginal_err={marg_err:.6f}")

        if not debias:
            total = total + ab
        else:
            # OT(fake, fake): gradient needed — pushes fake tokens apart (diversity)
            aa, _, _ = sinkhorn_logdomain(
                pairwise_cost(x_b, x_b, p=p, cost_type=cost_type), eps=eps, iters=iters, tau=tau
            )
            # OT(real, real): no gradient needed — real is fixed
            with torch.no_grad():
                bb, _, _ = sinkhorn_logdomain(
                    pairwise_cost(y_b, y_b, p=p, cost_type=cost_type), eps=eps, iters=iters, tau=tau
                )
            total = total + (ab - 0.5 * (aa + bb))

    return total


def multiscale_sinkhorn_divergence(
    fake_btchw, real_btchw,
    scales=(1, 2, 4),
    scale_weights=(0.2, 0.5, 0.3),
    scale_iters=(20, 60, 40),
    eps=0.1, p=2, debias=False,
    cost_type="l2",
    tau=None,
):
    """
    Multi-scale Sinkhorn divergence.

    Computes Sinkhorn divergence at multiple spatial scales and combines them.

    Args:
        fake_btchw: [B, T, C, H, W] fake latent
        real_btchw: [B, T, C, H, W] real latent
        scales: tuple of downsampling factors
        scale_weights: tuple of weights per scale
        scale_iters: tuple of Sinkhorn iterations per scale
        eps: entropic regularization
        p: Wasserstein-p cost exponent
        debias: use debiased Sinkhorn divergence
        cost_type: "l2", "l1", or "huber"
        tau: marginal relaxation (None=balanced, float=symmetric, tuple=asymmetric)

    Returns:
        total_cost: scalar total multi-scale Sinkhorn divergence
    """
    B, T, C, H, W = fake_btchw.shape

    fake_bchw = fake_btchw.reshape(B * T, C, H, W)
    real_bchw = real_btchw.reshape(B * T, C, H, W)

    total_cost = torch.zeros(1, device=fake_btchw.device, dtype=fake_btchw.dtype, requires_grad=True)

    for scale, weight, n_iters in zip(scales, scale_weights, scale_iters):
        if scale > 1:
            if isinstance(scale, int):
                fake_ds = F.avg_pool2d(fake_bchw, kernel_size=scale, stride=scale)
                real_ds = F.avg_pool2d(real_bchw, kernel_size=scale, stride=scale)
            else:
                # Non-integer scale: use interpolate
                h_ds, w_ds = int(H / scale), int(W / scale)
                fake_ds = F.interpolate(fake_bchw, size=(h_ds, w_ds), mode="bilinear", align_corners=False)
                real_ds = F.interpolate(real_bchw, size=(h_ds, w_ds), mode="bilinear", align_corners=False)
        else:
            fake_ds = fake_bchw
            real_ds = real_bchw

        cost = sinkhorn_divergence(
            fake_ds, real_ds,
            eps=eps, iters=n_iters, p=p, debias=debias,
            cost_type=cost_type,
            tau=tau,
        )

        total_cost = total_cost + weight * cost

    return total_cost


def sliced_wasserstein(
    fake_btchw, real_btchw,
    n_projections=100, p=2,
    scales=(1,), scale_weights=(1.0,),
):
    """
    Sliced Wasserstein Distance between fake and real latents.

    Much faster than Sinkhorn: O(N log N) per projection vs O(N^2 * iters).
    No entropic regularization (no blurring). Can work at full resolution.

    Args:
        fake_btchw: [B, T, C, H, W] fake latent
        real_btchw: [B, T, C, H, W] real latent
        n_projections: number of random 1D projections
        p: Wasserstein-p (1 or 2)
        scales: downsampling factors (1 = full resolution)
        scale_weights: weights per scale

    Returns:
        cost: scalar Sliced Wasserstein distance
    """
    B, T, C, H, W = fake_btchw.shape
    fake_bchw = fake_btchw.reshape(B * T, C, H, W).float()
    real_bchw = real_btchw.reshape(B * T, C, H, W).float()

    total_cost = torch.zeros(1, device=fake_btchw.device, dtype=torch.float32, requires_grad=True)

    for scale, weight in zip(scales, scale_weights):
        if scale > 1:
            if isinstance(scale, int):
                fake_ds = F.avg_pool2d(fake_bchw, kernel_size=scale, stride=scale)
                real_ds = F.avg_pool2d(real_bchw, kernel_size=scale, stride=scale)
            else:
                _, _, H_sw, W_sw = fake_bchw.shape
                h_ds, w_ds = int(H_sw / scale), int(W_sw / scale)
                fake_ds = F.interpolate(fake_bchw, size=(h_ds, w_ds), mode="bilinear", align_corners=False)
                real_ds = F.interpolate(real_bchw, size=(h_ds, w_ds), mode="bilinear", align_corners=False)
        else:
            fake_ds = fake_bchw
            real_ds = real_bchw

        Bp, C_ds, H_ds, W_ds = fake_ds.shape
        N = H_ds * W_ds  # number of spatial tokens
        D = C_ds          # token dimension

        # [Bp, N, D]
        fake_tokens = fake_ds.flatten(2).transpose(1, 2)
        real_tokens = real_ds.flatten(2).transpose(1, 2)

        # Random projection directions [n_projections, D], normalized
        projections = torch.randn(n_projections, D, device=fake_ds.device, dtype=torch.float32)
        projections = projections / projections.norm(dim=1, keepdim=True)

        # Project tokens to 1D: [Bp, N, n_proj]
        fake_proj = torch.matmul(fake_tokens, projections.T)  # [Bp, N, n_proj]
        real_proj = torch.matmul(real_tokens, projections.T)  # [Bp, N, n_proj]

        # Sort along spatial dimension
        fake_sorted = fake_proj.sort(dim=1).values  # [Bp, N, n_proj]
        real_sorted = real_proj.sort(dim=1).values  # [Bp, N, n_proj]

        # 1D Wasserstein-p distance
        if p == 1:
            dist = (fake_sorted - real_sorted).abs().mean()
        else:
            dist = ((fake_sorted - real_sorted) ** p).mean()

        total_cost = total_cost + weight * dist

    return total_cost


def minibatch_sinkhorn_divergence(
    fake_btchw, real_btchw,
    n_samples=1500, n_repeats=1,
    eps=0.1, iters=60, p=2, debias=False,
    cost_type="l2",
    tau=None,
):
    """
    Mini-batch OT at full resolution: randomly sample tokens instead of downsampling.

    For each frame, independently sample n_samples tokens from fake and real,
    then compute Sinkhorn on the n_samples x n_samples cost matrix.
    Preserves full-resolution token features (no avg_pool blurring).

    Args:
        fake_btchw: [B, T, C, H, W] fake latent
        real_btchw: [B, T, C, H, W] real latent
        n_samples: number of tokens to sample per frame
        n_repeats: number of independent samplings to average over
        eps: entropic regularization
        iters: Sinkhorn iterations
        p: Wasserstein-p cost exponent
        debias: use debiased Sinkhorn divergence
        cost_type: "l2", "l1", "huber"

    Returns:
        total_cost: scalar mini-batch Sinkhorn divergence
    """
    B, T, C, H, W = fake_btchw.shape
    N = H * W  # total spatial tokens

    fake_bchw = fake_btchw.reshape(B * T, C, H, W).float()
    real_bchw = real_btchw.reshape(B * T, C, H, W).float()
    Bp = B * T

    # [Bp, N, C]
    fake_tokens = fake_bchw.flatten(2).transpose(1, 2)
    real_tokens = real_bchw.flatten(2).transpose(1, 2)

    total_cost = torch.zeros(1, device=fake_btchw.device, dtype=torch.float32, requires_grad=True)

    m = min(n_samples, N)

    for _ in range(n_repeats):
        for b in range(Bp):
            # Independent random sampling for fake and real
            idx_fake = torch.randperm(N, device=fake_btchw.device)[:m]
            idx_real = torch.randperm(N, device=fake_btchw.device)[:m]

            x_b = fake_tokens[b, idx_fake]  # [m, C]
            y_b = real_tokens[b, idx_real]  # [m, C]

            C_cross = pairwise_cost(x_b, y_b, p=p, cost_type=cost_type)

            ab, conv_iter, marg_err = sinkhorn_logdomain(C_cross, eps=eps, iters=iters, tau=tau)
            if b == 0 and _ == 0:
                print(f"  MB-Sinkhorn: converged@{conv_iter}/{iters}, marginal_err={marg_err:.6f}")

            if not debias:
                total_cost = total_cost + ab
            else:
                aa, _, _ = sinkhorn_logdomain(
                    pairwise_cost(x_b, x_b, p=p, cost_type=cost_type), eps=eps, iters=iters, tau=tau
                )
                with torch.no_grad():
                    bb, _, _ = sinkhorn_logdomain(
                        pairwise_cost(y_b, y_b, p=p, cost_type=cost_type), eps=eps, iters=iters, tau=tau
                    )
                total_cost = total_cost + (ab - 0.5 * (aa + bb))

    # Average over repeats
    if n_repeats > 1:
        total_cost = total_cost / n_repeats

    return total_cost


def compute_ot_gradient(
    fake_latent, real_latent,
    scales=(2,), scale_weights=(1.0,), scale_iters=(60,),
    eps=0.1, p=2, debias=False,
    cost_type="l2",
    ot_method="sinkhorn", n_projections=100,
    mb_n_samples=1500, mb_n_repeats=1,
    tau=None,
):
    """
    Compute the gradient of OT distance w.r.t. fake latent.

    Supports multiple OT methods:
      - "sinkhorn": Entropic OT via Sinkhorn algorithm (multi-scale)
      - "sliced_wasserstein": Sliced Wasserstein distance (faster, no blurring)
      - "minibatch_sinkhorn": Mini-batch OT at full resolution (random token sampling)

    All Sinkhorn-based methods support unbalanced/partial OT via tau parameter.

    Args:
        fake_latent: [B, T, C, H, W] fake (student) prediction
        real_latent: [B, T, C, H, W] real (teacher) prediction
        scales: downsampling factors (sinkhorn/sliced_wasserstein only)
        scale_weights: weights per scale
        scale_iters: Sinkhorn iterations per scale (sinkhorn only)
        eps: entropic regularization (Sinkhorn only)
        p: Wasserstein-p cost exponent
        debias: use debiased Sinkhorn divergence (Sinkhorn only)
        cost_type: "l2", "l1", "huber"
        ot_method: "sinkhorn", "sliced_wasserstein", or "minibatch_sinkhorn"
        n_projections: number of random projections (sliced_wasserstein only)
        mb_n_samples: tokens to sample per frame (minibatch_sinkhorn only)
        mb_n_repeats: number of independent samplings (minibatch_sinkhorn only)
        tau: marginal relaxation for partial/unbalanced OT (None=balanced, Sinkhorn only)

    Returns:
        grad: [B, T, C, H, W] gradient of OT distance w.r.t. fake_latent
        cost: scalar OT distance value
    """
    fake_latent = fake_latent.requires_grad_(True)

    if ot_method == "sliced_wasserstein":
        cost = sliced_wasserstein(
            fake_latent, real_latent,
            n_projections=n_projections, p=p,
            scales=scales, scale_weights=scale_weights,
        )
    elif ot_method == "minibatch_sinkhorn":
        cost = minibatch_sinkhorn_divergence(
            fake_latent, real_latent,
            n_samples=mb_n_samples, n_repeats=mb_n_repeats,
            eps=eps, iters=scale_iters[0] if scale_iters else 60,
            p=p, debias=debias,
            cost_type=cost_type,
            tau=tau,
        )
    else:
        # Default: Sinkhorn
        cost = multiscale_sinkhorn_divergence(
            fake_latent, real_latent,
            scales=scales,
            scale_weights=scale_weights,
            scale_iters=scale_iters,
            eps=eps, p=p, debias=debias,
            cost_type=cost_type,
            tau=tau,
        )

    grad = torch.autograd.grad(
        cost, fake_latent,
        create_graph=False, retain_graph=False, allow_unused=False
    )[0]

    return grad.to(fake_latent.dtype), cost.to(fake_latent.dtype)
