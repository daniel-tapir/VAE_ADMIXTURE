import argparse
import os
import resource
import time
from statistics import median

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from data import allele_mean, read_bed_counts, svd_als_init
from likelihood import admix_loglik, admix_nll
from models import MODELS, AdmixAE

#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#hyper and other universal params
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
FILE_NAMES = {"ae": "AE", "dirichlet": "dirichlet", "logitnormal": "logitnormal"}
DEFAULT_LR = {"ae": 1e-3, "dirichlet": 5e-4, "logitnormal": 5e-4}

F_EPS = 1e-6
TOL_PER_INDIVIDUAL = 0.1
PLATEAU_WINDOW = 10
GRAD_CLIP = 5.0
N_SAMPLES_FINAL = 8
N_SAMPLES_INTERVAL = 1000
MAX_REFIT_PASSES = 50
REFIT_TOL = 1e-8


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#arguments
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--bed", required=True, help="PLINK prefix (or the .bed path)")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--k", type=int, default=5, help="number of ancestral populations")
    parser.add_argument("--hidden", type=int, default=128, help="width of the first encoder layer")
    parser.add_argument("--hidden2", type=int, default=None,
                        help="width of the second encoder layer (default: half of --hidden)")
    parser.add_argument("--lr", type=float, default=None, help="starting learning rate (default per model)")
    parser.add_argument("--init", default="svd", choices=["svd", "random"], help="starting F")
    parser.add_argument("--f_update", default="em", choices=["em", "joint"],
                        help="em: one EM update of F per epoch and an EM refit at the end; joint: F (as "
                             "logits) trained by Adam together with the encoder, no EM at all")
    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--batch_div", type=int, default=32, help="batch size = N // batch_div")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 32)))
    return parser.parse_args()


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#one epoch
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def train_epoch(model, optimizer, G, batch_size, counts_buf, x_buf, logit_F=None):
    """One pass over the data in random batches. Returns the epoch's log-likelihood and KL."""
    n, j = G.shape
    alt = torch.zeros(j, model.k)
    ref = torch.zeros(j, model.k)
    loglik = 0.0
    kl_sum = 0.0

    for idx in torch.randperm(n).split(batch_size):
        if logit_F is not None:
            with torch.no_grad():
                model.F.copy_(torch.sigmoid(logit_F).clamp(model.eps, 1 - model.eps))
            alt = torch.zeros(j, model.k)
            ref = torch.zeros(j, model.k)

        counts = torch.index_select(G, 0, idx, out=counts_buf[:len(idx)])
        Q, kl = model(counts, x_buf[:len(idx)])
        nll = admix_nll(Q, counts, model.F, (alt, ref))
        loss = (nll + kl).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss: nll {nll.sum().item()}, kl {kl.sum().item()}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if logit_F is not None:
            # alt - ref is d loglik / dF; times dF / dlogit_F, for the batch mean of -loglik
            logit_F.grad = -(alt - ref) * model.F * (1 - model.F) / len(idx)
        optimizer.step()

        loglik -= nll.sum().item()
        kl_sum += kl.sum().item()

    if logit_F is None:
        model.em_update(alt, ref)
    else:
        with torch.no_grad():
            model.F.copy_(torch.sigmoid(logit_F).clamp(model.eps, 1 - model.eps))
    return loglik, kl_sum


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#training: learning-rate halving and stopping
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def fit(model, optimizer, G, batch_size, tol, max_epochs, log_dir, logit_F=None):
    """Train until a learning-rate halving no longer raises the objective by tol.
    The learning rate is halved when the median objective of the last PLATEAU_WINDOW epochs beats the
    median of the PLATEAU_WINDOW epochs before by less than tol.
    Returns why training stopped, how much every halving gained, and the number of epochs."""
    j = G.shape[1]
    counts_buf = torch.empty(batch_size, j, dtype=torch.uint8)
    x_buf = torch.empty(batch_size, j)
    is_vae = not isinstance(model, AdmixAE)
    writer = SummaryWriter(log_dir)

    phase = []
    levels = []
    gains = []
    stop_reason = f"max_epochs ({max_epochs}) reached"

    for epoch in range(1, max_epochs + 1):
        loglik, kl = train_epoch(model, optimizer, G, batch_size, counts_buf, x_buf, logit_F)
        objective = loglik - kl
        lr = optimizer.param_groups[0]["lr"]

        #ææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
        #log the epoch
        writer.add_scalar("objective", objective, epoch)
        writer.add_scalar("loglik", loglik, epoch)
        writer.add_scalar("kl", kl, epoch)
        writer.add_scalar("lr", lr, epoch)
        if is_vae:
            print(f"epoch {epoch}: ELBO {objective:,.1f}  KL {kl:,.1f}  loglik {loglik:,.1f}  lr {lr:.1e}",
                  flush=True)
        else:
            print(f"epoch {epoch}: loglik {loglik:,.1f}  lr {lr:.1e}", flush=True)

        #ææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
        #plateau: halve the learning rate, or stop if the last halving gained less than tol
        phase.append(objective)
        if len(phase) < 2 * PLATEAU_WINDOW:
            continue
        level = median(phase[-PLATEAU_WINDOW:])
        if level - median(phase[-2 * PLATEAU_WINDOW:-PLATEAU_WINDOW]) >= tol:
            continue

        if levels:
            gains.append(level - max(levels))
            if gains[-1] < tol:
                stop_reason = (f"the halving to lr {lr:.2e} raised the objective by {gains[-1]:,.1f} "
                               f"< {tol:,.1f} (epoch {epoch})")
                break
        levels.append(level)
        for group in optimizer.param_groups:
            group["lr"] *= 0.5
        phase = []
        print(f"  plateau, lr -> {optimizer.param_groups[0]['lr']:.2e}")

    writer.close()
    return stop_reason, gains, epoch


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#final evaluation
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
@torch.no_grad()
def evaluate(model, G, refit_F):
    """Refit F by EM with the encoder frozen (if refit_F), on N_SAMPLES_FINAL fixed posterior samples of Q.
    Then compute the ELBO, the plug-in log-likelihood at the posterior mean of Q, and for the VAEs the
    95% posterior intervals of Q."""
    posterior = model.posterior(G, N_SAMPLES_FINAL)
    samples = posterior["samples"]

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #refit F by EM with the encoder frozen
    refit_passes = 0
    refit_lls = []
    if refit_F:
        for refit_passes in range(1, MAX_REFIT_PASSES + 1):
            alt = torch.zeros_like(model.F)
            ref = torch.zeros_like(model.F)
            ll = sum(admix_loglik(G, Q, model.F, (alt, ref))[0].sum().item() for Q in samples) / len(samples)
            model.em_update(alt, ref)
            refit_lls.append(ll)
            if len(refit_lls) > 1 and refit_lls[-1] - refit_lls[-2] < REFIT_TOL * abs(refit_lls[-1]):
                break

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #ELBO and plug-in log-likelihood
    ll_expected = sum(admix_loglik(G, Q, model.F)[0].sum().item() for Q in samples) / len(samples)
    ll_plugin = admix_loglik(G, posterior["mean"], model.F)[0].sum().item()
    kl = posterior["kl"].sum().item()

    result = {
        "posterior": posterior,
        "elbo": ll_expected - kl,
        "kl": kl,
        "ll_plugin": ll_plugin,
        "refit_passes": refit_passes,
        "refit_gain": ll_expected - refit_lls[0] if refit_lls else 0.0,
    }

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #95% posterior intervals of Q (VAEs only)
    if not isinstance(model, AdmixAE):
        Q_sorted = model.posterior(G, N_SAMPLES_INTERVAL)["samples"].sort(0).values
        result["Q_lo"] = Q_sorted[int(0.025 * N_SAMPLES_INTERVAL)]
        result["Q_hi"] = Q_sorted[int(0.975 * N_SAMPLES_INTERVAL) - 1]
    return result


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#main
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def main():
    args = parse_args()
    lr = args.lr or DEFAULT_LR[args.model]
    hidden2 = args.hidden2 or args.hidden // 2
    prefix_bed = args.bed[:-4] if args.bed.endswith(".bed") else args.bed

    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    torch.manual_seed(args.seed)
    t_start = time.perf_counter()

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #data and starting F
    G = read_bed_counts(prefix_bed)
    n, j = G.shape
    mean_count = allele_mean(G)
    print(f"{args.model}: {n} individuals x {j} SNPs, K={args.k}, {args.threads} threads")

    if args.init == "svd":
        F_init, iterations = svd_als_init(G, mean_count, args.k, eps=F_EPS)
        print(f"SVD/ALS start: {iterations} ALS iterations")
    else:
        F_init = torch.rand(j, args.k).clamp(0.05, 0.95)
        print("random start")

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #model and optimiser
    model = MODELS[args.model](j, args.k, args.hidden, hidden2, F_init, mean_count, eps=F_EPS)
    is_vae = not isinstance(model, AdmixAE)

    params = list(model.parameters())
    logit_F = None
    if args.f_update == "joint":
        logit_F = torch.nn.Parameter(torch.logit(model.F))
        params.append(logit_F)
    try:
        optimizer = torch.optim.Adam(params, lr=lr, fused=True)
    except (RuntimeError, TypeError):  # fused Adam on CPU needs PyTorch >= 2.4
        optimizer = torch.optim.Adam(params, lr=lr)

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #training
    batch_size = n // args.batch_div
    tol = TOL_PER_INDIVIDUAL * n
    t_train = time.perf_counter()
    stop_reason, gains, epochs = fit(model, optimizer, G, batch_size, tol, args.max_epochs,
                                     os.path.join(args.out, "tensorboard"), logit_F)
    t_train = time.perf_counter() - t_train
    print("stopped:", stop_reason)

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #final evaluation
    final = evaluate(model, G, refit_F=args.f_update == "em")
    elbo_text = f"ELBO {final['elbo']:,.1f}  " if is_vae else ""
    print(f"final: {elbo_text}plug-in loglik {final['ll_plugin']:,.1f}  "
          f"(F refit: {final['refit_passes']} EM passes, +{final['refit_gain']:,.1f})")

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #export
    name = "final" if args.f_update == "em" else "joint"
    prefix = os.path.join(args.out, f"mine_{FILE_NAMES[args.model]}_{name}.K{args.k}")
    halving_gains = ", ".join(f"{gain:.1f}" for gain in gains)
    peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    settings = (f"model={args.model} K={args.k} hidden={args.hidden} hidden2={hidden2} lr={lr} "
                f"init={args.init} f_update={args.f_update} seed={args.seed} "
                f"batch={batch_size} (N/{args.batch_div}) tol={TOL_PER_INDIVIDUAL}/individual ({tol:.1f}) "
                f"window={PLATEAU_WINDOW} eps={F_EPS} threads={args.threads} "
                f"data={os.path.basename(prefix_bed)}")

    with open(prefix + ".loglik", "w") as fh:
        if is_vae:
            fh.write(f"ELBO: {final['elbo']:.1f}\n")
            fh.write(f"plug-in log-likelihood at posterior mean (ADMIXTURE-comparable): {final['ll_plugin']:.1f}\n")
            fh.write(f"KL: {final['kl']:.1f}\n")
        else:
            fh.write(f"log-likelihood (ADMIXTURE-comparable): {final['ll_plugin']:.1f}\n")
        fh.write(f"F refit by EM: {final['refit_passes']} passes, gain {final['refit_gain']:.1f}\n")
        fh.write(f"stopped: {stop_reason}\n")
        fh.write(f"gain per lr halving: {halving_gains}\n")
        fh.write(f"time: total {time.perf_counter() - t_start:.0f}s, training {t_train:.0f}s over {epochs} epochs\n")
        fh.write(f"memory: peak RSS {peak_memory:.2f} GB\n")
        fh.write(f"settings: {settings}\n")

    posterior = final["posterior"]
    np.savetxt(prefix + ".Q", posterior["mean"].numpy(), fmt="%.6f")
    np.savetxt(prefix + ".P", model.F.numpy(), fmt="%.6f")
    torch.save(model.state_dict(), prefix + ".pt")
    if is_vae:
        np.savetxt(prefix + ".Q_lo95", final["Q_lo"].numpy(), fmt="%.6f")
        np.savetxt(prefix + ".Q_hi95", final["Q_hi"].numpy(), fmt="%.6f")
    if args.model == "dirichlet":
        np.savetxt(prefix + ".alphas", posterior["alpha"].numpy(), fmt="%.6e")
        np.savetxt(prefix + ".conc", posterior["alpha"].sum(-1).numpy(), fmt="%.4f")
    if args.model == "logitnormal":
        L = posterior["L"]
        torch.save({"mu": posterior["mu"], "L": L, "Sigma": L @ L.mT}, prefix + ".posterior.pt")

    print("TUSIND TAK")
if __name__ == "__main__":
    main()
