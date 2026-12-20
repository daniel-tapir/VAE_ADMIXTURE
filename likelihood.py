import tempfile

import numpy as np
import pyximport
import torch

# a build folder per process, so jobs that start together do not overwrite each other's build
pyximport.install(language_level=3, build_dir=tempfile.mkdtemp(prefix="pyxbld_"),
                  setup_args={"include_dirs": [np.get_include()]})
import admix_cy  # noqa: E402

SNP_BLOCK = 64


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#log-likelihood, its gradient with respect to Q, and the EM statistics for F
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def admix_loglik(counts, Q, F, stats=None, grad=False):
    """Log-likelihood per individual, (n,) float64, and if grad its gradient with respect to Q, (n, K).
    If stats = (alt, ref) is given, the EM statistics for F are added to these two (J, K) tensors."""
    n, k = Q.shape
    threads = torch.get_num_threads()
    ll = np.zeros((threads, n))
    dQ = np.zeros((threads, n, k)) if grad else np.zeros((1, 1, k))
    if stats is None:
        alt = ref = np.zeros((1, k), dtype=np.float32)
    else:
        alt = stats[0].numpy()
        ref = stats[1].numpy()

    admix_cy.admix_pass(
        counts.numpy(),
        Q.detach().contiguous().numpy(),
        F.numpy(),
        (1 - F).numpy(),
        alt,
        ref,
        ll,
        dQ,
        grad,
        stats is not None,
        threads,
        SNP_BLOCK,
    )

    ll = torch.from_numpy(ll.sum(0))
    dQ = torch.from_numpy(dQ.sum(0)).float() if grad else None
    return ll, dQ


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#negative log-likelihood as an autograd function
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
class AdmixNLL(torch.autograd.Function):
    """Negative log-likelihood per individual. F is fixed while the encoder trains, so the gradient
    with respect to Q is computed in the forward pass and backward only scales it."""

    @staticmethod
    def forward(ctx, Q, counts, F, stats):
        ll, dQ = admix_loglik(counts, Q, F, stats, grad=True)
        ctx.save_for_backward(dQ)
        return -ll

    @staticmethod
    def backward(ctx, grad_output):
        dQ, = ctx.saved_tensors
        return -dQ * grad_output.to(dQ.dtype)[:, None], None, None, None


admix_nll = AdmixNLL.apply
