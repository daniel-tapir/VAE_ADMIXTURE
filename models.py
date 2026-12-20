import torch
from torch import nn
from torch.distributions import Dirichlet, MultivariateNormal, kl_divergence


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#shared encoder and allele frequencies
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
class AdmixModel(nn.Module):
    def __init__(self, n_snps, k, hidden, hidden2, out_dim, F_init, mean_count, eps=1e-6):
        super().__init__()
        self.k = k
        self.eps = eps
        self.register_buffer("F", F_init.clamp(eps, 1 - eps).contiguous())
        self.register_buffer("mean_count", mean_count.clone())
        self.input = nn.Linear(n_snps, hidden)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden2),
            nn.ReLU(),
            nn.LayerNorm(hidden2),
            nn.Linear(hidden2, out_dim),
        )

    def encode(self, counts, buf=None):
        # the input layer sees the centred genotypes on the 0/0.5/1 scale, (counts - mean_count) / 2
        centred_counts = torch.sub(counts, self.mean_count, out=buf)
        hidden = torch.addmm(self.input.bias, centred_counts, self.input.weight.T, alpha=0.5)
        return self.head(hidden)

    @torch.no_grad()
    def encode_all(self, G, rows=256):
        buf = torch.empty(min(rows, len(G)), G.shape[1])
        return torch.cat([self.encode(block, buf[:len(block)]) for block in G.split(rows)])

    @torch.no_grad()
    def em_update(self, alt, ref):
        a = self.F * alt
        b = (1 - self.F) * ref
        F = a / (a + b).clamp_min(1e-12)
        self.F.copy_(F.clamp(self.eps, 1 - self.eps))


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#point-estimate autoencoder
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
class AdmixAE(AdmixModel):
    def __init__(self, n_snps, k, hidden, hidden2, F_init, mean_count, eps=1e-6):
        super().__init__(n_snps, k, hidden, hidden2, k, F_init, mean_count, eps)

    def forward(self, counts, buf=None):
        Q = torch.softmax(self.encode(counts, buf), dim=-1)
        kl = torch.zeros(len(Q), dtype=torch.float64)
        return Q, kl

    @torch.no_grad()
    def posterior(self, G, n_samples=1):
        Q = torch.softmax(self.encode_all(G), dim=-1)
        kl = torch.zeros(len(Q), dtype=torch.float64)
        return {"mean": Q, "samples": Q[None], "kl": kl}


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#Dirichlet VAE
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
class DirichletVAE(AdmixModel):
    def __init__(self, n_snps, k, hidden, hidden2, F_init, mean_count, eps=1e-6, alpha_floor=1e-6,
                 prior_conc=1.0):
        super().__init__(n_snps, k, hidden, hidden2, k + 1, F_init, mean_count, eps)
        self.alpha_floor = alpha_floor
        self.prior_conc = prior_conc

    def alpha(self, out):
        mean = torch.softmax(out[:, :-1], dim=-1)
        concentration = out[:, -1:].exp()
        return mean * concentration + self.alpha_floor

    def kl(self, alpha):
        alpha = alpha.double()  # lgamma and digamma lose precision at large concentrations in float32
        prior = Dirichlet(torch.full_like(alpha, self.prior_conc))
        return kl_divergence(Dirichlet(alpha), prior)

    def forward(self, counts, buf=None):
        alpha = self.alpha(self.encode(counts, buf))
        Q = Dirichlet(alpha).rsample()
        return Q, self.kl(alpha)

    @torch.no_grad()
    def posterior(self, G, n_samples):
        alpha = self.alpha(self.encode_all(G))
        samples = Dirichlet(alpha).sample((n_samples,))
        return {
            "mean": alpha / alpha.sum(-1, keepdim=True),
            "samples": samples / samples.sum(-1, keepdim=True),
            "kl": self.kl(alpha),
            "alpha": alpha,
        }


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#logit-normal VAE
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
class LogitNormalVAE(AdmixModel):
    """z = log(Q_k / Q_K), k < K, with L lower triangular and a positive diagonal, so that L L^T is a valid
    covariance for any encoder output. The prior is the Gaussian with the mean and covariance of z under
    Dirichlet(prior_conc)."""

    def __init__(self, n_snps, k, hidden, hidden2, F_init, mean_count, eps=1e-6, sigma_floor=1e-6,
                 prior_conc=1.0, n_mean=256):
        d = k - 1
        n_below_diagonal = d * (d - 1) // 2
        super().__init__(n_snps, k, hidden, hidden2, 2 * d + n_below_diagonal, F_init, mean_count, eps)
        self.d = d
        self.sigma_floor = sigma_floor
        self.n_mean = n_mean  # samples for the posterior mean of Q, which has no closed form

        psi1 = torch.special.polygamma(1, torch.tensor(float(prior_conc)))
        prior_covariance = psi1 * (torch.eye(d) + torch.ones(d, d))
        self.register_buffer("prior_scale_tril", torch.linalg.cholesky(prior_covariance))
        self.register_buffer("below_diag", torch.tril_indices(d, d, offset=-1))

    @staticmethod
    def proportions(z):
        z_with_reference = torch.cat([z, z.new_zeros(*z.shape[:-1], 1)], dim=-1)
        return torch.softmax(z_with_reference, dim=-1)

    def gaussian(self, out):
        d = self.d
        mu = out[:, :d]
        L = torch.diag_embed(out[:, d:2 * d].exp() + self.sigma_floor)
        L[:, self.below_diag[0], self.below_diag[1]] = out[:, 2 * d:]
        return mu, L

    def kl(self, mu, L):
        posterior = MultivariateNormal(mu.double(), scale_tril=L.double())
        prior = MultivariateNormal(torch.zeros(self.d, dtype=torch.float64),
                                   scale_tril=self.prior_scale_tril.double())
        return kl_divergence(posterior, prior)

    def forward(self, counts, buf=None):
        mu, L = self.gaussian(self.encode(counts, buf))
        z = MultivariateNormal(mu, scale_tril=L).rsample()
        return self.proportions(z), self.kl(mu, L)

    @torch.no_grad()
    def posterior(self, G, n_samples):
        mu, L = self.gaussian(self.encode_all(G))
        z = MultivariateNormal(mu, scale_tril=L).sample((max(n_samples, self.n_mean),))
        Q = self.proportions(z)
        return {
            "mean": Q[:self.n_mean].mean(0),
            "samples": Q[:n_samples],
            "kl": self.kl(mu, L),
            "mu": mu,
            "L": L,
        }


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#the models by their --model name
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
MODELS = {"ae": AdmixAE, "dirichlet": DirichletVAE, "logitnormal": LogitNormalVAE}
