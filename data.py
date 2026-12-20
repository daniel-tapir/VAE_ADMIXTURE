"""Genotype loading and the SVD/ALS starting values of the allele frequencies F."""
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#imports
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
from math import ceil

import numpy as np
import torch


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#reading genotypes
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def read_bed_counts(prefix, snp_block=4096):
    """Genotypes of a PLINK fileset as an (N, J) uint8 tensor of allele counts 0/1/2.
    Missing genotypes are not supported: filter them out first (e.g. plink --geno 0)."""
    with open(prefix + ".fam") as fh:
        n = sum(1 for _ in fh)
    with open(prefix + ".bim") as fh:
        j = sum(1 for _ in fh)
    packed = np.fromfile(prefix + ".bed", dtype=np.uint8, offset=3).reshape(j, ceil(n / 4))

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #decode: a byte holds 4 genotypes of 2 bits, lowest bits first
    #00 = two copies of A1, 01 = missing, 10 = heterozygous, 11 = no copies of A1
    codes = (np.arange(256)[:, None] >> (2 * np.arange(4))) & 3
    byte_to_counts = np.array([2, 0, 1, 0], dtype=np.uint8)[codes]
    byte_is_missing = codes == 1

    G = np.empty((n, j), dtype=np.uint8)
    n_missing = 0
    for start in range(0, j, snp_block):
        block = packed[start:start + snp_block]
        G[:, start:start + snp_block] = byte_to_counts[block].reshape(len(block), -1)[:, :n].T
        n_missing += int(byte_is_missing[block].reshape(len(block), -1)[:, :n].sum())

    if n_missing:
        raise ValueError(f"{n_missing} missing genotypes in {prefix}.bed; missing filtering not yet handled, "
                         f"yell at daniel if this calls!!")
    return torch.from_numpy(G)


def allele_mean(G, rows=256):
    """Mean allele count per SNP (2 x the allele frequency), summed in row blocks to avoid a float copy of G."""
    total = torch.zeros(G.shape[1], dtype=torch.float64)
    for block in G.split(rows):
        total += block.sum(0, dtype=torch.float64)
    return (total / len(G)).float()


#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
#starting F: randomised SVD of the centred genotypes, then ALS
#ØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØØ
def svd_als_init(G, mean_count, k, eps=1e-6, niter=4, tol=1e-5, max_iter=10_000, rows=64):
    """Starting F from a rank-(K-1) SVD of the centred genotypes A = G/2 - f, followed by alternating
    least squares for Q and F. The SVD is torch.svd_lowrank written out this was suggested as a speedup by 
    claude by doing the svd in 64 row batches the memory need is reduced, ALS follows fastmixtures protoclol."""
    n, j = G.shape
    f = mean_count / 2
    blocks = [slice(start, min(start + rows, n)) for start in range(0, n, rows)]
    buf = torch.empty(rows, j)

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #products with A = G/2 - f, computed in row blocks
    def A_mul(X):
        products = []
        for b in blocks:
            A_block = torch.sub(G[b], mean_count, out=buf[:b.stop - b.start]).mul_(0.5)
            products.append(A_block @ X)
        return torch.cat(products)

    def At_mul(Y):
        out = torch.zeros(j, Y.shape[1])
        for b in blocks:
            A_block = torch.sub(G[b], mean_count, out=buf[:b.stop - b.start]).mul_(0.5)
            out.addmm_(A_block.T, Y[b])
        return out

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #randomised SVD of A
    basis = torch.linalg.qr(At_mul(torch.randn(n, k - 1))).Q
    for _ in range(niter):
        basis = torch.linalg.qr(A_mul(basis)).Q
        basis = torch.linalg.qr(At_mul(basis)).Q
    U, S, Vh = torch.linalg.svd(A_mul(basis), full_matrices=False)
    US = U * S
    V = basis @ Vh.mH

    #æææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææææ
    #ALS on H = US V^T + f, the SVD estimate of the individual allele frequencies, kept in factored form
    F = torch.rand(j, k)
    Q_previous = torch.zeros(n, k)
    for iteration in range(1, max_iter + 1):
        HF = US @ (V.T @ F) + f @ F
        Q = (HF @ torch.linalg.inv(F.T @ F)).clamp_min(1e-9)
        Q /= Q.sum(1, keepdim=True)

        HtQ = V @ (US.T @ Q) + torch.outer(f, Q.sum(0))
        F = (HtQ @ torch.linalg.inv(Q.T @ Q)).clamp(eps, 1 - eps)

        if (Q - Q_previous).pow(2).mean().sqrt() < tol:
            return F, iteration
        Q_previous = Q
    raise RuntimeError(f"ALS did not converge in {max_iter} iterations")
