# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
# all of this is claude code, it is just a really optimized way of 
# doing the likelihood pass: it computes the log-likelihood, the
# gradient for Q and the EM statistics for F in one pass over the genotypes, without the large
# intermediate matrices of my earlier PyTorch version. I checked it against my earlier hand-coded
# Python version, and the outputs agreed exactly, this one was just much faster.
from cython.parallel cimport prange, threadid
from libc.math cimport logf


def admix_pass(const unsigned char[:, ::1] counts,
               float[:, ::1] Q,
               float[:, ::1] F,
               float[:, ::1] F1,
               float[:, ::1] alt,
               float[:, ::1] ref,
               double[:, ::1] ll_tls,
               double[:, :, ::1] grad_tls,
               bint need_grad, bint need_stats, int n_threads, int block_size):
    cdef Py_ssize_t n = counts.shape[0]
    cdef Py_ssize_t j = counts.shape[1]
    cdef Py_ssize_t k = Q.shape[1]
    cdef Py_ssize_t n_blocks = (j + block_size - 1) // block_size
    cdef Py_ssize_t block, start, end, i, snp, comp
    cdef int tid
    cdef float g, h, P, notP, a, b, d, q
    cdef double ll_i

    for block in prange(n_blocks, nogil=True, schedule='dynamic', num_threads=n_threads):
        tid = threadid()
        start = block * block_size
        end = start + block_size
        if end > j:
            end = j

        for i in range(n):
            ll_i = 0.0
            for snp in range(start, end):
                g = counts[i, snp]
                h = 2.0 - g
                P = 0.0
                notP = 0.0
                for comp in range(k):
                    P = P + Q[i, comp] * F[snp, comp]
                    notP = notP + Q[i, comp] * F1[snp, comp]

                a = 0.0
                b = 0.0
                if g != 0.0:
                    ll_i = ll_i + g * logf(P)
                    a = g / P
                if h != 0.0:
                    ll_i = ll_i + h * logf(notP)
                    b = h / notP

                if need_grad:
                    d = a - b
                    for comp in range(k):
                        grad_tls[tid, i, comp] = grad_tls[tid, i, comp] + d * F[snp, comp]
                if need_stats:
                    for comp in range(k):
                        q = Q[i, comp]
                        alt[snp, comp] = alt[snp, comp] + q * a
                        ref[snp, comp] = ref[snp, comp] + q * b

            ll_tls[tid, i] = ll_tls[tid, i] + ll_i
