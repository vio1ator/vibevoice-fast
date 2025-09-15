def disa_steps(i: int, N: int, hi: int = 18, lo: int = 6) -> int:
    """
    Diffusion Step Annealing (DiSA):
    Return number of denoise steps for the i-th frame out of N total,
    linearly annealing from hi to lo.
    """
    if N <= 1:
        return hi
    return int(hi - (hi - lo) * (i / (N - 1)))

