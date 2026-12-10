import numpy as np
import math
from abc import ABC, abstractmethod
from scipy.stats import dlaplace, skew, kurtosis
from tqdm import tqdm

class LWEGenerator():
    """
    Generate LWE samples, i.e create mxn matrix A and b = A*s + e (mod q)
     - s is the secret
     - e is the error
     - q is the prime modulus
    """
    
    def __init__(self, n: int, q: int, dists: list["Distribution"]):
        """
        n: dimension
        q: prime modulus
        e: error distribution
        """
        self.n = n
        self.q = q
        self.dists = dists

    def generate_sparse_secret(self, h=3):
        """
        Generate secret vector with Hamming weight h
        """

        s = np.zeros((self.n, 1), dtype=np.int64)
        idxs = np.random.choice(self.n, size=h, replace=False)
        s[idxs] = 1

        return s

    def generate_samples(self, num_samples:int, m: int, pos: bool=True):
        """
        pos: b = (A @ s + e) % q
        otherwise b is sampled uniformly, no LWE structure
        """

        samples = {str(dist): [] for dist in self.dists}

        for _ in tqdm(range(num_samples), desc="Generating samples", unit=" samples"):
            A = np.random.randint(0, self.q, size=(m, self.n))
            #s = np.random.randint(0, self.q, size=(self.n,1))
            s = self.generate_sparse_secret(self.n)

            for dist in self.dists: 
                e = dist.sample(m).reshape(m,1)

                if pos:
                    b = (A @ s + e) % self.q
                    label = 1
                else:
                    b = np.random.randint(0, self.q, size=(m,1))
                    label = 0

                samples[str(dist)].append((A, s, e, b, label))

        print("Finished generating LWE samples")
        return samples

class Distribution(ABC):
    """
    Abstract class for child distribution classes (discrete Gaussian, rounded Gaussian, etc.) to
    implement
    """

    @abstractmethod
    def __str__(self) -> str:
        pass

    @abstractmethod
    def sample(self, m: int) -> np.ndarray:
        pass

    @abstractmethod
    def get_mean(self):
        pass

    def get_variance(self):
        pass

    def get_skew(self):
        pass

    def get_kurtosis(self):
        pass

class DiscreteGaussian(Distribution):
    """
    Discrete Guassian distribution

    q - modulus
    mean - mean
    std - standard deviation
    lim - bound for samples
          values outside [-lim*sigma, lim*sigma] have probability 0
    """

    def __init__(self, q: int, mean: int=0, std: float=1.0, lim: float=6.0):
        self.q = q
        self.mean = mean
        self.std = std
        self.lim = lim
        self.lower = math.floor(mean - lim * std)
        self.upper = math.ceil(mean + lim * std)
        self.ptable = [self.pdf(x) for x in range(self.lower, self.upper+1)]
        self.fmax = max(self.ptable)

    def __str__(self):
        return f"DiscreteGaussian(q={self.q}, mean={self.mean}, std={self.std}, lim={self.lim})"

    def get_mean(self):
        return self.mean

    def get_variance(self):
        return self.std ** 2

    def get_skew(self):
        return 0

    def get_kurtosis(self):
        return 3

    def sample(self, m):
        samples = []
        for _ in range(m):
            samples.append(self.rejection_sample())
        return np.array(samples, dtype=np.int64)

    def pdf(self, x):
        """
        pdf for Gaussian dist
        """

        coeff = 1/(np.sqrt(2 * np.pi * (self.std ** 2)))
        num = (x - self.mean) ** 2
        denom = 2 * (self.std ** 2)
        exponent = np.exp(-num/denom)
        return coeff * exponent

    def rejection_sample(self):
        """
        Return single sample
        """
        while True:
            x = np.random.randint(self.lower, self.upper+1)
            y = np.random.random() * self.fmax
            if y <= self.pdf(x):
                return x

class DiscreteLaplacian(Distribution):
    """
    Discrete Laplacian distribution

    q: modulus
    a: scale parameter
    loc: location parameter
    """

    def __init__(self, q: int, a: float=1.0, loc: int=0):
        self.q = q
        self.a = a
        self.loc = loc
        self.mean, self.variance, self.skew, self.kurtosis = dlaplace.stats(a, loc=loc, moments='mvsk')
    
    def __str__(self):
            return f"DiscreteLaplacian(q={self.q}, a={self.a}, loc={self.loc})"

    def sample(self, m):
        samples = []
        for _ in range(m):
            samples.append(dlaplace.rvs(self.a, loc=self.loc))
        return np.array(samples, dtype=np.int64)

    def get_mean(self):
        return self.mean

    def get_variance(self):
        return self.variance

    def get_skew(self):
        return self.skew

    def get_kurtosis(self):
        return self.kurtosis

class SparseErrors(Distribution):
    """
    Create a sparse error vector

    q: modulus
    k: number of non-zero entries of error vector
    """

    def __init__(self, q: int, k: int):
        self.q = q
        self.k = k
        self.error = None

    def __str__(self):
            return f"SparseErrors(q={self.q}, k={self.k})"

    def sample(self, m):
        error = np.zeros((m,1), dtype=np.int64)
        sparse_indices = np.random.choice(m, size=self.k, replace=False)
        error[sparse_indices] = np.random.randint(1, self.q, size=(self.k,1))

        self.error = error
        return error

    def get_mean(self):
        assert self.error is not None, "Assertion: Must sample before calculating mean"

        return np.mean(self.error)

    def get_variance(self):
        assert self.error is not None, "Assertion: Must sample before calculating variance"

        return np.var(self.error)
    
    def get_skew(self):
        assert self.error is not None, "Assertion: Must sample before calculating skew"

        return skew(self.error.flatten())
    
    def get_kurtosis(self):
        assert self.error is not None, "Assertion: Must sample before calculating kurtosis"

        return kurtosis(self.error.flatten())

class CenteredBinomial(Distribution):

    def __init__(self, q: int, eta: int):
        """
        eta: number of bits to sample
        """

        self.q = q
        self.eta = eta
        self.error = None

    def __str__(self):
            return f"CenteredBinomial(q={self.q}, eta={self.eta})"

    def sample(self, m):
        a = np.random.randint(0, 2, size=(m, self.eta))
        b = np.random.randint(0, 2, size=(m, self.eta))

        error = np.sum(a, axis=1) - np.sum(b, axis=1)
        self.error = error

        return self.error

    def get_mean(self):
        assert self.error is not None, "Assertion: Must sample before calculating mean"

        return np.mean(self.error)

    def get_variance(self):
        assert self.error is not None, "Assertion: Must sample before calculating variance"

        return np.var(self.error)

    def get_skew(self):
        assert self.error is not None, "Assertion: Must sample before calculating skew"

        return skew(self.error.flatten())
    
    def get_kurtosis(self):
        assert self.error is not None, "Assertion: Must sample before calculating kurtosis"

        return kurtosis(self.error.flatten())
