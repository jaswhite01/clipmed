"""Reservoir sampler. stdlib only."""
import random


def reservoir_sample(rows, n, seed):
    """Uniform sample of n items from a stream, in reservoir order (one random.Random(seed))."""
    rng, sample = random.Random(seed), []
    for i, row in enumerate(rows):
        if i < n:
            sample.append(row)
        else:
            j = rng.randint(0, i)
            if j < n:
                sample[j] = row
    return sample
