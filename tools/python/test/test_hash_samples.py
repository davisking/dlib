from dlib import hash_samples, vector, vectors
from pytest import raises


def test_hash_samples():
    samples = vectors()
    samples.extend([vector([1, 2]), vector([0, 0]), vector([-1, -2]), vector([2, 4])])

    hashes = hash_samples(samples)
    assert len(hashes) == len(samples)
    assert all(0 <= h < 2**64 for h in hashes)
    assert hashes[1] == 0
    assert hashes[0] == hashes[3]
    assert hashes[0] != hashes[2]
    assert hashes == hash_samples(samples, num_threads=2, seed=0)

    other = hash_samples(samples, seed=42)
    assert other != hashes
    assert other == hash_samples(samples, num_threads=2, seed=42)


def test_hash_samples_empty_input():
    samples = vectors()
    assert hash_samples(samples) == []
    samples.append(vector())
    with raises(ValueError):
        hash_samples(samples)
