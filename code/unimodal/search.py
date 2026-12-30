"""The layer that is best for a new task, found without looking at all layers (Section 8)."""


def fibonacci(value, n):
    """value(l): how good layer l is (0 ... n - 1);  looks at few layers if value rises to one layer and falls from there on (Kiefer, 1953);  no parameter
    -> {layer: value} of the layers that were looked at"""
    seen = {}

    def f(l):
        if not 0 <= l < n:
            return float("-inf")
        if l not in seen:
            seen[l] = value(l)
        return seen[l]

    F = [1, 1]
    while F[-1] < n + 1:
        F.append(F[-1] + F[-2])
    a, k = -1, len(F) - 1  # the maximum lies in a + 1 ... a + F[k] - 1
    x, y = a + F[k - 2], a + F[k - 1]
    while k >= 3:
        if f(x) < f(y):
            a, k = x, k - 1
            x, y = y, a + F[k - 1]
        else:
            k -= 1
            x, y = a + F[k - 2], x
        if F[k] - 1 <= 1 or x == y:
            break
    for l in range(max(a + 1, 0), min(a + F[k], n)):
        f(l)
    return seen


def best(value, n):
    """-> the best layer among those that were looked at, how many were looked at"""
    seen = fibonacci(value, n)
    return max(sorted(seen), key=seen.get), len(seen)
