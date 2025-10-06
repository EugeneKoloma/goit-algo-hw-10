from typing import Dict, List
import timeit

DEFAULT_COINS: List[int] = [50, 25, 10, 5, 2, 1]


def find_coins_greedy(amount: int, coins: List[int] = None) -> Dict[int, int]:
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if coins is None:
        coins = DEFAULT_COINS
    if any(c <= 0 for c in coins):
        raise ValueError("all coin denominations must be positive integers")

    # Ensure coins are processed in descending order for greedy choice.
    coins = sorted(coins, reverse=True)

    result: Dict[int, int] = {}
    remaining = amount
    for coin in coins:
        if remaining <= 0:
            break
        count, remaining = divmod(remaining, coin)
        if count:
            result[coin] = count

    if remaining != 0:
        raise ValueError("cannot make exact change with the provided coins")

    return result


def find_min_coins(amount: int, coins: List[int] = None) -> Dict[int, int]:
    if amount < 0:
        raise ValueError("amount must be non-negative")
    if coins is None:
        coins = DEFAULT_COINS
    if any(c <= 0 for c in coins):
        raise ValueError("all coin denominations must be positive integers")

    if amount == 0:
        return {}

    coins = sorted(coins)

    inf = amount + 1  # sentinel larger than any possible coin count
    dp = [inf] * (amount + 1)
    last = [-1] * (amount + 1)  # last coin used to reach value v optimally
    dp[0] = 0

    for v in range(1, amount + 1):
        best_cnt = inf
        best_coin = -1
        for c in coins:
            if c > v:
                break
            if dp[v - c] + 1 < best_cnt:
                best_cnt = dp[v - c] + 1
                best_coin = c
        dp[v] = best_cnt
        last[v] = best_coin

    if dp[amount] == inf:
        raise ValueError("cannot make exact change with the provided coins")

    # Reconstruct coin counts from `last` array.
    res: Dict[int, int] = {}
    v = amount
    while v > 0:
        c = last[v]
        if c == -1:
            raise ValueError("cannot reconstruct solution; invalid DP state")
        res[c] = res.get(c, 0) + 1
        v -= c

    return res


if __name__ == "__main__":
    # Extended manual demo with simple benchmarking via timeit
    test_amounts = [0, 1, 3, 11, 23, 37, 99, 113, 999, 5432]

    def fmt(d: Dict[int, int]) -> str:
        # Return coins sorted descending for readability
        return "{" + ", ".join(f"{k}: {d[k]}" for k in sorted(d.keys(), reverse=True)) + "}"

    for amt in test_amounts:
        greedy_res = find_coins_greedy(amt)
        dp_res = find_min_coins(amt)
        equal = greedy_res == dp_res
        print(f"Amount {amt}: greedy={fmt(greedy_res)}, dp={fmt(dp_res)}, equal={equal}")

        # Adaptive iteration counts: more for small amounts, fewer for large
        if amt <= 200:
            g_iters, d_iters = 20000, 2000
        elif amt <= 1500:
            g_iters, d_iters = 5000, 200
        else:
            g_iters, d_iters = 1000, 10

        tg = timeit.Timer(lambda: find_coins_greedy(amt))
        td = timeit.Timer(lambda: find_min_coins(amt))
        greedy_time = tg.timeit(number=g_iters)
        dp_time = td.timeit(number=d_iters)
        print(f"  timeit: greedy {g_iters}x -> {greedy_time:.6f}s; dp {d_iters}x -> {dp_time:.6f}s")
