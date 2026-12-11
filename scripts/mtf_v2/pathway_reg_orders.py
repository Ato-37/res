"""Option orders for order-balanced evaluation (same rule as pathway_reg_lib.eval_orders on branch pathway-reg-tvbench)."""
def eval_orders(n):
    """2 options -> original and reversed; otherwise n cyclic shifts (every option occupies every position once). Order 0 is the original."""
    if n == 2:
        return [[0, 1], [1, 0]]
    return [[(j + s) % n for j in range(n)] for s in range(n)]
