import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS = [UP, RIGHT, DOWN, LEFT]

def next_state(s, a, n, terminal_states):
    if s in terminal_states:
        return s

    row, col = divmod(s, n)

    if a == UP:
        row = max(row - 1, 0)
    elif a == RIGHT:
        col = min(col + 1, n - 1)
    elif a == DOWN:
        row = min(row + 1, n - 1)
    elif a == LEFT:
        col = max(col - 1, 0)

    return row * n + col

def value_iteration(n=4, gamma=1.0, theta=1e-4,
                    step_reward=-1.0, terminal_states=(0, 15)):
    num_states = n * n
    V = np.zeros(num_states)

    while True:
        delta = 0
        V_new = V.copy()

        for s in range(num_states):
            if s in terminal_states:
                V_new[s] = 0
                continue

            values = []
            for a in ACTIONS:
                s_next = next_state(s, a, n, terminal_states)
                values.append(step_reward + gamma * V[s_next])

            V_new[s] = max(values)
            delta = max(delta, abs(V_new[s] - V[s]))

        V = V_new
        if delta < theta:
            break

    policy = np.zeros(num_states, dtype=int)
    for s in range(num_states):
        if s in terminal_states:
            policy[s] = -1
            continue

        best_a = None
        best_val = -1e9
        for a in ACTIONS:
            s_next = next_state(s, a, n, terminal_states)
            val = step_reward + gamma * V[s_next]
            if val > best_val:
                best_val = val
                best_a = a
        policy[s] = best_a

    return V, policy

if __name__ == "__main__":
    for gamma in [1.0, 0.9, 0.8]:
        V, pi = value_iteration(gamma=gamma)
        print(f"\n=== Value Iteration (gamma={gamma}) ===")
        print("V* =")
        print(V.reshape(4, 4))
        print("pi* =")
        print(pi.reshape(4, 4))
