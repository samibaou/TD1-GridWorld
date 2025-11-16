import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS = [UP, RIGHT, DOWN, LEFT]

def next_state(s, a, n, terminal_states):
    if s in terminal_states:
        return s
    row, col = divmod(s, n)
    if a == 0:
        row = max(row - 1, 0)
    elif a == 1:
        col = min(col + 1, n - 1)
    elif a == 2:
        row = min(row + 1, n - 1)
    elif a == 3:
        col = max(col - 1, 0)
    return row * n + col

def policy_evaluation(policy, n=4, gamma=1.0, theta=1e-4,
                      step_reward=-1.0, terminal_states=(0, 15)):

    num_states = n * n
    V = np.zeros(num_states)

    while True:
        delta = 0
        V_new = V.copy()

        for s in range(num_states):
            if s in terminal_states:
                continue
            a = policy[s]
            s_next = next_state(s, a, n, terminal_states)
            V_new[s] = step_reward + gamma * V[s_next]
            delta = max(delta, abs(V_new[s] - V[s]))

        V = V_new
        if delta < theta:
            break

    return V

def policy_improvement(V, n=4, gamma=1.0,
                       step_reward=-1.0, terminal_states=(0, 15)):

    num_states = n * n
    policy = np.zeros(num_states, dtype=int)
    stable = True

    for s in range(num_states):
        if s in terminal_states:
            policy[s] = -1
            continue

        best_val = -1e9
        best_a = None
        for a in ACTIONS:
            s_next = next_state(s, a, n, terminal_states)
            val = step_reward + gamma * V[s_next]
            if val > best_val:
                best_val = val
                best_a = a

        if policy[s] != best_a:
            stable = False
        policy[s] = best_a

    return policy, stable

def policy_iteration(n=4, gamma=1.0):

    num_states = n * n
    policy = np.random.choice(ACTIONS, num_states)

    while True:
        V = policy_evaluation(policy, n, gamma)
        new_policy, stable = policy_improvement(V, n, gamma)
        if stable:
            return V, new_policy
        policy = new_policy

if __name__ == "__main__":
    for gamma in [1.0, 0.9, 0.8]:
        V, pi = policy_iteration(gamma=gamma)
        print(f"\n=== Policy Iteration (gamma={gamma}) ===")
        print("V* =")
        print(V.reshape(4, 4))
        print("pi* =")
        print(pi.reshape(4, 4))
