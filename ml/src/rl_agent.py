import numpy as np
from collections import defaultdict


class QLearningAgent:
    """
    Tabular Q-learning agent with epsilon-greedy exploration.

    Actions (0–3): target phase to activate at the junction.
      action % n_phases is applied at runtime, so the agent is safe for
      junctions with fewer than 4 phases (e.g. jadibuti has 3).
      For Koteshwor: 4 phases (2 green + 2 yellow/clearance transitions).
    """

    def __init__(
        self,
        n_actions:     int   = 2,     # 0=keep, 1=advance to next phase
        alpha:         float = 0.2,   # higher lr → faster value updates
        gamma:         float = 0.95,  # slightly higher discount for longer horizon
        epsilon:       float = 1.0,
        epsilon_min:   float = 0.05,
        epsilon_decay: float = 0.999, # slow decay — needs 300+ epochs to converge
    ):
        self.Q             = defaultdict(lambda: np.zeros(n_actions))
        self.n_actions     = n_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

    def act(self, state: tuple) -> int:
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def greedy_act(self, state: tuple) -> int:
        return int(np.argmax(self.Q[state]))

    def update(self, s: tuple, a: int, r: float, s_next: tuple, done: bool):
        target = r if done else r + self.gamma * np.max(self.Q[s_next])
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
