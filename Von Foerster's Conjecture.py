"""
Von Foerster's Conjecture: Trivial Machines and Alienation in Systems

Based on:
Koppel, M., Atlan, H., Dupuy, J.P. (1987). Von-Foerster's Conjecture--
Trivial Machines and Alienation in Systems. Int. J. General Systems, 13, 257-264.

The conjecture: Influence <= Complexity (more trivial = more alienated)

Where:
- Complexity = H(A|E) = conditional entropy of agent behavior given environment
- Influence = I(A;E') = mutual information between agent state and subsequent environment
- Alienation = 1 - (Influence/Complexity)
"""


import numpy as np
from scipy.signal import convolve2d
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import random

CELL_SIZE = 10
GRID_WIDTH = 80
GRID_HEIGHT = 60
MAX_STEPS = 100

KERNEL = np.array([[1, 1, 1],
                   [1, 0, 1],
                   [1, 1, 1]], dtype=np.int8)


@dataclass
class SimulationStats:
    complexity: List[float] = field(default_factory=list)
    influence: List[float] = field(default_factory=list)
    cooperation: List[float] = field(default_factory=list)
    alienation: List[float] = field(default_factory=list)


class ProbabilisticCellularAutomaton:
    DEAD = 0
    ALIVE = 1
    
    def __init__(self, grid_size: int, agent_density: float,
                 p_deterministic: float, p_cooperative: float,
                 rng_seed: Optional[int] = None) -> None:
        self.N = grid_size
        self.p_deterministic = p_deterministic
        self.p_cooperative = p_cooperative
        
        if rng_seed is not None:
            np.random.seed(rng_seed)
            random.seed(rng_seed)
        
        self.is_agent = np.random.rand(self.N, self.N) < agent_density
        self.agent_indices = np.where(self.is_agent)
        self.num_agents = len(self.agent_indices[0])
        
        self.agent_state = np.random.randint(0, 2, (self.N, self.N)) * self.is_agent
        self.env_state = np.random.randint(0, 2, (self.N, self.N))
        
        self.history_agent: List[np.ndarray] = []
        self.history_env: List[np.ndarray] = []
        self.history_joint: List[np.ndarray] = []
        
        self.stats = SimulationStats()
    
    def get_system_state(self) -> np.ndarray:
        return np.concatenate([
            self.agent_state.flatten(),
            self.env_state.flatten()
        ])
    
    def _get_neighbors(self, grid: np.ndarray, i: int, j: int) -> int:
        return int(convolve2d(grid, KERNEL, mode='same', boundary='wrap')[i, j])
    
    def agent_transition_prob(self, agent_id: int, sys_state_prev: np.ndarray) -> float:
        i, j = self.agent_indices[0][agent_id], self.agent_indices[1][agent_id]
        
        env_prev = sys_state_prev[self.N**2:]
        env_grid = env_prev.reshape((self.N, self.N))
        env_sum = self._get_neighbors(env_grid, i, j)
        
        p_base = 0.5 + 0.4 * np.tanh(env_sum - 4)
        
        # Incorporate p_deterministic for a more controlled random component
        if np.random.rand() < self.p_deterministic:
            return 1.0 if env_sum >= 4 else 0.0 # Deterministic behavior based on environment
        
        # Incorporate p_cooperative: higher chance of following overall trend
        # If neighbors are mostly alive, lean towards alive; if mostly dead, lean towards dead
        if np.random.rand() < self.p_cooperative:
            return np.clip(p_base + (0.2 if env_sum > 4 else -0.2), 0.01, 0.99)

        return np.clip(p_base, 0.01, 0.99)
    
    def env_transition(self, agent_state: np.ndarray) -> np.ndarray:
        agent_sum = convolve2d(agent_state, KERNEL, mode='same', boundary='wrap')
        new_env = np.zeros_like(self.env_state)
        new_env[agent_sum >= 2] = 1
        return new_env
    
    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        sys_state_prev = self.get_system_state()
        
        new_agent_state = np.zeros_like(self.agent_state)
        for idx in range(self.num_agents):
            i, j = self.agent_indices[0][idx], self.agent_indices[1][idx]
            p = self.agent_transition_prob(idx, sys_state_prev)
            new_agent_state[i, j] = 1 if np.random.rand() < p else 0
        
        new_env_state = self.env_transition(new_agent_state)
        
        self.agent_state = new_agent_state
        self.env_state = new_env_state
        
        self.history_agent.append(new_agent_state.copy())
        self.history_env.append(new_env_state.copy())
        self.history_joint.append(sys_state_prev.copy())
        
        return new_agent_state, new_env_state
    
    def _get_local_neighborhood_state(self, grid: np.ndarray, i: int, j: int) -> Tuple[int, ...]:
        # Returns the state of the 8 neighbors around (i, j) in a tuple
        neighborhood = []
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                ni, nj = (i + di) % self.N, (j + dj) % self.N
                neighborhood.append(grid[ni, nj])
        return tuple(neighborhood)

    def compute_conditional_entropy(self, agent_idx: int, window: int = 5) -> float:
        if len(self.history_joint) < window + 1:
            return 0.0
        
        i, j = self.agent_indices[0][agent_idx], self.agent_indices[1][agent_idx]
        context_responses: Dict[Tuple[int, ...], List[int]] = {}
        
        for t in range(window, len(self.history_joint)):
            # Use local environment state as context
            # sys_state_prev contains agent_state.flatten() followed by env_state.flatten()
            env_prev_flat = self.history_joint[t-1][self.N**2:]
            env_prev_grid = env_prev_flat.reshape((self.N, self.N))
            
            context = self._get_local_neighborhood_state(env_prev_grid, i, j)
            agent_val = self.history_agent[t][i, j]
            
            if context not in context_responses:
                context_responses[context] = []
            context_responses[context].append(int(agent_val))
        
        entropies = []
        for context, responses in context_responses.items():
            if len(responses) >= 3: # Need at least 3 samples to compute a meaningful entropy
                p1 = np.mean(responses)
                # Avoid log2(0) by adding a small epsilon
                ent = -p1 * np.log2(p1 + 1e-10) - (1-p1) * np.log2(1-p1 + 1e-10)
                entropies.append(ent)
        
        return np.mean(entropies) if entropies else 0.0
    
    def compute_influence(self, agent_idx: int, t_start: int, t_end: int) -> float:
        if t_end + 1 >= len(self.history_env) or t_start < 0:
            return 0.0
        
        i, j = self.agent_indices[0][agent_idx], self.agent_indices[1][agent_idx]
        
        # Collect joint observations of (A_t, E_{t+1})
        agent_states = []
        next_env_states = []
        
        for t in range(t_start, t_end):
            # Agent state at time t
            agent_state_t = self.history_agent[t][i, j]
            agent_states.append(agent_state_t)
            
            # Local environment state at time t+1
            env_t_plus_1 = self.history_env[t+1]
            # Use sum of local neighborhood as environment state
            env_sum = self._get_neighbors(env_t_plus_1, i, j)
            # Discretize environment state (0-8 neighbors -> 0/1 for simplicity)
            env_state = 1 if env_sum >= 4 else 0
            next_env_states.append(env_state)
        
        if len(agent_states) < 10:  # Need sufficient samples
            return 0.0
        
        # Calculate mutual information I(A;E') = H(E') - H(E'|A)
        agent_states = np.array(agent_states)
        next_env_states = np.array(next_env_states)
        
        # Joint distribution P(A, E')
        joint_counts = np.zeros((2, 2))
        for a, e in zip(agent_states, next_env_states):
            joint_counts[a, e] += 1
        
        joint_prob = joint_counts / len(agent_states)
        
        # Marginal distributions
        p_a = np.sum(joint_prob, axis=1)
        p_e = np.sum(joint_prob, axis=0)
        
        # Calculate mutual information
        mi = 0.0
        for a in range(2):
            for e in range(2):
                if joint_prob[a, e] > 0 and p_a[a] > 0 and p_e[e] > 0:
                    mi += joint_prob[a, e] * np.log2(joint_prob[a, e] / (p_a[a] * p_e[e]))
        
        return mi
    
    def compute_cooperation(self, t: int, sample_size: int = 5) -> float:
        if t >= len(self.history_agent) or self.num_agents < 2:
            return 0.0
        
        # Randomly sample agents for cooperation calculation
        actual_sample_size = min(sample_size, self.num_agents)
        # Ensure we don't try to get more samples than available agents
        if actual_sample_size == 0:
            return 0.0
            
        sampled_agent_indices_flat = random.sample(range(self.num_agents), actual_sample_size)
        
        agent_states = []
        for idx_flat in sampled_agent_indices_flat:
            i, j = self.agent_indices[0][idx_flat], self.agent_indices[1][idx_flat]
            agent_states.append(self.history_agent[t][i, j])
        
        agreements = sum(
            1 for a in range(len(agent_states))
            for b in range(a + 1, len(agent_states))
            if agent_states[a] == agent_states[b]
        )
        
        total_pairs = len(agent_states) * (len(agent_states) - 1) // 2
        return agreements / total_pairs if total_pairs > 0 else 0.0
    
    def _calculate_current_metrics(self, current_step: int) -> None:
        # Ensure there's enough history for calculations
        if current_step % 10 == 0 and current_step > 5:
            complexity = self.compute_conditional_entropy(0)
            
            influence = 0.0
            if self.num_agents > 0:
                # Adjust window for influence calculation to be meaningful
                influence = self.compute_influence(0, max(0, current_step - 15), current_step - 10)
            
            cooperation = self.compute_cooperation(current_step - 10)
            
            self.stats.complexity.append(complexity)
            self.stats.influence.append(influence)
            self.stats.cooperation.append(cooperation)
            
            # Recalculate alienation based on new metrics
            alienation = 1.0 - (influence / complexity) if complexity > 1e-10 else 1.0 # Avoid division by zero
            self.stats.alienation.append(alienation)

    def run(self) -> SimulationStats:
        for t in range(MAX_STEPS):
            self.step()
            self._calculate_current_metrics(t) # Call the new metric calculation method
        
        return self.stats


pca: Optional[ProbabilisticCellularAutomaton] = None
simulation_started = False
current_step = 0


def setup():
    global pca, simulation_started, current_step
    
    size(GRID_WIDTH * CELL_SIZE, GRID_HEIGHT * CELL_SIZE + 80)
    frame_rate(1)
    no_stroke()
    
    pca = ProbabilisticCellularAutomaton(
        grid_size=20,
        agent_density=0.3,
        p_deterministic=0.2,
        p_cooperative=0.5,
        rng_seed=None
    )
    
    simulation_started = True
    current_step = 0
    
    println("Von Foerster's Conjecture Simulation")
    println("Conjecture: Influence <= Complexity")


def draw():
    global pca, current_step
    
    if pca is None or current_step >= MAX_STEPS:
        no_loop()
        print_results()
        return
    
    background(30)
    
    for step in range(5):
        if current_step < MAX_STEPS:
            pca.step()
            current_step += 1
    
    pca._calculate_current_metrics(current_step) # Call the new metric calculation method

    draw_grid()
    draw_info()
    
    if current_step >= MAX_STEPS:
        no_loop()
        print_results()




def draw_grid():
    if pca is None:
        return
    
    for i in range(pca.N):
        for j in range(pca.N):
            x = i * CELL_SIZE
            y = j * CELL_SIZE
            
            if pca.env_state[j, i] == 1:
                fill(100, 100, 150)
                rect(x, y, CELL_SIZE - 1, CELL_SIZE - 1)
            
            if pca.agent_state[j, i] == 1:
                fill(150, 255, 150)
                rect(x, y, CELL_SIZE - 1, CELL_SIZE - 1)


def draw_info():
    if pca is None or not pca.stats.complexity:
        return
    
    info_y = GRID_HEIGHT * CELL_SIZE + 15
    
    fill(200)
    text_size(12)
    text_align(LEFT)
    
    complexity = pca.stats.complexity[-1] if pca.stats.complexity else 0
    influence = pca.stats.influence[-1] if pca.stats.influence else 0
    alienation = pca.stats.alienation[-1] if pca.stats.alienation else 0
    
    text("Step: " + str(current_step), 10, info_y)
    text("Complexity: " + format(complexity, '.3f'), 120, info_y)
    text("Influence: " + format(influence, '.3f'), 250, info_y)
    text("Alienation: " + format(alienation, '.3f'), 380, info_y)
    
    holds = influence <= complexity
    if holds:
        fill(100, 255, 100)
    else:
        fill(255, 100, 100)
    text("Conjecture: " + ("HOLDS" if holds else "VIOLATED"), 10, info_y + 20)


def print_results():
    if pca is None:
        return
    
    avg_complexity = np.mean(pca.stats.complexity) if pca.stats.complexity else 0
    avg_influence = np.mean(pca.stats.influence) if pca.stats.influence else 0
    holds = avg_influence <= avg_complexity
    
    println("")
    println("=" * 50)
    println("VON FOERSTER'S CONJECTURE VERIFICATION")
    println("=" * 50)
    println("Average Complexity: " + format(avg_complexity, '.4f'))
    println("Average Influence:  " + format(avg_influence, '.4f'))
    println("Conjecture Holds:   " + ("YES" if holds else "NO"))
    println("=" * 50)



