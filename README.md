# Von Foerster's Conjecture Simulation

This Python script implements a simulation based on Heinz von Foerster's Conjecture, exploring the intricate relationship between a system's complexity, the influence of its agents, and the resulting alienation within a probabilistic cellular automaton model.

## The Conjecture

The core of the simulation revolves around Von Foerster's Conjecture:

`Influence <= Complexity`

From this, the concept of **Alienation** is derived:

`Alienation = 1 - (Influence / Complexity)`

This suggests that systems where agents are more "trivial" (less complex in their response to the environment) tend to exhibit higher alienation.

## Key Concepts

The simulation quantifies these concepts as follows:

-   **Complexity (H(A|E)):** Represents the conditional entropy of agent behavior given its environment. It measures the uncertainty of an agent's next state given the state of its local environment.
-   **Influence (I(A;E')):** Represents the mutual information between an agent's current state and the subsequent state of its local environment. It quantifies how much information an agent's state provides about the future environment.
-   **Alienation:** A derived metric indicating the degree to which an agent's behavior is detached from its potential to influence the environment, relative to its own internal complexity. A higher value suggests greater alienation.

## Simulation Model

The script utilizes a `ProbabilisticCellularAutomaton` to model the system:

-   **Grid-based:** Agents and their environment exist on a 2D grid.
-   **Agents:** Can be in one of two states (DEAD or ALIVE) and occupy specific cells. Their transitions are probabilistic, influenced by their local environment and parameters like `p_deterministic` (how likely agents are to act deterministically) and `p_cooperative` (how likely agents are to align their behavior with neighbors).
-   **Environment:** The environment's state also evolves based on the states of neighboring agents, creating a dynamic feedback loop.
-   **Metrics:** The simulation continuously calculates and tracks Complexity, Influence, Cooperation, and Alienation for a representative agent over time.

## How to Run

This script is designed to be executed using py5, a Python library for creative coding that is compatible with Processing's graphical functions.

1. **Install Python and py5:**
   - If you don't have it, download and install Python (version 3.8 or newer).
   - Install py5 by running the following command in your terminal or command prompt:
     ```bash
     pip install py5
     ```

2. **Install Thonny IDE (Recommended):**
   - Download and install Thonny, a beginner-friendly Python IDE that works well with py5.
   - Open Thonny and go to **Tools -> Manage packages...**.
   - Search for "py5" and install it through Thonny's package manager to ensure proper integration.

3. **Open and Run the Script:**
   - In Thonny, open the `Von Foerster's Conjecture.py` file (**File -> Open...**).
   - Run the script by clicking the green "Run" button or pressing **F5**.

The simulation will open a graphical window displaying the cellular automaton and real-time metrics. After the simulation completes, final average results will be printed to the console in Thonny's shell.

## Dependencies

-   `numpy`: For numerical operations.
-   `scipy`: Specifically for `scipy.signal.convolve2d` used in neighbor calculations.
-   `Processing.py`: For visualization and running the simulation as a graphical application.

## Reference

The simulation is based on the following academic work:

Koppel, M., Atlan, H., Dupuy, J.P. (1987). Von-Foerster's Conjecture--Trivial Machines and Alienation in Systems. Int. J. General Systems, 13, 257-264.
