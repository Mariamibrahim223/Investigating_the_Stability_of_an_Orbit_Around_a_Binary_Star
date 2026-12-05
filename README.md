# Circular Restricted Three-Body Problem (CR3BP) Simulation

A Python Jupyter Notebook investigating the planar circular restricted three-body problem in the barycentric inertial frame, comparing numerical integrators and exploring test-particle orbital outcomes.

## Overview

This notebook models a massless test particle evolving under the gravitational influence of two primary masses ($M_1$ and $M_2 = 0.5\,M_1$, separated by $a = 1.49 \times 10^{11}\text{ m}$), with diagnostics for orbital energy and the Jacobi constant.

### What’s Implemented in the Current Notebook
- **System & Reference Frame Setup:** Barycentric coordinates, primary orbital angular frequency $\omega$, and orbital period $T$.
- **Equations of Motion:** Vectorised gravitational acceleration and state derivatives for single `(4,)` and batched `(N, 4)` state arrays.
- **Conserved / Diagnostic Quantities:** Specific mechanical energy $E$ and Jacobi constant $C = E - \omega L_z$.
- **Initial Conditions:** Circular Keplerian velocity scaling (`circular_ic`) relative to the primary separation.
- **Numerical Integrators:** Forward Euler, Leapfrog, and 4th-order Runge–Kutta (`rk4`).
- **Simulation & Event Detection:** Time-stepping loop (`simulate()`) with configurable collision (`R_coll`) and escape (`r_esc`) stopping criteria, demonstrated on sample $30\,T$ runs at $r_0 = 3a$ across **stable** ($1.00\,v_c$), **escape** ($1.45\,v_c$), and **collision** ($v_0 = 0$) regimes.

> **Note:** The notebook outline plans follow-up sections covering stability maps, numerical sensitivity/challenges, elliptical orbits, animations, and a summary. Update the sections below as those parts are completed.

## Getting Started

### Prerequisites
- Python 3.x
- `numpy`
- `matplotlib` (and `jupyter` / VS Code notebook support)

### Running the Notebook
1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
