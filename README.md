# Physics-Informed Neural Networks (PINNs): From First Principles to Incompressible Flow Over a NACA 0012 Airfoil




## Introduction
Physics-Informed Neural Networks (PINNs) are a class of neural networks trained to approximate the solution of a system governed by differential equations, by embedding the governing physics directly into the training objective via automatic differentiation.



Many problems in physics and engineering are described by **partial differential equations (PDEs)**  equations relating a function to its partial derivatives. Examples: the heat equation, the wave equation, and the **Navier-Stokes equations** governing fluid flow.

Traditionally, solving a PDE numerically requires:

- Discretizing the domain into a mesh or grid (Finite Difference, Finite Volume, Finite Element methods).
- Approximating derivatives using difference formulas or basis functions.
- Solving a large (often sparse) linear or nonlinear system at every mesh point.

This is powerful and mature, but it has costs:

- Mesh generation is expensive and difficult for complex geometries (e.g., an airfoil).
- Fine meshes are required near boundaries and regions of high gradient (boundary layers, shocks), increasing computational cost.
- Each new geometry or boundary condition typically requires re-meshing and re-solving from scratch.

**PINNs offer an alternative**: represent the unknown solution field(s) using a neural network that takes spatial (and possibly temporal) coordinates as input, and train the network so that it satisfies the PDE and boundary conditions everywhere in the domain without ever building a mesh.

---

## Classical Numerical Methods vs. PINNs

| Aspect | Classical Methods (FDM/FVM/FEM) | PINNs |
|---|---|---|
| Domain representation | Discretized mesh/grid | Continuous, mesh-free |
| Derivatives | Finite differences / weak form integrals | Exact via automatic differentiation |
| Solving complex geometry | Requires mesh generation (hard for airfoils, turbines) | Just sample points and remove points inside the solid |
| Data assimilation | Not natural — separate data assimilation step needed | Naturally combines data and physics in one loss function |
| Inverse problems (unknown parameters) | Requires special formulations (adjoint methods) | Unknown parameters become trainable variables in the same optimization |
| Computational paradigm | Solve a linear/nonlinear system | Minimize a loss function via gradient descent |
| Convergence guarantees | Well-established (given mesh refinement) | Empirical; training can be unstable, no guaranteed convergence |

---

## The First PINN



The core idea introduced:

> Take a general PDE of the form

$$
u_t + \mathcal{N}[u; \lambda] = 0, \quad x \in \Omega, \; t \in [0, T]
$$

where $u(x,t)$ is the unknown solution, $\mathcal{N}[\cdot]$ is a (possibly nonlinear) differential operator, and $\lambda$ are the physical parameters of the system (e.g., viscosity).

> Approximate $u(x,t)$ using a neural network $u_\theta(x,t)$ with trainable parameters $\theta$ (weights and biases).

> Define the **residual network**:

$$
f_\theta(x,t) := \partial_t u_\theta + \mathcal{N}[u_\theta; \lambda]
$$

> Train the network so that $f_\theta(x,t) \approx 0$ at a set of sampled points, while simultaneously matching known data (initial/boundary conditions).

This was a breakthrough because prior to this, using automatic differentiation (a tool built for backpropagation in deep learning) to compute the *physical* derivatives of the network output with respect to its own inputs, and using that as a loss term, had not been systematically formalized and popularized this way.

---

## Mathematical Foundation of a PINN

Let the exact (unknown) solution field be $u(x,t)$, governed by a PDE:

$$
\mathcal{F}\left(x, t, u, \frac{\partial u}{\partial x}, \frac{\partial u}{\partial t}, \frac{\partial^2 u}{\partial x^2}, \ldots \right) = 0, \quad (x,t) \in \Omega
$$

with boundary conditions:

$$
\mathcal{B}(u) = g(x,t), \quad (x,t) \in \partial\Omega
$$

and (for time-dependent problems) initial conditions:

$$
u(x, 0) = u_0(x)
$$

**Step 1 Function approximation.**
Replace $u$ with a neural network $u_\theta(x,t)$, a fully connected multi-layer perceptron (MLP) with smooth activation functions (typically $\tanh$, because it is infinitely differentiable and well-behaved for higher-order derivatives ReLU's second derivative is zero almost everywhere, which breaks second-order PDE terms).

**Step 2 Residual formation via autodiff.**
Since $u_\theta$ is a differentiable computational graph, we can compute:

$$
\frac{\partial u_\theta}{\partial x}, \quad \frac{\partial u_\theta}{\partial t}, \quad \frac{\partial^2 u_\theta}{\partial x^2}, \ldots
$$

exactly (up to floating-point precision) using automatic differentiation, by differentiating the network's own output with respect to its own input tensor. This is the central trick that makes PINNs possible.

**Step 3 Define the PDE residual:**

$$
r_\theta(x,t) = \mathcal{F}\left(x, t, u_\theta, \partial_x u_\theta, \partial_t u_\theta, \partial_{xx} u_\theta, \ldots \right)
$$

If $u_\theta$ were the exact solution, $r_\theta \equiv 0$ everywhere. Training pushes $r_\theta \to 0$ at sampled points.

**Step 4 Construct the composite loss:**

$$
\mathcal{L}(\theta) = \underbrace{\frac{1}{N_f}\sum_{i=1}^{N_f} \left| r_\theta(x_f^i, t_f^i) \right|^2}_{\text{PDE / physics loss}} + \underbrace{\frac{1}{N_b}\sum_{i=1}^{N_b} \left| u_\theta(x_b^i,t_b^i) - g(x_b^i,t_b^i) \right|^2}_{\text{boundary loss}} + \underbrace{\frac{1}{N_0}\sum_{i=1}^{N_0}\left|u_\theta(x_0^i,0) - u_0(x_0^i)\right|^2}_{\text{initial condition loss (if applicable)}}
$$

**Step 5 Optimize:**

$$
\theta^* = \arg\min_\theta \mathcal{L}(\theta)
$$

using gradient-based optimizers (Adam, L-BFGS), where gradients $\nabla_\theta \mathcal{L}$ are obtained via standard backpropagation through the *entire* computational graph including the graph built during the derivative computation of Step 2 (this is why `create_graph=True` matters in PyTorch, discussed later).

---

## Automatic Differentiation 

A PINN needs derivatives of the *output* with respect to the *input coordinates* (this is different from standard deep learning, where you only need derivatives of the *loss* with respect to the network *weights*).

**Reverse-mode automatic differentiation** (what PyTorch's `autograd` does) builds a computational graph as operations are executed (`Linear → Tanh → Linear → Tanh → ...`), and can compute exact derivatives of any output with respect to any input in that graph by traversing it backward.

For a PINN, we need:

1. **First derivatives** of network outputs (e.g., $u, v, p$) with respect to inputs ($x, y$):

$$
\frac{\partial u_\theta}{\partial x}, \quad \frac{\partial u_\theta}{\partial y}
$$

computed via `torch.autograd.grad(outputs=u, inputs=coords, grad_outputs=torch.ones_like(u), create_graph=True)`.

- `grad_outputs=torch.ones_like(u)` is required because `torch.autograd.grad` computes a vector-Jacobian product; passing a tensor of ones effectively asks for $\sum_i \partial u_i / \partial x_j$ decomposed per-sample (since each output $u_i$ only depends on its own input row $x_i$, this correctly yields the per-point derivative).
- `create_graph=True` is essential: it tells autograd to build a graph *of the gradient computation itself*, so that this first derivative can be differentiated *again* to get second derivatives, and so that the whole chain remains differentiable with respect to the network weights $\theta$ during backpropagation of the loss.

2. **Second derivatives** (needed for viscous/diffusive terms like $\partial^2 u/\partial x^2$): differentiate the first derivative tensor again with respect to the same input:

$$
\frac{\partial^2 u_\theta}{\partial x^2} = \frac{\partial}{\partial x}\left(\frac{\partial u_\theta}{\partial x}\right)
$$

In code this is a second call to `torch.autograd.grad`, using the first derivative tensor ($u_x$) as the new "output," differentiated again with respect to the same `interior` input tensor.

This is what makes PINNs categorically different from standard numerical differentiation (finite differences): the derivatives are **exact analytic derivatives of the network's mathematical function**, not approximations from neighboring grid values.

---

## Collocation Points

In classical mesh-based solvers, the PDE is enforced at discrete mesh nodes. In a PINN, there is no mesh instead, we sample random points inside the domain, called **collocation points**, at which the PDE residual is evaluated and penalized.

Key properties:

- Collocation points do not need to lie on any regular grid; they are usually sampled from a uniform (or sometimes adaptive/importance-weighted) distribution over the domain.
- More collocation points → better coverage of the domain → the PDE constraint is enforced more thoroughly, but at higher computational cost per epoch.
- Points that fall *inside* a solid obstacle (like an airfoil) must be excluded, since the PDE governing the fluid does not apply inside the solid body.
- Collocation points are typically **re-sampled or fixed** for the duration of training; in more advanced formulations, adaptive/residual-based resampling concentrates points where the residual error is largest.

Separately from interior collocation points, **boundary points** are sampled along the edges of the domain (inlet, outlet, walls) and on the surface of any embedded solid geometry (the airfoil), since boundary conditions must be enforced there.

---

##  The Loss Function: PDE Residual Loss and Boundary Loss

###  PDE (physics) loss 

The PDE residual loss is what "informs" the network of the physics. Without it, the network is just an interpolator of the boundary/data values with no physical constraint in the interior it could produce a smooth-looking but physically nonsensical flow field. Minimizing

$$
\mathcal{L}_{\text{pde}} = \frac{1}{N_f}\sum_i |r_\theta(x_i,y_i)|^2
$$

forces the network's *implied* velocity and pressure fields to (approximately) satisfy conservation of mass and momentum at every sampled interior point.

### Boundary loss

The PDE alone has infinitely many solutions (e.g., any uniform flow trivially satisfies incompressible continuity). Boundary conditions pin down the *specific* physical scenario: what velocity comes in at the inlet, what happens at outflow, and the no-slip condition at the solid wall. Without boundary loss, the network could converge to a physically "valid" but irrelevant flow field (e.g., all-zero velocity everywhere, which also trivially satisfies the PDE).

The composite loss balances both:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pde}} + \mathcal{L}_{\text{boundary}}
$$

Both terms must go to zero (or near-zero) simultaneously for the network to represent the true physical solution. This is inherently a **multi-objective optimization**, which is part of why PINN training can be sensitive to relative loss weighting

---

## Training Dynamics

The network parameters $\theta$ (all weights and biases in every linear layer) are updated using standard gradient descent-based optimization (Adam, in most PINN implementations, including this project):

1. **Forward pass**: compute $u_\theta, v_\theta, p_\theta$ at all interior and boundary points.
2. **Derivative computation**: use autograd to compute all required first and second derivatives .
3. **Residual & loss computation**: assemble $\mathcal{L}_{\text{pde}}$ and $\mathcal{L}_{\text{boundary}}$.
4. **Backward pass**: call `loss.backward()`, which computes $\nabla_\theta \mathcal{L}$ by backpropagating through the *entire* graph — including the graph created during derivative computation (this is only possible because `create_graph=True` was used earlier; otherwise the derivative computation would be treated as a constant, and gradients could not flow back into $\theta$ through the PDE loss term).
5. **Parameter update**: the optimizer (Adam) updates:

$$
\theta \leftarrow \theta - \eta \cdot \widehat{m}_t / (\sqrt{\widehat{v}_t} + \epsilon)
$$

where $\widehat{m}_t, \widehat{v}_t$ are Adam's bias-corrected first and second moment estimates of the gradient, and $\eta$ is the learning rate 

6. Repeat for a fixed number of epochs (5000 in this project), monitoring how each individual loss component evolves.

A subtlety specific to PINNs: because $\mathcal{L}_{\text{total}}$ is a **sum of loss terms with very different scales and physical meaning** (residuals of a nonlinear PDE vs. boundary condition mismatches), the relative weighting of these terms significantly affects training stability and which condition the optimizer prioritizes. In more advanced PINN formulations, adaptive loss weighting schemes (e.g., gradient-norm balancing, or learning the weights themselves) are used

---

## PINNs vs. Traditional Neural Networks vs. Traditional Numerical Solvers

| | Traditional (data-driven) NN | Traditional numerical solver (FDM/FEM) | PINN |
|---|---|---|---|
| Needs labeled data | Yes, lots of it | No (uses discretized equations) | Little to none — physics acts as the "labels" |
| Needs a mesh | No | Yes | No |
| Enforces physical laws | Not inherently | Yes, by construction | Yes, via loss function |
| Derivative computation | N/A (unless custom) | Finite differences / basis functions | Exact, via automatic differentiation |
| Extrapolation behavior | Poor outside training distribution | N/A (solves exactly on the mesh) | Better, if PDE + BCs fully specify the problem |
| Can solve inverse problems (find unknown physical parameters) | Not naturally | Requires special adjoint formulations | Naturally — treat unknown parameters as additional trainable variables |
| Computational cost driver | Dataset size | Mesh resolution | Number of collocation points, network size, training epochs |

---

##  PINN for Flow Over a NACA 0012 Airfoil



###  Geometry and Domain Setup

The NACA 0012 airfoil coordinates were loaded from `n0012.dat` (a standard UIUC Airfoil Database file: 66 points describing the upper surface followed by 66 points describing the lower surface, tracing out the closed 2D cross-section of a symmetric 12%-thickness airfoil). This traced curve is treated as a **closed polygon** using `matplotlib.path.Path`, which allows point-in-polygon testing.

A rectangular computational domain was defined around the airfoil:

$$
x \in [-1.0, 2.0], \quad y \in [-1.0, 1.0]
$$

This gives room upstream (inlet), downstream (outlet, where the wake develops), and above/below (far-field boundaries), while the airfoil itself sits roughly at $x \in [0,1]$.

### Collocation Point Sampling and Airfoil Masking

$N = 50{,}000$ candidate points were sampled uniformly at random within the bounding box:

$$
x_i \sim \mathcal{U}(x_{\min}, x_{\max}), \quad y_i \sim \mathcal{U}(y_{\min}, y_{\max})
$$

Using `wing_polygon.contains_points(candidate_points)`, each candidate point was tested for whether it falls inside the airfoil polygon. Points **inside** the solid airfoil are physically invalid (no fluid exists there), so they are removed:

```python
inside = wing_polygon.contains_points(candidate_points)
interior_points = candidate_points[~inside]
```

The surviving `interior_points` are the **PDE collocation points** — the locations at which the Navier-Stokes residual will be evaluated and minimized during training. This is the mesh-free equivalent of "removing the fluid domain that overlaps the solid body" that a mesh-based CFD solver achieves through mesh generation.

### Boundary Definitions

Four sets of boundary points were defined, each sampled with $N_{\text{boundary}} = 300$ points along a straight edge of the domain:

- **Inlet** ($x = x_{\min}$, $y$ spanning the domain height): where free-stream flow enters.
- **Outlet** ($x = x_{\max}$, $y$ spanning the domain height): where flow exits (pressure condition enforced here).
- **Top** ($y = y_{\max}$, $x$ spanning the domain width): far-field top boundary.
- **Bottom** ($y = y_{\min}$, $x$ spanning the domain width): far-field bottom boundary.
- **Wing** (the actual airfoil surface coordinates from `n0012.dat`): the no-slip solid wall.

(Note: in the current training loop, only inlet, outlet, and wing losses are explicitly used — top/bottom points are visualized but not yet included in the loss terms in this version of the code, which is a natural next extension.)

### Network Architecture

```python
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3)
        )
    def forward(self, x):
        return self.network(x)
```

- **Input**: 2 features — the spatial coordinates $(x, y)$.
- **Output**: 3 features — $(u, v, p)$: the two velocity components and the pressure at that point.
- **Hidden layers**: 3 hidden layers of width 64, with $\tanh$ activation. $\tanh$ is chosen (rather than ReLU) specifically because it is smooth and infinitely differentiable, which is required since the PDE loss depends on *second* derivatives of the network output — ReLU's derivative is discontinuous and its second derivative is zero almost everywhere, which would make the viscous terms of the PDE untrainable.

This network **is** the surrogate/approximate solution field: querying it at any $(x,y)$ gives the model's current best estimate of the velocity and pressure at that point — this is fundamentally different from a mesh solver, where the solution only exists at discrete mesh nodes.

### Governing Equations (Incompressible Navier-Stokes)

The 2D steady, incompressible Navier-Stokes equations are:

**Continuity (mass conservation):**

$$
\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0
$$

**Momentum (x-direction):**

$$
u \frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + \frac{1}{\rho}\frac{\partial p}{\partial x} - \nu\left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right) = 0
$$

**Momentum (y-direction):**

$$
u \frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + \frac{1}{\rho}\frac{\partial p}{\partial y} - \nu\left(\frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial y^2}\right) = 0
$$

where $\rho$ is fluid density (set to $1.0$, non-dimensionalized) and $\nu$ is kinematic viscosity (set to $0.01$ in the code).

> **Note on the code**: the very first (pre-training-loop) computation of `continuity` in the notebook uses `u_x + u_y`, which is a typo/bug — the correct continuity equation requires $u_x + v_y$ (this **is** correctly written in the main training loop as `continuity = u_x + v_y`). This is worth flagging as a correction if this document is meant to reflect the final, correct formulation.

These three scalar equations (continuity, x-momentum, y-momentum) form the vector residual $r_\theta = (r_{\text{cont}}, r_{\text{mom},x}, r_{\text{mom},y})$ that the network is trained to drive to zero.

### Derivative Computation in the Code

For each interior collocation point, the network outputs $u, v, p$. The following derivatives are computed via nested calls to `torch.autograd.grad`, exactly as described in Section 5:

**First derivatives:**

$$
u_x, u_y \quad (\text{from } \partial u_\theta/\partial(x,y))
$$
$$
v_x, v_y \quad (\text{from } \partial v_\theta/\partial(x,y))
$$
$$
p_x, p_y \quad (\text{from } \partial p_\theta/\partial(x,y))
$$

**Second derivatives** (needed for the viscous/diffusion terms):

$$
u_{xx} \; (\partial^2 u/\partial x^2), \quad u_{yy} \; (\partial^2 u/\partial y^2)
$$
$$
v_{xx} \; (\partial^2 v/\partial x^2), \quad v_{yy} \; (\partial^2 v/\partial y^2)
$$

Each is obtained by differentiating the corresponding first derivative tensor again with respect to `interior`, using `create_graph=True` throughout so the whole chain remains part of the differentiable computation graph used later in `loss.backward()`.

### PDE Residual Loss

Using the computed derivatives:

```python
continuity = u_x + v_y

momentum_x = u*u_x + v*u_y + (1/rho)*p_x - nu*(u_xx + u_yy)
momentum_y = u*v_x + v*v_y + (1/rho)*p_y - nu*(v_xx + v_yy)

loss_pde = (
    torch.mean(continuity**2)
    + torch.mean(momentum_x**2)
    + torch.mean(momentum_y**2)
)
```

This is exactly the residual formulation from Section 4/7: each equation should be zero if satisfied exactly; squaring and averaging over all collocation points gives a scalar loss whose gradient (with respect to $\theta$) pushes the network toward a physically consistent flow field everywhere in the sampled interior.

### Boundary Condition Losses

**Inlet condition** — free-stream velocity $U_\infty = 1.0$ entering horizontally, no vertical component:

$$
\mathcal{L}_{\text{inlet}} = \frac{1}{N_b}\sum \left[(u_{\text{in}} - U_\infty)^2 + v_{\text{in}}^2\right]
$$

**Wing (no-slip) condition** — the fluid velocity at the solid airfoil surface must be zero (the fluid "sticks" to the wall):

$$
\mathcal{L}_{\text{wing}} = \frac{1}{N_b}\sum\left[u_{\text{wing}}^2 + v_{\text{wing}}^2\right]
$$

**Outlet condition** — reference/ambient pressure at the outflow boundary:

$$
\mathcal{L}_{\text{outlet}} = \frac{1}{N_b}\sum p_{\text{out}}^2
$$

(The top and bottom far-field boundaries are generated as coordinate arrays for visualization in this version of the code but are not yet included as explicit loss terms in the training loop — a natural extension would be to add far-field velocity or zero-gradient conditions there.)

### Total Loss and Optimization Loop

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pde}} + \mathcal{L}_{\text{inlet}} + \mathcal{L}_{\text{wing}} + \mathcal{L}_{\text{outlet}}
$$

Training loop (5000 epochs, Adam optimizer, learning rate $10^{-3}$):

1. Forward pass through `interior`, `inlet`, `wing`, `outlet` point sets.
2. Recompute all first/second derivatives at `interior` points (since $\theta$ changes every epoch, the derivatives must be recomputed fresh — they are not cached).
3. Assemble `loss_pde`, `loss_inlet`, `loss_wing`, `loss_outlet`.
4. Sum into `loss`, call `loss.backward()` to compute $\nabla_\theta \mathcal{L}_{\text{total}}$.
5. `optimizer.step()` updates all network weights via Adam.
6. Every 100 epochs, print each individual loss component to monitor convergence — this is important diagnostically, since a low total loss could mask one term (e.g., boundary loss) dominating while another (e.g., PDE loss) stagnates.

At convergence (ideally, all four loss components small and stable), querying the trained network `model(x,y)` at *any* point in the domain — not just the training collocation points — yields an approximate, continuous velocity and pressure field around the NACA 0012 airfoil, without ever having built a CFD mesh.

---

## Table of Symbols

| Symbol | Meaning |
|---|---|
| $u, v$ | Velocity components in $x$, $y$ directions |
| $p$ | Pressure field |
| $\rho$ | Fluid density |
| $\nu$ | Kinematic viscosity |
| $\theta$ | Trainable network parameters (weights, biases) |
| $u_\theta(x,y)$ | Network's approximation of velocity component $u$ |
| $r_\theta$ | PDE residual (should → 0 at convergence) |
| $\mathcal{L}_{\text{pde}}$ | Loss enforcing the governing PDE at collocation points |
| $\mathcal{L}_{\text{boundary}}$ | Loss enforcing inlet/wing/outlet conditions |
| $N_f$ | Number of interior (physics) collocation points |
| $N_b$ | Number of boundary points |
| $U_\infty$ | Free-stream inlet velocity |

---

