## **Software description**
---

[jaxpsmc](https://github.com/jaxpsmc/jaxpsmc) is an open-source software package focused on advanced Sequential Monte Carlo methods implemented in [JAX](https://github.com/jax-ml/jax). The implementation is based on a Sequential Monte Carlo construction: it represents the target distribution by a set of weighted particles, introduces a sequence of intermediate distributions between prior and posterior, and applies reweighting, resampling, and mutation to control weight degeneracy while transporting the particle population toward the posterior.

The sampler evolves particles along a temperature-annealed sequence of intermediate distributions, beginning at the prior and ending at the posterior. This allows the sampler to explore effectively difficult targets, especially when the posterior is multimodal. At small $\beta$, the likelihood is flattened and the particles explore a broader approximation to the posterior geometry; as $\beta$ increases, the distribution contracts toward the true posterior. The sampler is intended for nonlinear geometry, bounded coordinates, periodic or reflective parameters, and posteriors with well-separated modes.

At the algorithmic level, `jaxpsmc` consists of the following components.

1. **Reweighting:** at a proposed inverse temperature $\beta_t$, the algorithm updates particle weights using the likelihood increment, evaluates either the effective sample size or the unique sample size, and then selects the next temperature by bisection so that the chosen degeneracy criterion remains close to a target. This makes the annealing steps data-adaptive.

2. **Resampling:** after reweighting, the weighted particle set is resampled using either multinomial or systematic resampling. This prevents the approximation from collapsing onto a small number of particles with large weight. 

3. **Mutation:** the current implementation mutates the active particles using a t-preconditioned Crank-Nicolson kernel in latent space. This is the stage at which local exploration occurs. It is also the stage at which preconditioning takes place: if the target can be mapped to a space with less correlated structure, even a simple local proposal can become substantially more effective. Integrating a normalizing flow for preconditioning is still work in progress, and the current implementation uses an identity flow.

Beyond the existing implementation, the project aims to incorporate recent advances from mathematical statistics and machine learning in order to improve posterior exploration, reduce computational cost, and accelerate inference.




## **[JAX](https://github.com/jax-ml/jax)**
---

[JAX](https://github.com/jax-ml/jax) is a library for accelerator-oriented array computation and program transformation, designed for high-performance numerical computing and large-scale machine learning. 

[JAX features](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html):

- JAX provides a unified NumPy-like interface to computations that run on CPU, GPU, or TPU, in local or distributed settings.

- JAX features built-in Just-In-Time (JIT) compilation via Open XLA, an open-source machine learning compiler ecosystem.

- JAX functions support efficient evaluation of gradients via its automatic differentiation transformations.

- JAX functions can be automatically vectorized to efficiently map them over arrays representing batches of inputs.




## Repositories
---

### [`jaxpsmc`](https://github.com/jaxpsmc/jaxpsmc)

Core Python package for Sequential Monte Carlo in JAX. This repository contains the main SMC implementation.

### [`jaxpsmc-sampling_examples`](https://github.com/jaxpsmc/jaxpsmc-sampling_examples)

Examples, numerical experiments, and validation built on top of the core `jaxpsmc` package. This repository contains reproducible experiments for synthetic targets and inference problems, including gravitational-wave validation examples.
