This project implements a GPU parallel version of the Sciara-fv two-dimensional cellular automata model for lava-flow simulations. Starting from a provided serial/OpenMP reference implementation, the goal is to accelerate the model on modern GPUs and assess performance and scalability across multiple devices.

So, “fv” indicates that the model is based on finite volume principles rather than finite difference or finite element ones.



The simulation reproduces the evolution of lava flows over a discretized domain, using the state variables:

Sz – topographic elevation

Sh – lava thickness

ST – lava temperature

Mf – lava outflows from the central cell to its 8 neighbors



The input dataset corresponds to a realistic case study: the 2006 Mt Etna (Italy) lava-flow event, provided as the initial configuration of the cellular space (topography, initial lava distribution, and temperature).

This repository is developed as a course project for “Massively Parallel Programming on GPUs”, Master’s Degree in Computer Science, University of Calabria (Italy).
