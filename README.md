## Solar Sail Satellite Swarm Simulator

This project simulates the orbital dynamics of a swarm of mirror satellites and relays, and interactively visualizes in 3D. Of particular interest is the stability of the Jenkins configuration, which is "stable short term, but unstable long-term" [1](https://burtleburtle.net/bob/scifi/dyson.html). Asymmetric gravitation (from swarm's own mass, Sun's gravitational spherical harmonics and other planets) and solar radiation pressure will make the mirrors change their orbit constantly.

A decentralized control law using String Stability for orbital "platoons" of mirrors and rigidity theory for keeping a toroidal surface *will* be applied and its stability and propellant consumption tested.

### More Details

Each mirror satellite targets a relay satellite. Mirrors cannot reflect light if the angle between the Sun and a relay is too flat. Mirrors reflect the light to the closest relay, which does allow reflection.

Due to this attidue change, the solar radiation pressure acting on the mirrors will have an acceleration component that is tangential to the orbit. Of course we could implement Hall effect thrusters on each mirror that will counteract these effects, but this will require a global orbital structure and constant checking for the position of each mirror. Centralized control cannot reliably scale with the satellite count of a Dyson Swarm. Therefore decentralized control law should be used, that doesn't force the mirrors on a predefined orbit, but dynamically adjsut the whole structure, such that the toroidal shape of the Jenkins configuration is conserved (which guarantees non-collision).

## Code Description

Open the Jupyter Notebook `own_simulator.ipynb` to experiment with all functions, and make sure to install all the python packages. Packages were installed through conda with the channel conda-forge.

If you just want numerical simualtion results and visualize them in Makie, run `test_speed.py` (change the mirror and relay satellite parameters to your liking). Once the python script finished, enter Julia command line with `julia +1.10.9` and launch the visualization with `include("visualization.jl")`.

Python version 3.12.2 and Julia version 1.10.9 were used.

### Python Part

Numerical orbital dynamics are iteratively computed using scipy `solve_ivp`. Code is (almost completely) vectoried. Still need to implement multi-threading and maybe GPU usage.

#### Goal for computational speed

Currently, 1000 mirror satellites for 50 orbits targetting 3 relays is predicted to compute for 14 hours. 

Considering that a Dyson Swarm might consist of millions or billion of mirrors, a **significant** speed increase must still be achieved.

### Julia Part

Using Makie for interactive 3D visualization of the numerical simualtion results done with python.

## Todos
- [ ] Vectorize `find_target_relay`
- [ ] Accelerate the numerical simulation by mulit-threading or GPU usage
- [ ] Add inter-mirror satellites gravitational effects
- [ ] add other planets (Mercury, Venus, Earth, Mars and Jupiter)
- [ ] Create a whole data science pipeline to 
- [ ] Write the decentralized control law and find out how much energy mirror need to keep distances and uphold stable orbital trajectories.