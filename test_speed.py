import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import importlib
from time import time, sleep

import SatelliteClasses
importlib.reload(SatelliteClasses)
import helperFunctions
importlib.reload(helperFunctions)

from SatelliteClasses import MirrorSatellite, RelaySatellite, SatelliteSwarm
from helperFunctions import orbital_elements_to_state, find_target_relay

# Physical constants
AU = 1.496e11  # meters
G = 6.67430e-11  # m^3 kg^-1 s^-2
c = 3e8  # m/s
radiation_pressure_sun = 4.56e-6  # N/m^2 at 1 AU

# Test with a smaller mass object (0.1% of Sun's mass)
M_central = 0.1 * 1.989e30  # kg - much smaller central mass

sail_area = 100  # m^2
mass = 300  # kg
semi_major_axis = 0.3 * AU
eccentricity = 0.1
inclination = np.deg2rad(33)
omega = np.deg2rad(0)
N_mirrors_per_orbit = 5
N_orbits = 20

def non_equal_true_anomalies():
    # Example: arbitrary non-equal spacing (modify as needed)
    base_angles = np.array([0, 8, 22, 90, 160])  # degrees (non-uniform gaps)
    return np.deg2rad(base_angles)

Omega_values = np.linspace(0, 2*np.pi, N_orbits, endpoint=False)
mirror_satellites = []

for k, Omega_k in enumerate(Omega_values):
    true_anomalies = non_equal_true_anomalies()
    for f in true_anomalies:
        # -- Insert your orbital_elements_to_state call here --
        initial_state_mirror = orbital_elements_to_state(
            a=semi_major_axis,
            e=eccentricity,
            i=inclination,
            omega=omega,
            Omega=Omega_k,
            f=f,
            mu=G*M_central
        )
        mirror = MirrorSatellite(initial_state_mirror, M_central, mass, sail_area)
        mirror_satellites.append(mirror)

print(f'Number of satellites: {len(mirror_satellites)}')

# Defining Relay Satellites
N_relays = 3
relay_a = 0.7 * AU

relay_satellites = []
for j in range(N_relays):
    true_anomaly_j = 2 * np.pi * j / N_relays  # Spread in longitude
    # a, e, i, omega, Omega, f
    initial_state_relay = orbital_elements_to_state(
        a = 0.7 * AU,
        e = 0.0001,
        i = np.deg2rad(0),
        omega = np.deg2rad(0),
        Omega = np.deg2rad(0),
        f = true_anomaly_j,
        mu = G*M_central
    )

    relay = RelaySatellite(initial_state_relay, M_central, 3000)
    
    relay_satellites.append(relay)

# Simulation parameters - multiple orbits
seconds_per_day = 3600 * 24 # = 86400
# Calculate orbital period
T_orbit = 2 * np.pi * np.sqrt(semi_major_axis**3 / (G * M_central))
number_of_orbits = 5
simulation_days = int(number_of_orbits * T_orbit / seconds_per_day)
T = simulation_days * seconds_per_day
print(f"Simulation time evaluation steps are {T}")
print(f"Orbital period: {T_orbit/seconds_per_day:.1f} days")
print(f"Simulating for: {simulation_days} days ({number_of_orbits} orbits)")

# T = 1000
# print(f"Simulation time overwrite: time steps are {T}")
time_eval = np.linspace(0, T, 10000)

# # Create swarm from mirror and relay satellites
# swarm = SatelliteSwarm(mirror_satellites, relay_satellites)

# # call this once, so we precompile all functions
# swarm.dynamics(0, swarm.initial_state)
# start = time()

# # Run simulation
# # Integrate with very tight tolerances for long-term orbital accuracy
# result = solve_ivp(swarm.dynamics, [0, T], swarm.initial_state, t_eval=time_eval, rtol=1e-9, atol=1e-12, method='DOP853')

# print(f"finished after {round(time() - start, 10)} seconds")

# Create swarm from mirror and relay satellites
swarm = SatelliteSwarm(mirror_satellites, relay_satellites)

# call this once, so we precompile all functions
swarm.dynamics_vectorized(0, swarm.initial_state)
start = time()

# Run simulation
# Integrate with very tight tolerances for long-term orbital accuracy
result = solve_ivp(swarm.dynamics_vectorized, [0, T], swarm.initial_state, t_eval=time_eval, rtol=1e-9, atol=1e-12, method='DOP853')

print(f"vectorized version finished after {round(time() - start, 10)} seconds")

# compute target history
swarm.compute_target_history(result)
print(f"The target history has this shape: {swarm.target_history.shape}")

# Save the results
np.savetxt('result_y.txt', result.y)
np.savetxt('target_history.txt', np.array(swarm.target_history), fmt='%d')
np.savetxt('t_eval.txt', time_eval)

