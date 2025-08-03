import numpy as np
from numba import njit 

# Constants
AU = 1.496e11  # meters (1 Astronomical Unit)
G = 6.67430e-11  # m^3 kg^-1 s^-2 (gravitational constant)
c = 3e8  # m/s (speed of light)
radiation_pressure_sun = 4.56e-6  # N/m^2 at 1 AU

def orbital_elements_to_state(a, e, i, omega, Omega, f, mu):
    """
    Convert orbital elements to Cartesian state vector.
    a: semi-major axis (m)
    e: eccentricity
    i: inclination (rad)
    omega: argument of periapsis (rad)
    Omega: longitude of ascending node (rad)
    f: true anomaly (rad)
    mu: standard gravitational parameter (G*M)
    Return: [x, y, z, vx, vy, vz]
    """
    # 1. Position and velocity in perifocal frame
    r = a * (1 - e**2) / (1 + e*np.cos(f))
    x_p = r * np.cos(f)
    y_p = r * np.sin(f)
    z_p = 0

    # Velocity in perifocal
    h = np.sqrt(mu * a * (1 - e**2))
    vx_p = -mu/h * np.sin(f)
    vy_p = mu/h * (e + np.cos(f))
    vz_p = 0

    # Rotation matrix
    cosO, sinO = np.cos(Omega), np.sin(Omega)
    cosi, sini = np.cos(i), np.sin(i)
    cosw, sinw = np.cos(omega), np.sin(omega)
    R = np.array([
        [cosO*cosw - sinO*sinw*cosi, -cosO*sinw - sinO*cosw*cosi, sinO*sini],
        [sinO*cosw + cosO*sinw*cosi, -sinO*sinw + cosO*cosw*cosi, -cosO*sini],
        [sinw*sini, cosw*sini, cosi]
    ])
    # State in inertial frame
    r_vec = np.dot(R, [x_p, y_p, z_p])
    v_vec = np.dot(R, [vx_p, vy_p, vz_p])
    return np.concatenate((r_vec, v_vec))

# @njit 
def find_target_relay(mirror_states, relay_positions, deadzone_angles):

    # compute the positions from relays to each mirror (this should give a N_mirror x N_relay matrix)
    mirror_positions = mirror_states[:, :3]
    mirror_positions_normalized = mirror_positions / np.linalg.norm(mirror_positions, axis=1, keepdims=True)

    # sort for closest to farthest relay to mirrors

    # Compute all pairwise vectors: shape (N_mirrors, N_relays, 3)
    mirrors_to_relays_vectors = relay_positions[None, :, :] - mirror_positions[:, None, :]
    mirrors_to_relays_vectors_normalized = mirrors_to_relays_vectors / np.linalg.norm(mirrors_to_relays_vectors, axis=2, keepdims=True)

    mirrors_to_relays_distances = np.linalg.norm(mirrors_to_relays_vectors, axis=2)
    sorted_indices = np.argsort(mirrors_to_relays_distances, axis=1)

    # compute the cosine angles
    cos_angles = np.einsum(
        'ij,ijk->ik',
        -mirror_positions_normalized,
        mirrors_to_relays_vectors_normalized
    )

    # print(cos_angles)

    # create a mask from comparing cosine angles with deadzone_angles
    # cos_angles: shape (N_mirrors, N_relays)
    # deadzone_angles: shape (N_mirrors, 1)
    outside_deadzone_mask = cos_angles > deadzone_angles[:, None]  # shape (N_mirrors, N_relays)

    # apply this mask an choose the first non-zero element for each mirror
    # sorted_indices: (N_mirrors, N_relays)
    # outside_deadzone_mask: (N_mirrors, N_relays)
    # relay_positions: (N_relays, 3)

    # Mask sorted relays for each mirror
    sorted_mask = np.take_along_axis(outside_deadzone_mask, sorted_indices, axis=1)

    # Find first valid relay index for each mirror (returns -1 if none found)
    first_valid = np.argmax(sorted_mask, axis=1)
    no_valid = ~np.any(sorted_mask, axis=1)
    first_valid[no_valid] = -1

    # Get the relay indices
    target_indices = np.full(sorted_indices.shape[0], -1, dtype=np.int64)
    target_indices[~no_valid] = np.take_along_axis(sorted_indices, first_valid[:, None], axis=1)[~no_valid, 0]

    # Get the relay positions
    target_relay_positions = np.zeros((sorted_indices.shape[0], 3), dtype=np.float64)
    valid_mask = target_indices != -1
    target_relay_positions[valid_mask] = relay_positions[target_indices[valid_mask]]

    return target_indices, target_relay_positions

@njit 
def calculate_radiation_pressure(state, target, sail_area, mass, r):
    """
    Calculates the mirror normal such that the light is reflected towards the target
    and returns the acceleration due to radiation pressure experienced
    by the satellite
    """
    x, y, z, vx, vy, vz = state
    mirror = np.array([x,y,z])
    # target = np.array([target[0],target[1],target[2]])
    mirror_to_target = target - mirror

    # obtain the mirror normal to reflect light from Sun to target
    mirror_normal = (mirror_to_target - mirror) / np.linalg.norm(mirror_to_target - mirror)
    
    # r = np.sqrt(x**2 + y**2 + z**2)
    P = radiation_pressure_sun * (AU / r)**2
    a_rad_mag = P * sail_area / mass

    return a_rad_mag * -mirror_normal # radiation pressure acts opposite to normal

# @njit 
def vectorized_mirror_dynamics(mirror_states, relay_positions, masses, sail_areas, 
                              M_central, deadzone_angles):
    
    n_mirrors = mirror_states.shape[0]
    derivatives = np.empty((n_mirrors, 6), dtype=np.float64)

    target_posistions, _ = find_target_relay(mirror_states, relay_positions, deadzone_angles)
    
    for i in range(n_mirrors):
        state = mirror_states[i]
        x, y, z, vx, vy, vz = state
        r = np.sqrt(x*x + y*y + z*z)
        
        # Gravitational acceleration
        a_grav = -G * M_central / (r*r*r) * np.array([x, y, z])
        
        # Find calculate radiation pressure
        a_rad = calculate_radiation_pressure(
            state, target_posistions[i], sail_areas[i], masses[i], r
        )
        
        a_total = a_grav + a_rad
        derivatives[i] = [vx, vy, vz, a_total[0], a_total[1], a_total[2]]
    
    return derivatives

@njit
def vectorized_relay_dynamics(relay_states, M_central):
    n_relays = relay_states.shape[0]
    derivatives = np.empty((n_relays, 6), dtype=np.float64)

    # Extract columns (vectorized slicing)
    x = relay_states[:, 0]   # All x positions
    y = relay_states[:, 1]   # All y positions  
    z = relay_states[:, 2]   # All z positions
    vx = relay_states[:, 3]  # All x velocities
    vy = relay_states[:, 4]  # All y velocities
    vz = relay_states[:, 5]  # All z velocities

    r = np.sqrt(x*x + y*y + z*z)  # Distance for all relays
    
    # Gravitational acceleration (vectorized)
    a_grav_x = -G * M_central * x / (r*r*r)
    a_grav_y = -G * M_central * y / (r*r*r)
    a_grav_z = -G * M_central * z / (r*r*r)

    # Fill derivatives array
    derivatives[:, 0] = vx
    derivatives[:, 1] = vy
    derivatives[:, 2] = vz
    derivatives[:, 3] = a_grav_x
    derivatives[:, 4] = a_grav_y
    derivatives[:, 5] = a_grav_z
    
    return derivatives