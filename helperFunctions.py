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

@njit 
def find_target_relay(state, relay_positions, deadzone_angle=np.cos(np.deg2rad(120))):
    x, y, z, _, _, _ = state
    mirror = np.array([x,y,z])
    mirror_normalized = mirror / np.linalg.norm(mirror)

    # dot products on the normalized mirror and relay_positions
    dot_products = np.dot(
        relay_positions / np.linalg.norm(relay_positions),
        mirror_normalized)
    sorted_indices = np.argsort(dot_products)[::-1] # reverse the order from biggest to smallest

    # check the sorted array for angles and then for distance
    # terminates early if in the next step the distance didn't improve
    best_distance = np.inf
    target_index = -1
    for i in sorted_indices:
        relay = relay_positions[i]
        # relay_normalized = relay / np.linalg.norm(relay)

        mirror_to_relay = relay - mirror
        mirror_to_relay_normalized = mirror_to_relay / np.linalg.norm(mirror_to_relay)

        # check angles
        # at 120° the deadzone is at -0.5 = cos(120°)
        # if the dot product returns a smaller value than this, it means that the angle is >120°
        # in this case, pass on this i and go to the next
        if np.dot(-mirror_normalized, mirror_to_relay_normalized) <= deadzone_angle:
            pass
        else:
            # check distance
            if np.linalg.norm(relay) < best_distance:
                best_distance = np.linalg.norm(relay)
                target_index = sorted_indices[i]
            # exit the for loop if distance wasn't improved
            else:
                break

    if target_index >= 0:
        return relay_positions[sorted_indices][target_index], target_index
    else:
        return np.zeros(3, dtype=np.float64), -1 # looking at Sun if reflection not possible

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

@njit 
def vectorized_mirror_dynamics(mirror_states, relay_positions, masses, sail_areas, 
                              M_central, deadzone_angles):
    
    n_mirrors = mirror_states.shape[0]
    derivatives = np.empty((n_mirrors, 6), dtype=np.float64)
    
    for i in range(n_mirrors):
        state = mirror_states[i]
        x, y, z, vx, vy, vz = state
        r = np.sqrt(x*x + y*y + z*z)
        
        # Gravitational acceleration
        a_grav = -G * M_central / (r*r*r) * np.array([x, y, z])
        
        # Find target and calculate radiation pressure
        target_pos, _ = find_target_relay(state, relay_positions, deadzone_angles[i])
        a_rad = calculate_radiation_pressure(
            state, target_pos, sail_areas[i], masses[i], r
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