import numpy as np

from helperFunctions import orbital_elements_to_state, find_target_relay, vectorized_mirror_dynamics, vectorized_relay_dynamics

# Physical constants
AU = 1.496e11  # meters (1 Astronomical Unit)
G = 6.67430e-11  # m^3 kg^-1 s^-2 (gravitational constant)
c = 3e8  # m/s (speed of light)
radiation_pressure_sun = 4.56e-6  # N/m^2 at 1 AU

class CentralMass:
    def __init__(self):
        self.M_central = None
        self.radius = None
        self.mu = None

class MirrorSatellite:
    def __init__(self, initial_state, M_central, mass, sail_area):
        """
        Defines the parameters of a mirror satellite
        Args:
            mass (float): Mass of the satellite in kg
            sail_area (float): Area of the solar sail in m²
            M_central (float): Mass of the central body in kg
            relay_positions (list): Coordinates of all relay satellites
        """
        # constant variables
        self.initial_state = initial_state
        self.M_central = M_central
        self.mass = mass
        self.sail_area = sail_area

        self.deadzone_angle = np.cos(np.deg2rad(120))
    
    def calculate_radiation_pressure(self, state, target):
        """
        Calculates the mirror normal such that the light is reflected towards the target
        and returns the acceleration due to radiation pressure experienced
        by the satellite
        """
        x, y, z, vx, vy, vz = state
        mirror = np.array([x,y,z])
        target = np.array([target[0],target[1],target[2]])
        mirror_to_target = target - mirror

        # obtain the mirror normal to reflect light from Sun to target
        mirror_normal = (mirror_to_target - mirror) / np.linalg.norm(mirror_to_target - mirror)
        
        r = np.sqrt(x**2 + y**2 + z**2)
        P = radiation_pressure_sun * (AU / r)**2
        a_rad_mag = P * self.sail_area / self.mass

        return a_rad_mag * -mirror_normal # radiation pressure acts opposite to normal
    
    def dynamics(self, t, state, relay_positions):
        """
        Derivative function for the 3-DOF satellite dynamics.
        Includes gravitational force and solar radiation pressure.
        """
        x, y, z, vx, vy, vz = state
        r = np.sqrt(x**2 + y**2 + z**2)

        # Gravitational acceleration (towards Sun)
        a_grav = -G * self.M_central / r**3 * np.array([x, y, z])

        # Solar radiation pressure when satellite should reflect light to target position
        target_position, target_index = find_target_relay(state, relay_positions)
        a_rad = self.calculate_radiation_pressure(state, target_position)
        
        # Total acceleration
        a_total = a_grav + a_rad

        return [vx, vy, vz, a_total[0], a_total[1], a_total[2]]
    
    """def find_target_relay(self, state, relay_positions):
        x, y, z, _, _, _ = state
        relay_positions = np.array(relay_positions)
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
            if np.dot(-mirror_normalized, mirror_to_relay_normalized) <= self.deadzone_angle:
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
            return np.array([0, 0, 0]), -1 # looking at Sun if reflection not possible
    """
class RelaySatellite:
    def __init__(self, initial_state, M_central, mass):
        self.initial_state = initial_state
        self.M_central = M_central
        self.mass = mass

    def get_position(self, state):
        # state: [x, y, z, vx, vy, vz]
        return state[:3]

    def dynamics(self, t, state):
        # Example: relay is a passive body orbiting the Sun
        x, y, z, vx, vy, vz = state
        r = np.sqrt(x**2 + y**2 + z**2)
        a_grav = -G * self.M_central / r**3 * np.array([x, y, z])
        return [vx, vy, vz, a_grav[0], a_grav[1], a_grav[2]]

class SatelliteSwarm:
    def __init__(self, mirror_satellites, relay_satellites):
        self.mirrors = mirror_satellites  # list of MirrorSatellite objects
        self.relays = relay_satellites    # list of RelaySatellite objects

        # Build initial state vector: [mirror1_state, mirror2_state, ..., relay1_state, ...]
        self.n_mirrors = len(mirror_satellites)
        self.n_relays = len(relay_satellites)
        self.state_size = 6  # [x, y, z, vx, vy, vz] per satellite

        self.initial_state = np.concatenate(
            [sat.initial_state for sat in self.mirrors + self.relays]
        )

        self.target_history = None

        # build numpy arrays for all parameters to reduce class access and prepare for vectorized dynamics calculation
        self.mirror_masses = np.array([m.mass for m in self.mirrors])
        self.mirror_sail_areas = np.array([m.sail_area for m in self.mirrors])
        self.mirror_M_central = self.mirrors[0].M_central  # Assuming all same
        self.mirror_deadzone_angles = np.array([m.deadzone_angle for m in self.mirrors])

    def compute_target_history(self, solution):
        """
        Post-process the ODE solution to compute the target relay index for each mirror at each time step.
        Fills self.target_history with shape (n_times, n_mirrors).
        """
        n_times = solution.y.shape[1]
        self.target_history = np.full((n_times, self.n_mirrors), -1, dtype=np.int32)
        for k in range(n_times):
            state = solution.y[:, k]
            mirror_states = [
                state[i*self.state_size:(i+1)*self.state_size]
                for i in range(self.n_mirrors)
            ]

            relay_states = [
                state[(self.n_mirrors+i)*self.state_size:(self.n_mirrors+i+1)*self.state_size]
                for i in range(self.n_relays)
            ]

            relay_positions = [relay.get_position(relay_states[i]) for i, relay in enumerate(self.relays)]
            
            # numpy arrays because we are using the njit version which requires that
            mirror_states = np.array(mirror_states)
            relay_positions = np.array(relay_positions)

            for i, mirror in enumerate(self.mirrors):
                _, target_idx = find_target_relay(mirror_states[i], relay_positions)
                self.target_history[k, i] = target_idx

    def dynamics(self, t, state):
        # Unpack state vector
        mirror_states = [
            state[i*self.state_size:(i+1)*self.state_size]
            for i in range(self.n_mirrors)
        ]
        relay_states = [
            state[(self.n_mirrors+i)*self.state_size:(self.n_mirrors+i+1)*self.state_size]
            for i in range(self.n_relays)
        ]

        # Get relay positions for this timestep
        relay_positions = [relay.get_position(relay_states[i]) for i, relay in enumerate(self.relays)]
        relay_positions = np.array(relay_positions)

        # Compute derivatives for mirror and record the target relay
        # current_targets = []
        mirror_derivs = [
            mirror.dynamics(t, mirror_states[i],relay_positions)
            for i, mirror in enumerate(self.mirrors)
        ]

        # Compute derivatives for relays
        relay_derivs = [
            relay.dynamics(t, relay_states[i])
            for i, relay in enumerate(self.relays)
        ]

        # Concatenate all derivatives into a single vector
        return np.concatenate(mirror_derivs + relay_derivs)

    def dynamics_vectorized(self, t, state):
        # Reshape state into matrices
        mirror_states_sliced = state[:self.n_mirrors * self.state_size].reshape(
            self.n_mirrors, self.state_size
        )
        relay_states_sliced = state[self.n_mirrors * self.state_size:].reshape(
            self.n_relays, self.state_size
        )

        # mirror_states = [
        #     state[i*self.state_size:(i+1)*self.state_size]
        #     for i in range(self.n_mirrors)
        # ]
        
        # relay_states = [
        #     state[(self.n_mirrors+i)*self.state_size:(self.n_mirrors+i+1)*self.state_size]
        #     for i in range(self.n_relays)
        # ]

        # # Compare each element of the arrays
        # mirror_same = all(np.array_equal(mirror_states_sliced[i], mirror_states[i]) for i in range(self.n_mirrors))
        # relay_same = all(np.array_equal(relay_states_sliced[i], relay_states[i]) for i in range(self.n_relays))

        # print("Mirror extraction equivalent:", mirror_same)
        # print("Relay extraction equivalent:", relay_same)

        mirror_states = np.array(mirror_states_sliced)
        relay_states = np.array(relay_states_sliced)
        # Get relay positions (vectorized)
        # relay_positions = relay_states[:, :3]  # Extract x,y,z columns
        relay_positions = [relay.get_position(relay_states[i]) for i, relay in enumerate(self.relays)]
        relay_positions = np.array(relay_positions)
        
        # Vectorized mirror dynamics
        mirror_derivs = vectorized_mirror_dynamics(
            mirror_states, relay_positions, 
            self.mirror_masses, self.mirror_sail_areas,
            self.mirror_M_central, self.mirror_deadzone_angles
        )
        
        # Vectorized relay dynamics
        relay_derivs = vectorized_relay_dynamics(relay_states, self.mirror_M_central)
        
        return np.concatenate([mirror_derivs.ravel(), relay_derivs.ravel()])
