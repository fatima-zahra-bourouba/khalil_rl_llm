import numpy as np


def compute_reward(ctx):
    """Eureka-style reward for HumanoidHurdleEnv.
    
    Focus: Phase-specific dense shaping to force approach, jump, and recovery.
    Improved obstacle crossing by rewarding vertical clearance and momentum 
    maintenance during the critical transition phase.
    """
    x_vel = ctx["x_velocity"]
    dist_obs = ctx["distance_to_obstacle"]
    torso_x = ctx["torso_x"]
    torso_z = ctx["torso_z"]
    min_foot_z = ctx["min_foot_z"]
    obs_x = ctx["obstacle_x"]
    obs_h = ctx["obstacle_height"]
    upright = ctx["upright"]
    is_healthy = ctx["is_healthy"]
    contact_count = ctx["hurdle_contact_count"]
    action = ctx["action"]
    passed_once = ctx["passed_obstacle_once"]

    # 1. Phase-Dependent Progress & Shaping
    progress_reward = 0.0
    
    # Phase 1: Approach (dist_obs > 1.5)
    if dist_obs > 1.5:
        # Reward velocity towards obstacle, but penalize excessive height to keep feet grounded
        approach_weight = np.exp(-0.5 * (dist_obs / 2.0)**2)
        progress_reward = x_vel * 5.0 * approach_weight - 0.5 * max(0.0, torso_z - 0.5)
        
    # Phase 2: Clearance Zone (0.5 > dist_obs > -0.5)
    elif -0.5 <= dist_obs <= 1.5:
        # Reward lifting the center of mass and feet above the obstacle height
        # We use a smooth hinge loss to reward clearance without over-incentivizing extreme jumps
        clearance_torso = max(0.0, torso_z - (obs_h + 0.2))
        clearance_feet = max(0.0, min_foot_z - (obs_h + 0.1))
        
        # Maintain horizontal momentum is crucial to prevent landing on the hurdle
        momentum_retention = x_vel * 3.0
        progress_reward = (clearance_torso * 10.0) + (clearance_feet * 10.0) + momentum_retention
        
    # Phase 3: Post-Hurdle (dist_obs < -0.5)
    else:
        # Pure sprinting: maximize x_velocity
        progress_reward = x_vel * 8.0

    # 2. Stability & Survival
    # Uprightness is the foundation of locomotion
    upright_reward = 5.0 if upright else -10.0
    # Health is the terminal constraint
    survive_reward = 5.0 if is_healthy else -20.0
    
    # 3. Penalties
    # Penalize contact with the obstacle (scaled by frequency)
    collision_penalty = -15.0 * contact_count
    
    # Penalty for backward movement or stalling during approach
    drift_penalty = -5.0 if (dist_obs < 2.5 and x_vel < 0.5) else 0.0
    
    # Regularization: minimize control effort (L2 norm of action)
    energy_penalty = -0.05 * float(np.sum(np.square(action)))

    # 4. One-time Bonus
    # Large reward for successfully clearing the obstacle x-coordinate
    pass_bonus = 250.0 if (torso_x > obs_x + 1.0 and not passed_once) else 0.0

    reward_terms = {
        "progress_reward": float(progress_reward),
        "upright_reward": float(upright_reward),
        "survive_reward": float(survive_reward),
        "collision_penalty": float(collision_penalty),
        "drift_penalty": float(drift_penalty),
        "energy_penalty": float(energy_penalty),
        "pass_bonus": float(pass_bonus),
    }

    total_reward = sum(reward_terms.values())
    return float(total_reward), reward_terms
