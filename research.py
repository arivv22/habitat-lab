import habitat
from habitat.sims.habitat_simulator.actions import HabitatSimActions
import numpy as np
import random
import cv2


CONFIG_PATH = "benchmark/nav/pointnav/pointnav_habitat_test.yaml"


def transform_rgb_bgr(image):
    return image[:, :, [2, 1, 0]]


def print_spaces(env):
    print("\n===== OBSERVATION SPACE =====")
    print(env.observation_space)

    for k, v in env.observation_space.spaces.items():
        print(f"{k} -> shape: {v.shape}, dtype: {v.dtype}")

    print("\n===== ACTION SPACE =====")
    print(env.action_space)
    print("Number of actions:", env.action_space.n)


def random_policy():
    return random.choice([
        HabitatSimActions.move_forward,
        HabitatSimActions.turn_left,
        HabitatSimActions.turn_right,
        HabitatSimActions.stop,
    ])


def run_episode(env, render=True):
    obs = env.reset()
    done = False
    step_count = 0
    total_reward = 0.0

    prev_distance = obs["pointgoal_with_gps_compass"][0]

    while not done:

        action = random_policy()

        obs = env.step(action)
        metrics = env.get_metrics()

        # ===== SIMPLE REWARD SHAPING =====
        current_distance = obs["pointgoal_with_gps_compass"][0]

        # reward based on distance reduction
        reward = prev_distance - current_distance

        # small step penalty
        reward -= 0.01

        # success bonus
        if action == HabitatSimActions.stop and current_distance < 0.2:
            reward += 10.0

        total_reward += reward
        prev_distance = current_distance

        if render:
            cv2.imshow("RGB", transform_rgb_bgr(obs["rgb"]))
            cv2.waitKey(1)

        step_count += 1
        done = env.episode_over

        print(f"""
        Step: {step_count}
        Action: {action}
        Distance to goal: {current_distance:.3f}
        Reward: {reward:.4f}
        """)

    print("\n===== EPISODE FINISHED =====")
    print("Total steps:", step_count)
    print("Total reward:", total_reward)
    print("Metrics:", metrics)


def main():
    env = habitat.Env(config=habitat.get_config(CONFIG_PATH))

    print("Environment created successfully.")

    print_spaces(env)

    run_episode(env)

    env.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
