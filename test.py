obs = env.reset()

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

done = False
while not done:
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)

    print("Pointgoal:", obs["pointgoal_with_gps_compass"])
    print("Reward:", reward)
    print("Distance:", info["distance_to_goal"])
    print("Success:", info["success"])
