import numpy as np

from env import PokemonDQNEnv


def choose_masked_random_action(agent_obs: dict) -> int:
    mask = agent_obs["action_mask"]
    valid_actions = np.where(mask)[0]

    if len(valid_actions) == 0:
        raise RuntimeError("No valid actions available.")

    return int(np.random.choice(valid_actions))


def main():
    print("Creating environment...")
    env = PokemonDQNEnv()

    print("Calling reset...")
    obs, info = env.reset()

    print("Environment reset successful.")
    print("Agents:", list(obs.keys()))

    total_rewards = {agent: 0.0 for agent in obs.keys()}

    for step in range(200):
        print(f"\nStep {step}")

        actions = {}

        for agent, agent_obs in obs.items():
            observation = agent_obs["observation"]
            action_mask = agent_obs["action_mask"]
            valid_actions = np.where(action_mask)[0]

            print(
                f"{agent}: obs_shape={observation.shape}, "
                f"valid_actions={valid_actions}"
            )

            assert observation.shape == env.observation_space.shape
            assert action_mask.shape == (env.action_space.n,)

            if len(valid_actions) == 0:
                print(f"Skipping {agent}: no legal action this step.")
                continue

            actions[agent] = choose_masked_random_action(agent_obs)

        if not actions:
            print("No agents can act this step. Ending sanity check.")
            break

        print("Actions:", actions)

        obs, rewards, terminations, truncations, infos = env.step(actions)

        print("Rewards:", rewards)
        print("Terminations:", terminations)
        print("Truncations:", truncations)

        for agent, reward in rewards.items():
            total_rewards[agent] = total_rewards.get(agent, 0.0) + reward

        if all(terminations.values()) or all(truncations.values()):
            break

    env.close()

    print("\nSanity check complete.")
    print("Total rewards:", total_rewards)


if __name__ == "__main__":
    main()