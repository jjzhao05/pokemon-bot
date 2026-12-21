from env import PokemonDQNEnv

env = PokemonDQNEnv()

obs, info = env.reset()

print(type(obs))

for agent, data in obs.items():
    print(agent)
    print(data["observation"].shape)
    print(data["action_mask"])