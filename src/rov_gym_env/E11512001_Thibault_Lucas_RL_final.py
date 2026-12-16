# Slide Example for Q-Learning (RL-Course NTNU, Saeedvand)
import gymnasium as gym
import numpy as np
import time
import matplotlib.pyplot as plt

# env = gym.make('FrozenLake-v1')
env = gym.make('Taxi-v4')#, render_mode="human") 
# env = gym.make('CliffWalking-v0')#, render_mode="human") 
# env = gym.make('Myslide-v1')  # Important: The player may slip (20% error).
# env = gym.make("Blackjack-v1") # ** Practice, Solve as practice **

def plot_1(rewards, epsilon_decay):
    fig, ax1 = plt.subplots()

    color = 'tab:green'
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward', color=color)
    ax1.plot(rewards, color=color, label='Reward')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis

    color = 'tab:blue'
    ax2.set_ylabel('Epsilon', color=color)  # we already handled the x-label with ax1
    ax2.plot(epsilon_decay, color=color, label='Epsilon Decay')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()  # otherwise the right y-label is slightly clipped
    plt.title('Total Reward and Epsilon Decay - Q-Learning')
    plt.grid(axis='x', color='0.80')
    plt.show()

def plot(ax1,ax2,rewards, epsilon_decay,learning_algo="Q-learning"):
    
    if learning_algo=="Q-learning":
        color = 'tab:green'
    elif learning_algo=="SARSA":
        color = "tab:orange"
    else:
        color = "tab:red"
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward', color=color)
    ax1.plot(rewards, color=color, label=f'Reward for {learning_algo}')
    ax1.tick_params(axis='y', labelcolor=color)

    color = 'tab:blue'
    ax2.set_ylabel('Epsilon', color=color)  # we already handled the x-label with ax1
    ax2.plot(epsilon_decay, color=color, label='Epsilon Decay')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()  # otherwise the right y-label is slightly clipped
    #plt.title('Total Reward and Epsilon Decay - Q-Learning')
    plt.grid(axis='x', color='0.80')


def Q_value_initialize(state, action, type = 0):
    if type == 1:
        return np.ones((state, action))
    elif type == 0:
        return np.zeros((state, action))
    elif type == -1:
        return np.random.random((state, action))
   

def epsilon_greedy(Q, epsilon, s):
    if np.random.rand() > epsilon:
        action = np.argmax(Q[s, :]).item()
    else:
        action = env.action_space.sample() 
    return action

def normalize(list): # you can use this to normalize your plot values
    xmin = min(list) 
    xmax = max(list)
    for i, x in enumerate(list):
        list[i] = (x-xmin) / (xmax-xmin)
    return list 

def Qlearning(alpha, gamma, epsilon, episodes, max_steps, EPS_START, EPS_END, n_tests):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = Q_value_initialize(n_states, n_actions, type = 0)
    timestep_reward = []
    epsilon_values = [] 
    epsilon_decay_rate = -np.log(EPS_END / EPS_START) / episodes
    
    for episode in range(episodes):
        print(f"Episode: {episode}")
        s, info = env.reset() # read also state
        
        epsilon_threshold = EPS_START * np.exp(-epsilon_decay_rate * episode)
        epsilon_values.append(epsilon_threshold)

        t = 0
        total_reward = 0
        while t < max_steps:
            t += 1
            a = epsilon_greedy(Q, epsilon_threshold, s)

            # Taxi-Driver ewward: -1 per step, +20 delivering passenger, -10 wrong “pickup” and “drop-off”
            s_, reward, terminated, truncated, info = env.step(a)
            total_reward += reward
            Q_max_action = np.argmax(Q[s_, :]).item()

            if terminated or truncated:
                Q[s, a] += alpha * (reward - Q[s, a])
            else:
                Q[s, a] += alpha * (reward + (gamma * Q[s_, Q_max_action]) - Q[s, a])
            s = s_
            
            if terminated or truncated:
                s, info = env.reset()

        timestep_reward.append(total_reward)

        print(f"Episode: {episode}, steps: {t}, Total reward: {total_reward}")
    
    # plot(normalize(timestep_reward), epsilon_values) # normalized reward
    plot(ax1,ax2,timestep_reward, epsilon_values)
    return timestep_reward, Q

def SARSA(alpha, gamma, epsilon, episodes, max_steps, EPS_START, EPS_END, n_tests):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = Q_value_initialize(n_states, n_actions, type = 0)
    timestep_reward = []
    epsilon_values = [] 
    epsilon_decay_rate = -np.log(EPS_END / EPS_START) / episodes
    
    for episode in range(episodes):
        print(f"Episode: {episode}")
        s, info = env.reset() # read also state
        
        epsilon_threshold = EPS_START * np.exp(-epsilon_decay_rate * episode)
        epsilon_values.append(epsilon_threshold)

        t = 0
        total_reward = 0
        while t < max_steps:
            t += 1
            a = epsilon_greedy(Q, epsilon_threshold, s)

            # Taxi-Driver ewward: -1 per step, +20 delivering passenger, -10 wrong “pickup” and “drop-off”
            s_, reward, terminated, truncated, info = env.step(a)
            total_reward += reward
            a_ = epsilon_greedy(Q, epsilon_threshold, s_)
            Q_next_action = Q[s_,a_]

            if terminated or truncated:
                Q[s, a] += alpha * (reward - Q[s, a])
            else:
                Q[s, a] += alpha * (reward + (gamma * Q_next_action - Q[s, a]))
            s = s_
            
            if terminated or truncated:
                s, info = env.reset()

        timestep_reward.append(total_reward)

        print(f"Episode: {episode}, steps: {t}, Total reward: {total_reward}")
    
    # plot(normalize(timestep_reward), epsilon_values) # normalized reward
    plot(ax1,ax2,timestep_reward, epsilon_values, learning_algo="SARSA")
    return timestep_reward, Q

def ESARSA(alpha, gamma, epsilon, episodes, max_steps, EPS_START, EPS_END, n_tests):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = Q_value_initialize(n_states, n_actions, type = 0)
    timestep_reward = []
    epsilon_values = [] 
    epsilon_decay_rate = -np.log(EPS_END / EPS_START) / episodes
    
    for episode in range(episodes):
        print(f"Episode: {episode}")
        s, info = env.reset() # read also state
        
        epsilon_threshold = EPS_START * np.exp(-epsilon_decay_rate * episode)
        epsilon_values.append(epsilon_threshold)

        t = 0
        total_reward = 0
        while t < max_steps:
            t += 1
            a = epsilon_greedy(Q, epsilon_threshold, s)

            # Taxi-Driver ewward: -1 per step, +20 delivering passenger, -10 wrong “pickup” and “drop-off”
            s_, reward, terminated, truncated, info = env.step(a)
            total_reward += reward
            a_ = epsilon_greedy(Q, epsilon_threshold, s_)
            Q_max_action = np.argmax(Q[s_, :])
            # I think that's how we represent the epsilon-greedy policy
            sum_Q_next_actions = epsilon*Q_max_action+(1-epsilon)*(np.sum(Q[s_,:])-Q_max_action)

            if terminated or truncated:
                Q[s, a] += alpha * (reward - Q[s, a])
            else:
                Q[s, a] += alpha * (reward + (gamma * sum_Q_next_actions - Q[s, a]))
            s = s_
            
            if terminated or truncated:
                s, info = env.reset()

        timestep_reward.append(total_reward)

        print(f"Episode: {episode}, steps: {t}, Total reward: {total_reward}")
    
    # plot(normalize(timestep_reward), epsilon_values) # normalized reward
    plot(ax1,ax2,timestep_reward, epsilon_values,learning_algo="ESARSA")
    return timestep_reward, Q

#----------------------------------------------------
def test_agent(Q, n_tests = 1, delay=0.3, max_steps_test = 100):
    env = gym.make('Taxi-v4', render_mode="human") 
    # env = gym.make('CliffWalking-v0', render_mode="human")
    # env = gym.make('FrozenLake-v1', render_mode="human")
    # env = gym.make("Blackjack-v1", render_mode="human") # **Solve**

    for testing in range(n_tests):
        print(f"Test #{testing}")
        s, info = env.reset()
        t = 0
        while t < max_steps_test:
            t += 1
            time.sleep(delay)
            a = np.argmax(Q[s, :]).item()
            print(f"Chose action {a} for state {s}")
            s, reward, terminated, truncated, info = env.step(a)
            #time.sleep(1)

            if terminated or truncated:
                print("Finished!", reward)
                time.sleep(delay)
                break

if __name__ == "__main__":
    alpha = 0.3 # learning rate
    gamma = 0.95 # discount factor
    episodes = 800
    max_steps = 1500 

    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis

    epsilon = 0.01 # epsilon greedy exploration-explotation (higher more random)
    EPS_START = 1
    EPS_END = 0.0001# put end value lower so that the greedy behavior starts sooner
    timestep_reward, Q = Qlearning(alpha, gamma, epsilon, episodes, max_steps, EPS_START, EPS_END, n_tests=2)
    timestep_reward_2, Q_2 = SARSA(alpha, gamma, epsilon, episodes, max_steps, EPS_START, EPS_END, n_tests=2)
    timestep_reward_3, Q_3 = ESARSA(alpha, gamma, epsilon, episodes, max_steps, EPS_START, EPS_END, n_tests=2)
    ax1.legend()
    plt.show()
    # Test policy (no learning)
    #print(f"Q values:\n{Q}\nTesting now:")
    number_of_tests = 5
    test_agent(Q, number_of_tests)
