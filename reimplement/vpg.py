import gym.envs
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import torch.functional as F
from torch.distributions import Categorical, Normal
from torch.optim import Adam

import numpy as np
import gym
from gym.spaces import Discrete, Box
from models import MLPActorCritic
from utils import *
from tqdm import tqdm




    



    
def vpg(env_constructor, ac_constructor=MLPActorCritic, ac_kwargs=dict(), seed=0, 
        steps_per_epoch=4000, epochs=50, gamm=0.99, lamb=0.97, actor_lr=3e-4,
        critic_lr=1e-3, train_v_iters=80, max_ep_len=1000, save_freq=10):
    
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = env_constructor()
    # 只考虑Discrete和Box
    o_space = env.observation_space
    a_space = env.action_space

    obs_dim = o_space.n if isinstance(o_space, Discrete) else o_space.shape[0]
    discrete_action = isinstance(a_space, Discrete)
    act_dim = a_space.n if discrete_action else a_space.shape[0]

    ac = MLPActorCritic(obs_dim, act_dim, discrete_action=discrete_action, **ac_kwargs)
    actor_opt = Adam(ac.actor.parameters(), lr=actor_lr)
    critic_opt = Adam(ac.critic.parameters(), lr=critic_lr)

    buffer = GAEBuffer(steps_per_epoch, obs_dim, act_dim, gamm, lamb)
    
    log = {
        'avg_ep_length': [], 
        'avg_ep_return': [],
        'approx_kl': [],
        'entropy': [],
        'actor_loss': [],
        'critic_loss': [],
        }
    
    def actor_loss(data):
        obs, act, adv = data['obs'], data['act'], data['adv']
        pi, logp = ac.actor(obs, act)
        return -(logp * adv).mean()
    
    def actor_info(data):
        old_logp, obs, act = data['logp'], data['obs'], data['act']
        with torch.no_grad():
            pi, logp = ac.actor(obs, act)
        approx_kl = (old_logp - logp).mean().item()
        entropy = pi.entropy().mean().item()
        return approx_kl, entropy
    
    def critic_loss(data):
        obs, ret = data['obs'], data['ret']
        return ((ac.critic(obs) - ret)**2).mean()

    def update():
        data = buffer.get()
        actor_opt.zero_grad()
        a_loss = actor_loss(data)
        a_loss.backward()
        actor_opt.step()
        approx_kl, entropy = actor_info(data)

        for i in range(train_v_iters):
            critic_opt.zero_grad()
            c_loss = critic_loss(data)
            c_loss.backward()
            critic_opt.step()

        log['approx_kl'].append(approx_kl)
        log['entropy'].append(entropy)
        log['actor_loss'].append(a_loss)
        log['critic_loss'].append(c_loss)

    # ---start interacting and training---
    dirname = gen_dirname('vpg')
    o = env.reset()
    ep_t = 0
    ep_r = 0
    for epoch in range(epochs):
        ep_lengths = []
        ep_returns = []
        for t in tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}"):
            a, v, logp_a = ac.step(torch.as_tensor(o, dtype=torch.float32, device=device))
            next_o, r, done, _ = env.step(a)
            buffer.add(o, a, r, v, logp_a)
            ep_t += 1
            ep_r += r
            o = next_o
            truncated = not done and (ep_t == max_ep_len or t == steps_per_epoch - 1)
            if done:
                buffer.finish_episode(0)
                ep_lengths.append(ep_t)
                ep_returns.append(ep_r)
                ep_t = ep_r = 0
                o = env.reset()
            elif truncated:
                _, final_v, _ = ac.step(torch.as_tensor(o, dtype=torch.float32, device=device))
                buffer.finish_episode(final_v)
                if ep_t == max_ep_len:
                    ep_lengths.append(ep_t)
                    ep_returns.append(ep_r)
                ep_t = ep_r = 0
                o = env.reset()
        print(ep_lengths, ep_returns)
        
        log['avg_ep_length'].append(np.mean(ep_lengths))
        log['avg_ep_return'].append(np.mean(ep_returns))

        update()

        if (epoch + 1) % save_freq == 0:
            save_model(ac, '/'.join([dirname, 'epoch_%d_ac.pth' % (epoch+1)]))
            save_log(log, '/'.join([dirname, 'epoch_%d_log.pkl' % (epoch+1)]))
    
    keys = ['avg_ep_length', 
        'avg_ep_return',
        'approx_kl',
        'entropy']
    
    plot_log_data({k: v for k, v in log.items() if k in keys})





if __name__ == '__main__':
    vpg(lambda: gym.make('Swimmer-v3'), ac_kwargs=dict(), seed=666)