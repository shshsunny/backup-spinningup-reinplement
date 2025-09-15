import gym.envs
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import torch.functional as F
from torch.distributions import Categorical, Normal
from torch.distributions.kl import kl_divergence
from torch.optim import Adam
from torch import autograd

import numpy as np
import gym
from gym.spaces import Discrete, Box
from models import MLPActorCritic
from utils import *
from tqdm import tqdm


def ppo(env_constructor, ac_constructor=MLPActorCritic, ac_kwargs=dict(), seed=0, 
        steps_per_epoch=4000, epochs=50, gamm=0.99, lamb=0.97, actor_lr=3e-4,
        critic_lr=1e-3, train_pi_iters=80, train_v_iters=80, 
        target_kl=0.01, clip_ratio=0.2, max_ep_len=1000, save_freq=10):
    #TODO: 将trpo改为PPO

    # 相比VPG，删除了actor的学习率，因为actor的参数更新由特殊公式给出
    # 添加了delta（平均KL散度上界），damping_coeff（阻尼系数），cg_iters（共轭梯度法迭代次数），
    # backtrack_iters（回溯次数），backtrack_coeff（回溯衰减因子alpha）


    torch.manual_seed(seed)
    np.random.seed(seed)
    env = env_constructor()
    # 只考虑Discrete和Box
    o_space = env.observation_space
    a_space = env.action_space

    obs_dim = o_space.n if isinstance(o_space, Discrete) else o_space.shape[0]
    discrete_action = isinstance(a_space, Discrete)
    act_dim = a_space.n if discrete_action else a_space.shape[0]

    ac = ac_constructor(obs_dim, act_dim, discrete_action=discrete_action, **ac_kwargs)
    # MLPActorCritic其他可选参数：actor_hidden_sizes, critic_hidden_sizes, act_fn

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
    
    EPS = 1e-8 # small number to avoid dividing 0

    def _g(epsilon, adv):
        g_adv = adv.clone()
        g_adv[g_adv >= 0] *= 1 + epsilon
        g_adv[g_adv < 0] *= 1 - epsilon
        return g_adv
    
    def actor_loss(data):
        obs, act, adv, old_logp = data['obs'], data['act'], data['adv'], data['logp']
        ep_num = data['ep_num']
        pi, logp = ac.actor(obs, act) # logp带计算图
        ratio = torch.exp(logp - old_logp)
        loss = -torch.min(ratio * adv, _g(clip_ratio, adv)).mean()
        #approx_kl = (old_logp - logp).mean().item() # 近似反映
        #entropy = pi.entropy().mean().item()
        return loss, pi, logp
    
    def actor_info(data):
        obs, act, old_logp = data['obs'], data['act'], data['logp']
        with torch.no_grad():
            pi, logp = ac.actor(obs, act) # 要求actor刚经过一次更新
        approx_kl = (old_logp - logp).mean().item()
        entropy = pi.entropy().mean().item()
        return approx_kl, entropy
    
    def critic_loss(data):
        obs, ret = data['obs'], data['ret']
        loss = ((ac.critic(obs) - ret) **2).mean()
        return loss
    

    
    def mean_kl_divergence(pi, old_pi): # 估计平均KL散度
        # pi, old_pi是批量分布，要求平均
        return ac.actor.mean_kl_divergence(pi, old_pi) # 根据categorical/gaussian分别计算

    

    def update():
        data = buffer.get() # {o, a, v, rtg, adv, logp, ep_num}

        #---------------Actor更新-------------#
        a_losses = []
        for i in range(train_pi_iters):
            actor_opt.zero_grad()
            a_loss, _, _ = actor_loss(data)
            a_loss.backward()
            a_losses.append(a_loss.item())
            actor_opt.step()
            approx_kl, entropy = actor_info(data)
            if approx_kl > 1.5 * target_kl:
                print('KL exceeded upper bound. Early stopping.')
                break
        #---------------Critic更新-----------#
        c_losses = []
        for i in range(train_v_iters):
            critic_opt.zero_grad()
            c_loss = critic_loss(data)
            c_loss.backward()
            c_losses.append(c_loss.item())
            critic_opt.step()
        
        #---------------记录信息
        log['actor_loss'].append(np.mean(a_losses))
        log['critic_loss'].append(np.mean(c_losses))
        approx_rl, entropy = actor_info(data)
        log['approx_kl'].append(approx_rl)
        log['entropy'].append(entropy)

    #------开始交互和训练
    dirname = gen_dirname('ppo')
    o = env.reset()
    ep_t, ep_r = 0, 0
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}")
        ep_lengths = []
        ep_returns = []
        for t in tqdm(range(steps_per_epoch)):
            a, v, logp = ac.step(torch.as_tensor(o, dtype=torch.float32, device=device))
            next_o, r, done, _ = env.step(a)
            ep_t += 1
            ep_r += r

            buffer.add(o, a, r, v, logp)
            o = next_o # important!!!
            broken = t == steps_per_epoch-1
            truncated = ep_t == max_ep_len
            if done or broken or truncated:
                if done:
                    final_v = 0
                else:
                    final_v = ac.critic(torch.as_tensor(o, dtype=torch.float32, device=device))
                
                buffer.finish_episode(final_v)
                ep_lengths.append(ep_t)
                ep_returns.append(ep_r)
                o = env.reset()
                ep_t, ep_r = 0, 0
        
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
    ppo(lambda: gym.make('Swimmer-v3'), ac_kwargs=dict(), seed=0)