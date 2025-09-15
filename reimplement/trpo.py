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


def trpo(env_constructor, ac_constructor=MLPActorCritic, ac_kwargs=dict(), seed=0, 
        steps_per_epoch=4000, epochs=50, gamm=0.99, lamb=0.97, delta=0.01, #actor_lr=3e-4,
        critic_lr=1e-3, train_v_iters=80, damping_coeff=0.1, cg_iters=10, backtrack_iters=10, 
        backtrack_coeff=0.8, max_ep_len=1000, save_freq=10):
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

    def actor_loss(data):
        obs, act, adv = data['obs'], data['act'], data['adv']
        ep_num = data['ep_num']
        pi, logp = ac.actor(obs, act) # logp带计算图
        loss = -(logp*adv).sum() / ep_num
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
    
    def _flatten(tensors):
        return [tensor.view(-1) for tensor in tensors]
    
    def _concat(tensors):
        return torch.cat(tensors)
    
    def flatten_vec(tensors):
        return _concat(_flatten(tensors))
    
    def flatten_param(model):
        return flatten_vec(model.parameters())
    
    def flatten_grad(model):
        return flatten_vec([param.grad for param in model.parameters()])
    
    def assign_param(model, flat_vec):
        idx = 0
        for param in model.parameters():
            numel = param.numel()
            param_data = flat_vec[idx:idx+numel].view(param.size())
            param.data = param_data
            idx += numel

    def cg_solve(Ax, b):
        x = torch.zeros_like(b, dtype=torch.float32)
        r = b - Ax(x)
        p = r.clone()
        for it in range(cg_iters):
            Ap = Ax(p)
            alpha = torch.dot(r, r) / (torch.dot(p, Ap)+EPS)
            x = x + alpha * p
            rnew = r - alpha * Ap
            beta = torch.dot(rnew, rnew) / (torch.dot(r, r) + EPS)
            p = rnew + beta * p
            r = rnew
        return x.detach()
    
    def mean_kl_divergence(pi, old_pi): # 估计平均KL散度
        # pi, old_pi是批量分布，要求平均
        return ac.actor.mean_kl_divergence(pi, old_pi) # 根据categorical/gaussian分别计算

    def _Hx(x, data, old_pi):
        # 用到当前策略（ac.actor）、当前策略分布（有计算图）、旧策略分布（detached）
        # 每次都要重新算pi，以免导致不同次计算的计算图混杂！
        obs, act = data['obs'], data['act']
        pi, _ = ac.actor(obs, act) # 算出当前策略分布（当前参数作为自变量）
        kl = mean_kl_divergence(pi, old_pi)
        # print(kl.shape)
        # 保持计算图以便求二阶导
        grad_kl = autograd.grad(kl, ac.actor.parameters(), create_graph=True) 
        flat_grad_kl = flatten_vec(grad_kl)
        product = torch.dot(flat_grad_kl, x)
        
        hx = autograd.grad(product, ac.actor.parameters())

        flat_hx = flatten_vec(hx) # 没有计算图，因为create_graph=False
        flat_hx += damping_coeff * x
        return flat_hx
    
    def backtrack_theta(old_theta, bt_i, g, x):
        return old_theta + backtrack_coeff ** bt_i * torch.sqrt(2*delta / (torch.dot(g, x)+EPS)) * x

    def update():
        data = buffer.get() # {o, a, v, rtg, adv, logp, ep_num}

        #---------------Actor更新-------------#
        # 计算策略梯度g
        a_loss, _, _ = actor_loss(data)
        g = flatten_vec(autograd.grad(-a_loss, ac.actor.parameters())).detach()
        ## 注意：
        ## 1. a_loss要取反，因为它本身是正向目标函数取反得到的
        ## 2. actor_loss返回的第二项是pi，但是不能要，因为它与a_loss属于同一张计算图，
        ##    a_loss已用于梯度计算，让pi参与其他运算会造成不良影响！
        print(g)

        # 为Hx函数做准备，计算x=H^{-1}g
        obs, act = data['obs'], data['act']
        with torch.no_grad(): # 算出旧策略分布（不带计算图，所以只算一次）
            old_pi, _  = ac.actor(obs, act)
        Hx = lambda x: _Hx(x, data, old_pi)
        x = cg_solve(Hx, g) # 解出H^{-1}g

        # 回溯
        old_theta = flatten_param(ac.actor).detach().clone()
        for i in range(backtrack_iters):
            theta_i = backtrack_theta(old_theta, i, g, x)
            assign_param(ac.actor, theta_i) # ！参数赋新值
            with torch.no_grad():
                a_loss_i, pi_i, _ = actor_loss(data) # 新loss，新策略
            kl_i = mean_kl_divergence(pi_i, old_pi)
            print(a_loss_i, a_loss, kl_i, delta)
            if a_loss_i <= a_loss and kl_i <= delta:
                print('Accepting backtrack iter %d' % i)
                a_loss = a_loss_i # 改成更新后的loss
                break

            if i == backtrack_iters-1:
                print('Backtrack failed. Keeping old params.')
                assign_param(ac.actor, old_theta)
        
        #---------------Critic更新-----------#
        for i in range(train_v_iters):
            critic_opt.zero_grad()
            c_loss = critic_loss(data)
            c_loss.backward()
            critic_opt.step()
        
        #---------------记录信息
        log['actor_loss'].append(a_loss.item())
        log['critic_loss'].append(c_loss.item())
        approx_rl, entropy = actor_info(data)
        log['approx_kl'].append(approx_rl)
        log['entropy'].append(entropy)

    #------开始交互和训练
    dirname = gen_dirname('trpo')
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
    trpo(lambda: gym.make('Swimmer-v3'), ac_kwargs=dict(), seed=666)