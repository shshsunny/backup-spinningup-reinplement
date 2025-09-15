from copy import deepcopy
import numpy as np
import itertools
import torch
from torch.optim import Adam
import gym
from gym.spaces import Box, Discrete
import time
import spinup.algos.pytorch.ddpg.core as core
from spinup.utils.logx import EpochLogger

from utils import ReplayBuffer, gen_dirname, save_log, save_model, plot_log_data, device
from models import MLPDeterministicActorCritic



def td3(env_fn, actor_critic=MLPDeterministicActorCritic, ac_kwargs=dict(), seed=0, 
         steps_per_epoch=4000, epochs=100, replay_size=int(1e6), gamma=0.99, 
         polyak=0.995, pi_lr=1e-3, q_lr=1e-3, batch_size=100, start_steps=10000, 
         update_after=1000, update_every=50, act_noise=0.1, 
         target_noise=0.2, noise_clip=0.5, policy_delay=2,
         num_test_episodes=10, 
         max_ep_len=1000, save_freq=1):
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    env, env_test = env_fn(), env_fn()
    o_space = env.observation_space
    a_space = env.action_space # 默认要求连续
    obs_dim = o_space.n if isinstance(o_space, Discrete) else o_space.shape[0]
    assert isinstance(a_space, Box)
    act_dim = a_space.shape[0]
    act_limit = a_space.high[0]

    ac = actor_critic(obs_dim, act_dim, act_limit, has_double_q=True, **ac_kwargs)
    ac_targ = deepcopy(ac)

    for p in ac_targ.parameters():
        p.requires_grad = False
    
    critic_params = itertools.chain(ac.critic1.parameters(), ac.critic2.parameters())
    
    actor_opt = Adam(ac.actor.parameters(), pi_lr)
    critic_opt = Adam(critic_params, q_lr)

    buffer = ReplayBuffer(replay_size, obs_dim, act_dim)

    def critic_loss(data):
        o, a, r, o2, d = data['o'], data['a'], data['r'], data['o2'], data['d']
        with torch.no_grad():
            a_targ = ac_targ.actor(o2)
            epsilon = target_noise * torch.randn_like(a_targ)
            noisy_a_targ = torch.clamp(
                a_targ + torch.clamp(epsilon, -noise_clip, noise_clip),
                -act_limit, act_limit)
            q1_targ = ac_targ.critic1(o2, noisy_a_targ)
            q2_targ = ac_targ.critic2(o2, noisy_a_targ)
            q_targ = torch.min(q1_targ, q2_targ)
            y = r + gamma * (1-d) * q_targ
        
        q1 = ac.critic1(o, a)
        q2 = ac.critic2(o, a)
        q1_loss = ((q1 - y) ** 2).mean()
        q2_loss = ((q2 - y) ** 2).mean()
        loss = q1_loss + q2_loss
        q_val = ((q1.detach().mean()+q2.detach().mean())/2).cpu().numpy().item() # 原先错写成loss了！
        return loss, q_val
    
    def actor_loss(data):
        o = data['o']
        # 注意：ac.critic的参数要先冻结
        # 如果不冻结会在backwards时也为ac.critic计算梯度
        # 虽然optimizer不会更新critic参数，但浪费算力
        loss = -(ac.critic1(o, ac.actor(o))).mean() # 注意正向目标转为损失加负号！
        return loss
    

    def update(timer): # 单个梯度步更新
        data = buffer.sample_batch(batch_size)

        critic_opt.zero_grad()
        c_loss, q_val = critic_loss(data)
        c_loss.backward()
        critic_opt.step()

        if timer % policy_delay == 0:

            for p in critic_params:
                p.requires_grad = False
            actor_opt.zero_grad()
            a_loss = actor_loss(data)
            a_loss.backward()
            actor_opt.step()
            for p in critic_params:
                p.requires_grad = True
        
            with torch.no_grad():
                for p, p_targ in zip(ac.parameters(), ac_targ.parameters()):
                    # 就地更新，提升内存和计算效率
                    p_targ.data.mul_(polyak)
                    p_targ.data.add_((1-polyak) * p.data)
        
        return q_val

    

    # main loop

    def select_action(o, epsilon): # single obs only
        o = torch.as_tensor(o, dtype=torch.float32, device=device)
        if epsilon > 0:
            # np.random.randn
            return np.clip(ac.act(o) + epsilon * np.random.normal(size=act_dim), -act_limit, act_limit)
        else:
            return ac.act(o)
    
    def test_one_episode():
        o = env_test.reset() # 使用专门的测试环境，避免与训练环境相互干扰
        ep_len = ep_ret = 0
        for t in range(max_ep_len):
            a = select_action(o, 0)
            o2, r, d, _ = env_test.step(a)
            ep_len += 1
            ep_ret += r
            o = o2
            if d:
                break
        return ep_len, ep_ret
    
    total_steps = epochs * steps_per_epoch  
    o = env.reset()
    ep_len = 0

    dirname = gen_dirname('td3')
    log = dict(
        test_ep_len = [],
        test_ep_ret = [],
        train_q_val = []
        #approx_kl = [], # 确定性策略无法计算KL散度和熵
        #entropy = []

    )

    train_q_vals = []
    epoch = 0
    update_timer = 0
    for t in range(total_steps):
        if t+1 > start_steps:
            a = select_action(o, act_noise)
        else:
            a = a_space.sample()
        o2, r, d, _ = env.step(a)
        ep_len += 1
        truncated = ep_len == max_ep_len
        d = False if truncated else d # 合理地认为episode还没有结束，可以通过TD target的bootstrap获得更多更新
        buffer.add(o, a, r, o2, d)
        o = o2
        if truncated or d:
            o = env.reset()
            ep_len = 0
        
        if t+1 >= update_after and (t+1) % update_every == 0: 
            # update_after: 保证有足够样本才开始梯度更新
            # update_every: 每多少环境步之后执行梯度步
            for _ in range(update_every):
                update_timer += 1
                q_val = update(update_timer)
                train_q_vals.append(q_val)

        if (t+1) % 1000 == 0:
            print("Steps ellapsed: %d" % (t+1))

        if (t+1) % steps_per_epoch == 0: # testing and evaluating each epoch
            test_ep_lens = []
            test_ep_rets = []
            for ep in range(num_test_episodes):
                test_ep_len, test_ep_ret = test_one_episode()
                test_ep_lens.append(test_ep_len)
                test_ep_rets.append(test_ep_ret)
            test_ep_len = np.mean(test_ep_lens)
            test_ep_ret = np.mean(test_ep_rets)
            train_q_val = np.mean(train_q_vals)
            log['test_ep_len'].append(test_ep_len)
            log['test_ep_ret'].append(test_ep_ret)
            log['train_q_val'].append(train_q_val) # 本epochs所有training step的q值平均
            train_q_vals = []
            epoch += 1
            if epoch % save_freq == 0 or epoch == epochs:
                save_log(log, dirname + '/' + 'log_epoch=%d.pkl'%epoch)
                save_model(ac, dirname + '/' + 'ac_epoch=%d.pth'%epoch)
            
            print("Epoch %d: test_ep_len=%.3f, test_ep_ret=%.3f, train_q_val=%.3f" % (epoch, test_ep_len, test_ep_ret, train_q_val))
    
    plot_log_data(log)

if __name__ == '__main__':
    hidden_sizes = (256, 256)
    td3(lambda: gym.make('Hopper-v3'), seed=0, epochs=50, ac_kwargs=dict(
        actor_hidden_sizes=hidden_sizes, 
        critic_hidden_sizes=hidden_sizes
        ))






