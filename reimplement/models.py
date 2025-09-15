import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.distributions import Categorical, Normal

import numpy as np

from utils import device

def makeMLP(sizes, hidden_act_fn, output_act_fn=nn.Identity):
    layers = []
    for i in range(len(sizes)-1):
        layers.append(nn.Linear(sizes[i], sizes[i+1]))
        layers.append(hidden_act_fn() if i < len(sizes)-2 else output_act_fn())
    return nn.Sequential(*layers)

EPS = 10e-8

class StochasticActor(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, obs, act=None):
        pi = self._distribution(obs)
        logp_a = None
        if act is not None:
            logp_a = self._log_prob(pi, act)
        return pi, logp_a
    
    def _distribution(self, obs):
        raise NotImplementedError
    
    def _log_prob(self, pi, act):
        raise NotImplementedError

class MLPDiscreteActor(StochasticActor):
    def __init__(self, obs_dim, act_dim, hidden_sizes = (64, 64), act_fn=nn.ReLU):
        # 离散动作：act_dim为动作总数
        super().__init__()
        sizes = [obs_dim, *hidden_sizes, act_dim]
        self.pnet = makeMLP(sizes,  act_fn)
    
    def _distribution(self, obs):
        # 可接受一批obs：(batch_size, obs_dim)
        logits = self.pnet(obs)
        dist = Categorical(logits=logits)
        return dist
    
    def _log_prob(self, pi, act):
        return pi.log_prob(act)
        """act = dist.sample() #(batch_size, )
        logp_a = dist.log_prob(act)
        return act, dist, logp_a"""
    """
    def act(self, obs):
        return self.step(obs)[0]
    """

    @staticmethod
    def mean_kl_divergence(pi, old_pi):
        logp0 = old_pi.logits.log_softmax(dim=-1)
        logp1 = pi.logits.log_softmax(dim=-1)

        all_kls = torch.sum(torch.exp(logp1) * (logp1 - logp0), dim=1)
        return torch.mean(all_kls)
    
class MLPGaussianActor(StochasticActor):
    def __init__(self, obs_dim, act_dim, hidden_sizes = (64, 64), act_fn=nn.ReLU):
        # 连续动作：act_dim为动作向量维数
        super().__init__()
        sizes = [obs_dim, *hidden_sizes, act_dim]
        self.munet = makeMLP(sizes, act_fn)
        log_std = torch.full((act_dim,), -0.5)
        self.log_std = Parameter(log_std)
    
    def _distribution(self, obs):
        mu = self.munet(obs) # 可以是(batch_size, act_dim)
        std = torch.exp(self.log_std) # (act_dim),会广播
        dist = Normal(mu, std)
        return dist
        """act = dist.sample()
        logp_a = dist.log_prob(act).sum(axis=-1)
        return act, dist, logp_a"""
    
    def _log_prob(self, pi, act):
        return pi.log_prob(act).sum(axis=-1)
    
    @staticmethod
    def mean_kl_divergence(pi, old_pi):
        mu0 = old_pi.loc
        log_std0 = torch.log(old_pi.scale)
        mu1 = pi.loc
        log_std1 = torch.log(pi.scale)

        var0 = torch.exp(2 * log_std0)
        var1 = torch.exp(2 * log_std1)
        pre_sum = 0.5 * (((mu1 - mu0) ** 2 + var0) / (var1 + EPS) - 1) + log_std1 - log_std0
        all_kls = torch.sum(pre_sum, dim=1) # 利用各分量独立的特性，各分量的KL散度之和为整个动作向量分布的KL散度之和
        return torch.mean(all_kls)

class MLPDeterministicActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit, hidden_sizes = (64, 64), act_fn=nn.ReLU):
        super().__init__()
        sizes = [obs_dim, *hidden_sizes, act_dim]
        self.pi = makeMLP(sizes, act_fn, output_act_fn=nn.Tanh)
        self.act_limit = act_limit

    def forward(self, obs):
        return self.act_limit * self.pi(obs)


LOGSTD_MIN = -20
LOGSTD_MAX = 2
class MLPSquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit, hidden_sizes = (64, 64), act_fn=nn.ReLU):
        super().__init__()
        # 注意：net的输出层也是整个网络的隐藏层，仍然要应用act_fn！
        self.net = makeMLP([obs_dim, *hidden_sizes], act_fn, act_fn)
        self.mu_net = nn.Linear(hidden_sizes[-1], act_dim)
        self.logstd_net = nn.Linear(hidden_sizes[-1], act_dim)
        self.act_limit = act_limit
    
    def forward(self, obs, deterministic=False, with_logp=True):
        hidden = self.net(obs)
        mu = self.mu_net(hidden)
        logstd = torch.clamp(self.logstd_net(hidden), LOGSTD_MIN, LOGSTD_MAX)
        std = torch.exp(logstd)
        dist = Normal(mu, std)
        if deterministic:
            act = mu
        else:
            act = dist.rsample()
        if with_logp:
            logp = dist.log_prob(act).sum(axis=-1) # 连续动作向量各分量对数概率要相加
            # 一个细节错误：误把下式的-=写成+=！推导过程参考SAC论文附录。
            logp -= 2 * (np.log(2) - act - F.softplus(-2 * act)).sum(axis=-1) 
            # 上式为SAC论文附录C第21式的等价形式。
            # 数值稳定性更好，因为
        else:
            logp = None
        
        squashed_act = torch.tanh(act) * self.act_limit
        return squashed_act, logp

class MLPCritic(nn.Module): # used as approximator for V(s)
    def __init__(self, obs_dim, hidden_sizes = (64, 64), act_fn=nn.Tanh):
        super().__init__()
        sizes = [obs_dim, *hidden_sizes, 1]
        self.vnet = makeMLP(sizes, act_fn)
    
    def forward(self, obs):
        return self.vnet(obs).squeeze() # (batch_size, 1) -> (batch_size, )

class MLPContinuousCritic(nn.Module): # used as approximator for Q(s, a) where a is continuous
    def __init__(self, obs_dim, act_dim, hidden_sizes = (64, 64), act_fn=nn.Tanh):
        super().__init__()
        sizes = [obs_dim + act_dim, *hidden_sizes, 1]
        self.qnet = makeMLP(sizes, act_fn)
    
    def forward(self, obs, act):
        qval = self.qnet(torch.cat((obs, act), dim=-1)).squeeze()
        return qval

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
    
    def step(self, obs):
        raise NotImplementedError
    
    def act(self, obs):
        raise NotImplementedError
    
    


class MLPActorCritic(ActorCritic):
    # Discrete / Gaussian ActorCritic
    def __init__(self, obs_dim, act_dim, actor_hidden_sizes = (64, 64), critic_hidden_sizes=(64, 64), act_fn=nn.Tanh, discrete_action=True):
        super().__init__()
        if discrete_action:
            self.actor = MLPDiscreteActor(obs_dim, act_dim, actor_hidden_sizes, act_fn).to(device)
        else:
            self.actor = MLPGaussianActor(obs_dim, act_dim, actor_hidden_sizes, act_fn).to(device)
        self.critic = MLPCritic(obs_dim, critic_hidden_sizes, act_fn).to(device)
        
    def step(self, obs): 
        # 面向env的接口，不用于梯度计算
        # 进行梯度计算应专门调用actor或critic！
        # 可接受一批obs
        with torch.no_grad():
            pi = self.actor._distribution(obs)
            act = pi.sample()
            logp_a = self.actor._log_prob(pi, act)
            val = self.critic(obs) # 用于计算GAE等
        return act.cpu().numpy(), val.cpu().numpy(), logp_a.cpu().numpy()
    
    def act(self, obs):
        return self.step(obs)[0]
    
    def state_dict(self):
        return {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict()
        }
    
    def load_state_dict(self, state_dict, strict = True):
        self.actor.load_state_dict(state_dict['actor'], strict)
        self.critic.load_state_dict(state_dict['critic'], strict)
    
class MLPDeterministicActorCritic(ActorCritic):
    def __init__(self, obs_dim, act_dim, act_limit, actor_hidden_sizes = (64, 64), critic_hidden_sizes=(64, 64), act_fn=nn.Tanh, has_double_q=False):
        super().__init__()
        self.actor = MLPDeterministicActor(obs_dim, act_dim, act_limit, actor_hidden_sizes, act_fn).to(device)
        self.has_double_q = has_double_q
        if has_double_q:
            self.critic1 = MLPContinuousCritic(obs_dim, act_dim, critic_hidden_sizes, act_fn).to(device)
            self.critic2 = MLPContinuousCritic(obs_dim, act_dim, critic_hidden_sizes, act_fn).to(device)
        else:
            self.critic = MLPContinuousCritic(obs_dim, act_dim, critic_hidden_sizes, act_fn).to(device)

    def act(self, obs):
        # 面向env的接口，不用于梯度计算
        # 损失计算不涉及采样时的动作价值、概率信息，只需返回动作本身
        with torch.no_grad():
            a = self.actor(obs).cpu().numpy()
        return a
    
    def state_dict(self):
        return {
            'actor': self.actor.state_dict(),
            'critic': [self.critic1.state_dict(), self.critic2.state_dict()] if self.has_double_q else self.critic.state_dict()
        }
    
    def load_state_dict(self, state_dict, strict = True):
        self.actor.load_state_dict(state_dict['actor'], strict)
        if self.has_double_q:
            self.critic1.load_state_dict(state_dict['critic'][0], strict)
            self.critic2.load_state_dict(state_dict['critic'][1], strict)
        else:
            self.critic.load_state_dict(state_dict['critic'], strict)


class MLPSoftActorCritic(ActorCritic):
    def __init__(self, obs_dim, act_dim, act_limit, actor_hidden_sizes = (64, 64), critic_hidden_sizes=(64, 64), act_fn=nn.Tanh):
        super().__init__()
        self.actor = MLPSquashedGaussianActor(obs_dim, act_dim, act_limit, actor_hidden_sizes, act_fn).to(device)
        self.critic1 = MLPContinuousCritic(obs_dim, act_dim, critic_hidden_sizes, act_fn).to(device)
        self.critic2 = MLPContinuousCritic(obs_dim, act_dim, critic_hidden_sizes, act_fn).to(device)
    
    def act(self, obs, deterministic=False):
        with torch.no_grad():
            act, _ = self.actor(obs, deterministic, with_logp=False)
        return act.detach().cpu().numpy()
    
    def state_dict(self):
        return {
            'actor': self.actor.state_dict(),
            'critic': [self.critic1.state_dict(), self.critic2.state_dict()]
        }
    
    def load_state_dict(self, state_dict, strict = True):
        self.actor.load_state_dict(state_dict['actor'], strict)
        self.critic1.load_state_dict(state_dict['critic'][0], strict)
        self.critic2.load_state_dict(state_dict['critic'][1], strict)
    