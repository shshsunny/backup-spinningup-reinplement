import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from torch.distributions import Categorical, Normal

import numpy as np

import os
from datetime import datetime
import pickle
import matplotlib.pyplot as plt


def discount_cumsum(seq, dsc):
    for i in range(len(seq)-2, -1, -1):
        seq[i] += dsc * seq[i+1]
    return seq

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def gen_dirname(algo):
    now = datetime.now()
    name = '/home/shshsunny/spinup_train/' + algo + '_' + now.strftime('%Y%m%d-%H%M%S')
    os.makedirs(name, exist_ok=True)
    return name

def save_model(model, save_path):
    torch.save(model.state_dict(), save_path)

def save_log(log, save_path):
    with open(save_path, 'wb') as f:
        pickle.dump(log, f)







def plot_log_data(log):
    # 加载 pickle 文件
    """try:
        with open(pickle_file_path, 'rb') as f:
            log = pickle.load(f)
    except FileNotFoundError:
        print(f"错误: 文件 {pickle_file_path} 未找到。")
        return
    except Exception as e:
        print(f"错误: 加载文件时发生未知错误: {e}")
        return"""

    # 获取 epoch 数量
    epochs = len(list(log.values())[0])

    # 创建子图
    num_plots = len(log)
    fig, axes = plt.subplots(num_plots, 1, figsize=(10, 5 * num_plots))

    # 绘制每个指标的图线
    for i, (key, values) in enumerate(log.items()):
        axes[i].plot(range(epochs), values)
        axes[i].set_title(f'{key} throughout epochs')
        axes[i].set_xlabel('Epoch')
        axes[i].set_ylabel(key)

    # 调整布局
    plt.tight_layout()

    # 显示图形
    plt.show()

"""
if __name__ == '__main__':
    with open("/home/shshsunny/research-sync/spinning-up/~/spinup_train/vpg_20250318-115807/epoch_50_log.pkl", "rb") as f:
        log = pickle.load(f)
        keys = ['avg_ep_length', 
        'avg_ep_return',
        'approx_kl',
        'entropy']

        plot_log_data({k: v for k, v in log.items() if k in keys})


"""

class GAEBuffer:
    def __init__(self, capacity, obs_dim, act_dim, gamm, lamb):
        # 按顺序逐个存储episode：每步有o, a, r, V，为适应VPG算法，episode结束时自动计算reward-to-go(ret)和GAE advantage
        self.obs_buf = np.zeros((capacity, obs_dim), dtype=np.float)
        self.act_buf = np.zeros((capacity, act_dim), dtype=np.float)
        self.rew_buf = np.zeros(capacity, dtype=np.float)
        self.val_buf = np.zeros(capacity, dtype=np.float)
        self.ret_buf = np.zeros(capacity, dtype=np.float)
        self.adv_buf = np.zeros(capacity, dtype=np.float)
        self.logp_buf = np.zeros(capacity, dtype=np.float) 
        self.gamm = gamm
        self.lamb = lamb
        self.capacity = capacity
        self.ep_start = 0
        self.tail = 0
        self.ep_num = 0 # episodes that have been put into the buffer

    def add(self, obs, act, rew, val, logp):
        assert self.tail < self.capacity 
        self.obs_buf[self.tail] = obs
        self.act_buf[self.tail] = act
        self.rew_buf[self.tail] = rew
        self.val_buf[self.tail] = val
        self.logp_buf[self.tail] = logp
        self.tail += 1
    
    def finish_episode(self, final_val):
        vals = np.append(self.val_buf[self.ep_start:self.tail], [final_val])
        rews = self.rew_buf[self.ep_start:self.tail]
        deltas = rews + self.gamm * vals[1:] - vals[:-1]
        self.adv_buf[self.ep_start:self.tail] = discount_cumsum(deltas, self.gamm * self.lamb)
        self.ret_buf[self.ep_start:self.tail] = discount_cumsum(rews, self.gamm)
        self.ep_start = self.tail
        self.ep_num += 1

    def get(self):
        assert self.tail == self.capacity
        self.ep_start = self.tail = 0
        self.adv_buf = (self.adv_buf - np.mean(self.adv_buf)) / np.std(self.adv_buf) # advantage normalization
        return {'obs': torch.tensor(self.obs_buf, dtype=torch.float32, device=device), 
                'act': torch.tensor(self.act_buf, dtype=torch.float32, device=device),
                'val': torch.tensor(self.val_buf, dtype=torch.float32, device=device),
                'ret': torch.tensor(self.ret_buf, dtype=torch.float32, device=device),
                'adv': torch.tensor(self.adv_buf, dtype=torch.float32, device=device),
                'logp': torch.tensor(self.logp_buf, dtype=torch.float32, device=device),
                'ep_num': self.ep_num}


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim):
        self.o_buf = np.zeros((capacity, obs_dim), dtype=np.float)
        self.a_buf = np.zeros((capacity, act_dim), dtype=np.float)
        self.r_buf = np.zeros(capacity, dtype=np.float)
        self.o2_buf = np.zeros((capacity, obs_dim), dtype=np.float)
        self.d_buf = np.zeros(capacity, dtype=np.float)

        self.ptr = 0
        self.size = 0
        self.max_size = capacity
    def add(self, o, a, r, o2, d):
        self.o_buf[self.ptr] = o
        self.a_buf[self.ptr] = a
        self.r_buf[self.ptr] = r
        self.o2_buf[self.ptr] = o2
        self.d_buf[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size+1, self.max_size)

    def sample_batch(self, batch_size=32):
        idx = np.random.randint(0, self.size, size=batch_size)
        batch = dict(o=self.o_buf[idx],
                     a=self.a_buf[idx],
                     r=self.r_buf[idx],
                     o2=self.o2_buf[idx],
                     d=self.d_buf[idx])
        
        return {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in batch.items()}