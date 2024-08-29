"""
State-Value Function

Modified from  code Written by Patrick Coady (pat-coady.github.io)
added option for value function clipping

"""

import torch
import torch.nn as nn
import torch.nn.functional as F 
import numpy as np
from sklearn.utils import shuffle


class ValueFunction(object):
    """ NN-based state-value function """
    def __init__(self, obs_dim, epochs=20, clip_range=0.2, network_scale=10, lr=None, use_rnn=False, device='cpu'):
        """
        Args:
            obs_dim:        number of dimensions in observation vector (int)
            network_scale:  NN input layer is of dim <input_network_scale> * obs_dim
            epochs:         number of epochs per update
            clip_range:      for limiting value function updates
 
        """
        self.clip_range = clip_range
        self.network_scale = network_scale
        self.exp_var_stat = None
        self.epochs = epochs
        self.replay_buffer_x = None
        self.replay_buffer_y = None
        self.obs_dim = obs_dim
        self.vf_net = VF_net(obs_dim, network_scale, use_rnn, device)
        self.is_recurrent = use_rnn
        self.optimizer = torch.optim.Adam(self.vf_net.parameters(), self.vf_net.lr)  
        print('Value Function: clip_range = ', self.clip_range, ' network_scale = ', self.network_scale)
 
    def fit(self, x, y, logger, bc_update=False):
        print('FIT: ', np.max(np.abs(y)), np.max(np.abs(x)), np.mean(np.abs(y)), np.mean(np.abs(x)))
        print("where observes max: ", np.unravel_index(np.argmax(np.abs(x)), x.shape))
        """ Fit model to current data batch + previous data batch

        Args:
            x: features
            y: target
            logger: logger to save training loss and % explained variance
        """
        len_x = x.shape[0]
        num_batches = max(x.shape[0] // 256, 1)
        batch_size = x.shape[0] // num_batches
        y_hat, _ = self.vf_net.predict(x)  # check explained variance prior to update
        old_exp_var = 1 - np.var(y - y_hat)/np.var(y)
        # if self.replay_buffer_x is None:
        #     x_train, y_train = x, y
        # else:
        #     x_train = np.concatenate([x, self.replay_buffer_x])
        #     y_train = np.concatenate([y, self.replay_buffer_y])
        # self.replay_buffer_x = x
        # self.replay_buffer_y = y
        # old_vpred, _ = self.vf_net.predict(x_train)
        old_vpred, _ = self.vf_net.predict(x)
        for e in range(self.epochs):
            if self.is_recurrent:
                hidden_state = self.vf_net.init_hidden()
                hidden_state.detach_()
            else:
                hidden_state = None
            # x_train, y_train, old_vpred = shuffle(x_train, y_train, old_vpred)
            for j in range(num_batches):
                self.optimizer.zero_grad()
                start = j * batch_size
                end = min((j + 1) * batch_size, len_x)
                if hidden_state is not None:
                    hidden_state.detach_()
                vpred, hidden_state = self.vf_net.forward(x[start:end, :], hidden_state)
                loss = self.get_loss(vpred, torch.from_numpy(old_vpred[start:end]).float().to(self.vf_net.device),
                                     torch.from_numpy(y[start:end]).float().to(self.vf_net.device))
                # vpred, hidden_state = self.vf_net.forward(x_train[start:end, :], hidden_state)
                # loss = self.get_loss(vpred, torch.from_numpy(old_vpred[start:end]).float().to(self.vf_net.device),
                #                      torch.from_numpy(y_train[start:end]).float().to(self.vf_net.device))
                loss.backward()
                self.optimizer.step()
        y_hat, _ = self.predict(x)
        ev_loss = np.mean(np.square(y_hat - y))         # explained variance after update
        exp_var = 1 - np.var(y - y_hat) / np.var(y)  # diagnose over-fitting of val func
        self.exp_var_stat = exp_var
        if not bc_update:
            logger.log({'ValFuncLoss': ev_loss,
                        'ExplainedVarNew': exp_var,
                        'ExplainedVarOld': old_exp_var})

    def get_loss(self, pred, old_pred, targ):
        if self.clip_range is not None:
            vpred_clipped = old_pred + torch.clamp(pred - old_pred, -self.clip_range, self.clip_range)
            loss1 = (pred - targ).square()
            loss2 = (vpred_clipped - targ).square()
            # error1 = pred - targ
            # loss1 = torch.mul(error1, error1)
            # error2 = vpred_clipped - targ
            # loss2 = torch.mul(error2, error2)
            loss = 0.5 * torch.mean(torch.max(loss1, loss2))
        else:
            error = pred - targ
            loss = torch.mean(error, error)
        return loss

    def predict(self, x, hidden=None):
        return self.vf_net.predict(x, hidden)

    def init_hidden(self, batch_size=1):
        return self.vf_net.init_hidden(batch_size)


def weights_init(m):
    if isinstance(m, nn.Linear):
        print('layer, size ', m, m.weight.data.size()[1])
        torch.nn.init.normal_(m.weight.data, std=1/np.sqrt(m.weight.data.size()[1]))
        print('got it')


class VF_net(nn.Module):
    def __init__(self, obs_dim, network_scale, use_rnn=False, device=torch.device('cpu')):
        super(VF_net, self).__init__()
        hid1_size = obs_dim * network_scale  # 10 chosen empirically on 'Hopper-v1'
        hid3_size = 5  
        hid2_size = int(np.sqrt(hid1_size * hid3_size))
        self.is_recurrent = use_rnn
        self.lr = 1e-2 / np.sqrt(hid2_size)
        self.fc1 = nn.Linear(obs_dim, hid1_size)

        if use_rnn:
            self.rnn = nn.GRU(input_size=hid1_size, hidden_size=hid2_size, num_layers=1)
            for name, param in self.rnn.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)
        else:
            self.fc2 = nn.Linear(hid1_size, hid2_size)

        self.fc3 = nn.Linear(hid2_size, hid3_size)
        self.fc4 = nn.Linear(hid3_size, 1)
        self.apply(weights_init)
        self.device = device
        self.to(device)

    def forward(self, x, hidden=None):
        x = torch.from_numpy(x).float().to(self.device)
        if hidden is not None:
            hidden = hidden.to(self.device)
        x = torch.tanh(self.fc1(x))
        if self.is_recurrent:
            x, hidden = self.rnn(x.view(x.size(0), 1,  -1), hidden)
            x = x.view(x.size(0), -1)
        else:
            x = torch.tanh(self.fc2(x))

        x = torch.tanh(self.fc3(x))
        x = self.fc4(x)
        return torch.squeeze(x), hidden

    def predict(self, x, hidden=None, grad=False):
        if grad:
            y, hidden = self.forward(x, hidden)
        else:
            with torch.no_grad():
                y, hidden = self.forward(x, hidden)
                y = y.cpu().detach().numpy()
        return y, hidden

    def init_hidden(self, batch_size=1):
        if self.is_recurrent:
            return torch.zeros(1, batch_size, self.rnn.hidden_size).to(self.device)
        else:
            return None
