import torch.nn as nn
from torch.autograd import Variable
import torch
import numpy as np
from pytorchBaselines.a2c_ppo_acktr.utils import init


class RNNBase(nn.Module):
    def __init__(self, config, edge):
        super(RNNBase, self).__init__()
        self.config = config

        if edge:
            self.gru = nn.GRU(config.SRNN.human_human_edge_embedding_size, config.SRNN.human_human_edge_rnn_size)
        else:
            self.gru = nn.GRU(config.SRNN.human_node_embedding_size*2, config.SRNN.human_node_rnn_size)

        for name, param in self.gru.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0)
            elif 'weight' in name:
                nn.init.orthogonal_(param)

    def _forward_gru(self, x, hxs, masks):
        if x.size(0) == hxs.size(0):
            seq_len, nenv, agent_num, _ = x.size()
            x = x.view(seq_len, nenv*agent_num, -1)
            hxs_times_masks = hxs * (masks.view(seq_len, nenv, 1, 1))
            hxs_times_masks = hxs_times_masks.view(seq_len, nenv*agent_num, -1)
            x, hxs = self.gru(x, hxs_times_masks)
            x = x.view(seq_len, nenv, agent_num, -1)
            hxs = hxs.view(seq_len, nenv, agent_num, -1)

        else:
            T, N, agent_num, _ = x.size()

            masks = masks.view(T, N)

            has_zeros = ((masks[1:] == 0.0) \
                            .any(dim=-1)
                            .nonzero()
                            .squeeze()
                            .cpu())

            if has_zeros.dim() == 0:
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).numpy().tolist()

            has_zeros = [0] + has_zeros + [T]

            outputs = []
            for i in range(len(has_zeros) - 1):
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]

                x_in = x[start_idx:end_idx]
                x_in = x_in.view(x_in.size(0), x_in.size(1)*x_in.size(2), x_in.size(3))
                hxs = hxs.view(hxs.size(0), N, agent_num, -1)
                hxs = hxs * (masks[start_idx].view(1, -1, 1, 1))
                hxs = hxs.view(hxs.size(0), hxs.size(1) * hxs.size(2), hxs.size(3))
                rnn_scores, hxs = self.gru(x_in, hxs)

                outputs.append(rnn_scores)

            x = torch.cat(outputs, dim=0)
            x = x.view(T, N, agent_num, -1)
            hxs = hxs.view(1, N, agent_num, -1)

        return x, hxs


class HumanNodeRNN(RNNBase):
    '''
    Class representing human Node RNNs in the st-graph
    '''
    def __init__(self, config):
        '''
        Initializer function
        params:
        args : Training arguments
        infer : Training or test time (True at test time)
        '''
        super(HumanNodeRNN, self).__init__(config, edge=False)

        self.config = config

        self.rnn_size = config.SRNN.human_node_rnn_size
        self.output_size = config.SRNN.human_node_output_size
        self.embedding_size = config.SRNN.human_node_embedding_size
        self.input_size = config.SRNN.human_node_input_size
        self.edge_rnn_size = config.SRNN.human_human_edge_rnn_size

        self.encoder_linear = nn.Linear(self.input_size, self.embedding_size)

        self.relu = nn.ReLU()


        self.edge_embed = nn.Linear(self.edge_rnn_size, self.embedding_size)

        self.edge_attention_embed = nn.Linear(self.edge_rnn_size*2, self.embedding_size)


        self.output_linear = nn.Linear(self.rnn_size, self.output_size)


    def forward(self, pos, h_temporal, h_spatial_other, h, masks):


        encoded_input = self.encoder_linear(pos)
        encoded_input = self.relu(encoded_input)

        h_edges = torch.cat((h_temporal, h_spatial_other), -1)
        h_edges_embedded = self.relu(self.edge_attention_embed(h_edges))
        concat_encoded = torch.cat((encoded_input, h_edges_embedded), -1)

        x, h_new = self._forward_gru(concat_encoded, h, masks)

        outputs = self.output_linear(x)

        return outputs, h_new


class HumanHumanEdgeRNN(RNNBase):
    '''
    Class representing the Human-Human Edge RNN in the s-t graph
    '''
    def __init__(self, config):
        '''
        Initializer function
        params:
        args : Training arguments
        infer : Training or test time (True at test time)
        '''
        super(HumanHumanEdgeRNN, self).__init__(config, edge=True)

        self.config = config

        self.rnn_size = config.SRNN.human_human_edge_rnn_size
        self.embedding_size = config.SRNN.human_human_edge_embedding_size
        self.input_size = config.SRNN.human_human_edge_input_size

        self.encoder_linear = nn.Linear(self.input_size, self.embedding_size)
        self.relu = nn.ReLU()


    def forward(self, inp, h, masks):
        '''
        Forward pass for the model
        params:
        inp : input edge features                # temporal_edges [1,2]   spatial [30,2]
        h : hidden state of the current edgeRNN  # hidden_temporal_start_end [1,256] from hidden_states_Edge_RNNs(t-1)
        c : cell state of the current edgeRNN
        '''
        encoded_input = self.encoder_linear(inp)
        encoded_input = self.relu(encoded_input)
        x, h_new = self._forward_gru(encoded_input, h, masks)

        return x, h_new


class EdgeAttention(nn.Module):
    '''
    Class representing the attention module
    '''
    def __init__(self, config):
        '''
        Initializer function
        params:
        args : Training arguments
        infer : Training or test time (True at test time)
        '''
        super(EdgeAttention, self).__init__()

        self.config = config

        self.human_human_edge_rnn_size = config.SRNN.human_human_edge_rnn_size
        self.human_node_rnn_size = config.SRNN.human_node_rnn_size
        self.attention_size = config.SRNN.attention_size

        self.temporal_edge_layer=nn.ModuleList()
        self.spatial_edge_layer=nn.ModuleList()

        self.temporal_edge_layer.append(nn.Linear(self.human_human_edge_rnn_size, self.attention_size))
        self.spatial_edge_layer.append(nn.Linear(self.human_human_edge_rnn_size, self.attention_size))

        self.agent_num = 1
        self.num_attention_head = 1

    def att_func(self, temporal_embed, spatial_embed, h_spatials, real_human_flag):
        seq_len, nenv, num_edges, h_size = h_spatials.size()

        attn = temporal_embed * spatial_embed

        attn = torch.sum(attn, dim=3)

        temperature = num_edges / np.sqrt(self.attention_size)
        attn = torch.mul(attn, temperature)

        attn = attn.view(seq_len, nenv, self.agent_num, self.human_num)

        attn = torch.nn.functional.softmax(attn, dim=-1)
        real_human_flag = real_human_flag.view(seq_len, nenv, self.agent_num, self.human_num)


        h_spatials = h_spatials.view(seq_len, nenv, self.agent_num, self.human_num, h_size)
        h_spatials = h_spatials.view(seq_len * nenv * self.agent_num, self.human_num, h_size).permute(0, 2,
                                                                                         1)

        attn = attn.view(seq_len * nenv * self.agent_num, self.human_num).unsqueeze(-1)

        weighted_value = torch.bmm(h_spatials, attn)

        weighted_value = weighted_value.squeeze(-1).view(seq_len, nenv, self.agent_num, h_size)

        return weighted_value, attn


    def forward(self, h_temporal, h_spatials, real_human_flag):
        '''
        Forward pass for the model
        params:
        h_temporal : Hidden state of the temporal edgeRNN     # [1, 256]
        h_spatials : Hidden states of all spatial edgeRNNs connected to the node.   # [30, 256]
        '''
        self.human_num = h_spatials.size()[2] // self.agent_num

        weighted_value_list, attn_list=[],[]
        for i in range(self.num_attention_head):
            temporal_embed = self.temporal_edge_layer[i](h_temporal)
            spatial_embed = self.spatial_edge_layer[i](h_spatials)

            try:
                temporal_embed = temporal_embed.repeat_interleave(self.human_num, dim=2)
            except RuntimeError:
                print('hello')
            weighted_value, attn = self.att_func(temporal_embed, spatial_embed, h_spatials, real_human_flag)
            weighted_value_list.append(weighted_value)
            attn_list.append(attn)

        if self.num_attention_head > 1:
            return self.final_attn_linear(torch.cat(weighted_value_list, dim=-1)), attn_list
        else:
            return weighted_value_list[0], attn_list[0]


class SRNN(nn.Module):
    """
    Class representing the SRNN model
    """
    def __init__(self, obs_space_dict, config, infer=False):

        super(SRNN, self).__init__()
        self.infer = infer
        self.is_recurrent = True
        self.config=config

        self.human_num = config.sim.human_num

        self.seq_length = config.ppo.num_steps
        self.nenv = config.training.num_processes
        self.nminibatch = config.ppo.num_mini_batch

        self.human_node_rnn_size = config.SRNN.human_node_rnn_size
        self.human_human_edge_rnn_size = config.SRNN.human_human_edge_rnn_size
        self.output_size = config.SRNN.human_node_output_size

        self.humanNodeRNN = HumanNodeRNN(config)
        self.humanhumanEdgeRNN_spatial = HumanHumanEdgeRNN(config)
        self.humanhumanEdgeRNN_temporal = HumanHumanEdgeRNN(config)

        self.attn = EdgeAttention(config)

        init_ = lambda m: init(m, nn.init.orthogonal_, lambda x: nn.init.
                               constant_(x, 0), np.sqrt(2))

        num_inputs = hidden_size = self.output_size

        self.actor = nn.Sequential(
            init_(nn.Linear(num_inputs, hidden_size)), nn.Tanh(),
            init_(nn.Linear(hidden_size, hidden_size)), nn.Tanh())

        self.critic = nn.Sequential(
            init_(nn.Linear(num_inputs, hidden_size)), nn.Tanh(),
            init_(nn.Linear(hidden_size, hidden_size)), nn.Tanh())


        self.critic_linear = init_(nn.Linear(hidden_size, 1))

        self.robot_linear = init_(nn.Linear(7, 3))
        self.human_node_final_linear=init_(nn.Linear(self.output_size,2))


        self.num_edges = 21
        self.temporal_edges = [0]
        self.spatial_edges = np.arange(1, 21)
        print('SRNN의 __init__')


    def forward(self, inputs, rnn_hxs, masks, infer=False):

        if infer:
            seq_length = 1
            nenv = self.nenv

        else:
            seq_length = self.seq_length
            nenv = self.nenv // self.nminibatch


        robot_node = reshapeT(inputs['robot_node'], seq_length, nenv)
        temporal_edges = reshapeT(inputs['temporal_edges'], seq_length, nenv)
        spatial_edges = reshapeT(inputs['spatial_edges'][:,:,0:2], seq_length, nenv)

        hidden_states_node_RNNs = reshapeT(rnn_hxs['human_node_rnn'], 1, nenv)
        hidden_states_edge_RNNs = reshapeT(rnn_hxs['human_human_edge_rnn'], 1, nenv)
        masks = reshapeT(masks, seq_length, nenv)

        all_hidden_states_edge_RNNs = Variable(
            torch.zeros(1, nenv, self.num_edges, rnn_hxs['human_human_edge_rnn'].size()[-1],
                         device=rnn_hxs['human_human_edge_rnn'].device))


        hidden_temporal_start_end=hidden_states_edge_RNNs[:,:,self.temporal_edges,:]
        output_temporal, hidden_temporal = self.humanhumanEdgeRNN_temporal(temporal_edges, hidden_temporal_start_end, masks)

        all_hidden_states_edge_RNNs[:, :, self.temporal_edges,:] = hidden_temporal

        hidden_spatial_start_end=hidden_states_edge_RNNs[:,:,self.spatial_edges,:]
        output_spatial, hidden_spatial = self.humanhumanEdgeRNN_spatial(spatial_edges, hidden_spatial_start_end, masks)

        all_hidden_states_edge_RNNs[:, :,self.spatial_edges,: ] = hidden_spatial

        hidden_attn_weighted, _ = self.attn(output_temporal, output_spatial, inputs['spatial_edges'][:,:,2])

        nodes_current_selected = self.robot_linear(robot_node)

        outputs, h_nodes \
            = self.humanNodeRNN(nodes_current_selected, output_temporal, hidden_attn_weighted, hidden_states_node_RNNs, masks)

        all_hidden_states_node_RNNs = h_nodes
        outputs_return = outputs

        rnn_hxs['human_node_rnn'] = all_hidden_states_node_RNNs
        rnn_hxs['human_human_edge_rnn'] = all_hidden_states_edge_RNNs

        x = outputs_return[:, :, 0, :]

        hidden_critic = self.critic(x)
        hidden_actor = self.actor(x)

        for key in rnn_hxs:
            rnn_hxs[key] = rnn_hxs[key].squeeze(0)

        if infer:
            return self.critic_linear(hidden_critic).squeeze(0), hidden_actor.squeeze(0), rnn_hxs

        else:
            return self.critic_linear(hidden_critic).view(-1, 1), hidden_actor.view(-1, self.output_size), rnn_hxs

def reshapeT(T, seq_length, nenv):
    shape = T.size()[1:]
    return T.unsqueeze(0).reshape((seq_length, nenv, *shape))
