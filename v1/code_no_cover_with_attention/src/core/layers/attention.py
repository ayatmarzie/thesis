'''
Created on Nov, 2018

@author: hugo

'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.constants import INF, VERY_SMALL_NUMBER


class Node2AnswerAttention(nn.Module):
    def __init__(self, dim, hidden_size):
        super(Node2AnswerAttention, self).__init__()

        self.weight_tensor = torch.Tensor(8, dim)
        self.weight_tensor = nn.Parameter(nn.init.xavier_uniform_(self.weight_tensor))

    def forward(self, context, answers, out_answers, ans_mask=None):
        expand_weight_tensor = self.weight_tensor.unsqueeze(1).unsqueeze(1)
        context = context.unsqueeze(0) * expand_weight_tensor
        context = F.normalize(context, p=2, dim=-1)

        answers = answers.unsqueeze(0) * expand_weight_tensor
        answers = F.normalize(answers, p=2, dim=-1)
        attention = torch.matmul(context, answers.transpose(-1, -2)).mean(0)

        attention = (attention + 1) / 2


        if ans_mask is not None:
            attention = attention.masked_fill_(1 - ans_mask.byte().unsqueeze(1), 0)

        # shape: (batch_size, L, dim)
        ques_emb = torch.matmul(attention, out_answers)
        return ques_emb



class Attention(nn.Module):
    def __init__(self, hidden_size, h_state_embed_size=None, in_memory_embed_size=None, attn_type='mul'):
        super(Attention, self).__init__()
        self.attn_type = attn_type
        if not h_state_embed_size:
            h_state_embed_size = hidden_size
        if not in_memory_embed_size:
            in_memory_embed_size = hidden_size
        if attn_type in ('mul', 'add'):
            self.W = torch.Tensor(h_state_embed_size, hidden_size) #emb_size X hidden
            self.W = nn.Parameter(nn.init.xavier_uniform_(self.W))
            if attn_type == 'add':
                self.W2 = torch.Tensor(in_memory_embed_size, hidden_size) #in_memory_embed_size X hidden
                self.W2 = nn.Parameter(nn.init.xavier_uniform_(self.W2))
                self.W3 = torch.Tensor(hidden_size, 1) #hidden X 1
                self.W3 = nn.Parameter(nn.init.xavier_uniform_(self.W3))
        elif attn_type == 'simple':
            pass
        else:
            raise RuntimeError('Unknown attn_type: {}'.format(self.attn_type))

    def forward(self, query_embed, in_memory_embed, attn_mask=None, addition_vec=None):
        #in_memory_embed.shape = (batch_size, seq_len, in_memory_embed_size)
        if self.attn_type == 'simple': # simple attention
            attention = torch.bmm(in_memory_embed, query_embed.unsqueeze(2)).squeeze(2)
            if addition_vec is not None:
                attention = attention + addition_vec
        elif self.attn_type == 'mul': # multiplicative attention
            attention = torch.bmm(in_memory_embed, torch.mm(query_embed, self.W).unsqueeze(2)).squeeze(2)
            if addition_vec is not None:
                attention = attention + addition_vec
        elif self.attn_type == 'add': # additive attention
            '''in_memory_embed: (batch_size, seq_len, in_memory_embed_size)
            query_embed: (batch_size, h_state_embed_size)
            W2: (in_memory_embed_size, hidden_size)
            W: (h_state_embed_size, hidden_size)'''
            # (batch_size * seq_len, in_memory_embed_size) × (in_memory_embed_size, hidden_size)->attention
            attention = torch.mm(in_memory_embed.view(-1, in_memory_embed.size(-1)), self.W2)\
                .view(in_memory_embed.size(0), -1, self.W2.size(-1)) + torch.mm(query_embed, self.W).unsqueeze(1)
            #attention.shape → (B, S, H)
            if addition_vec is not None:
                attention = attention + addition_vec
            attention = torch.tanh(attention)
            attention = torch.mm(attention.view(-1, attention.size(-1)), self.W3).view(attention.size(0), -1)
        else:
            raise RuntimeError('Unknown attn_type: {}'.format(self.attn_type))

        if attn_mask is not None:
            # Exclude masked elements from the softmax
            attention = attn_mask * attention - (1 - attn_mask) * INF
        return attention
class ReasoningAttention(nn.Module):
    def __init__(self, query_dim, memory_dim, hidden_dim):
        super(ReasoningAttention, self).__init__()
        # project memory (keys/values) and query into same hidden_dim
        self.key_proj = nn.Linear(memory_dim, hidden_dim)
        self.value_proj = nn.Linear(memory_dim, hidden_dim)
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, query, memory, mask=None):
        """
        query:  (batch, query_dim)
        memory: (batch, num_nodes, memory_dim)
        mask:   (batch, num_nodes)  -> should be bool or convertible to bool
        """
        keys = self.key_proj(memory)       # (batch, num_nodes, hidden)
        values = self.value_proj(memory)   # (batch, num_nodes, hidden)
        queries = self.query_proj(query).unsqueeze(1)  # (batch, 1, hidden)

        scores = torch.bmm(queries, keys.transpose(1, 2)).squeeze(1) / self.scale  # (batch, num_nodes)

        if mask is not None:
            # ensure boolean mask (avoid uint8 deprecation)
            mask_bool = mask.bool()
            scores = scores.masked_fill(~mask_bool, float('-1e18'))

        attn_weights = torch.softmax(scores, dim=-1)  # (batch, num_nodes)
        context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)  # (batch, hidden)

        return context, attn_weights
class MultiHeadReasoningAttention(nn.Module):
    def __init__(self, query_dim, memory_dim, hidden_dim, dropout=0.1):
        super(StableReasoningAttention, self).__init__()
        # projections
        self.key_proj = nn.Linear(memory_dim, hidden_dim)
        self.value_proj = nn.Linear(memory_dim, hidden_dim)
        self.query_proj = nn.Linear(query_dim, hidden_dim)

        # normalization + dropout
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # scaling (like in Transformer)
        self.scale = hidden_dim ** 0.5

    def forward(self, query, memory, mask=None):
        """
        query:  (batch, query_dim)
        memory: (batch, num_nodes, memory_dim)
        mask:   (batch, num_nodes)  -> should be bool or convertible to bool
        """
        # project to hidden space
        keys = self.key_proj(memory)  # (batch, num_nodes, hidden)
        values = self.value_proj(memory)  # (batch, num_nodes, hidden)
        queries = self.query_proj(query).unsqueeze(1)  # (batch, 1, hidden)

        # dot product attention
        scores = torch.bmm(queries, keys.transpose(1, 2)).squeeze(1) / self.scale  # (batch, num_nodes)

        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), float('-1e18'))

        attn_weights = torch.softmax(scores, dim=-1)  # (batch, num_nodes)
        attn_weights = self.dropout(attn_weights)  # regularize

        # weighted sum of values
        context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)  # (batch, hidden)

        # residual connection + norm
        context = self.norm(context + query)

        return context, attn_weights

    class StableReasoningAttention(nn.Module):
        def __init__(self, query_dim, memory_dim, hidden_dim, dropout=0.1):
            super(StableReasoningAttention, self).__init__()
            # projections
            self.key_proj = nn.Linear(memory_dim, hidden_dim)
            self.value_proj = nn.Linear(memory_dim, hidden_dim)
            self.query_proj = nn.Linear(query_dim, hidden_dim)

            # normalization + dropout
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)

            # scaling (like in Transformer)
            self.scale = hidden_dim ** 0.5

        def forward(self, query, memory, mask=None):
            """
            query:  (batch, query_dim)
            memory: (batch, num_nodes, memory_dim)
            mask:   (batch, num_nodes)  -> should be bool or convertible to bool
            """
            # project to hidden space
            keys = self.key_proj(memory)  # (batch, num_nodes, hidden)
            values = self.value_proj(memory)  # (batch, num_nodes, hidden)
            queries = self.query_proj(query).unsqueeze(1)  # (batch, 1, hidden)

            # dot product attention
            scores = torch.bmm(queries, keys.transpose(1, 2)).squeeze(1) / self.scale  # (batch, num_nodes)

            if mask is not None:
                scores = scores.masked_fill(~mask.bool(), float('-1e18'))

            attn_weights = torch.softmax(scores, dim=-1)  # (batch, num_nodes)
            attn_weights = self.dropout(attn_weights)  # regularize

            # weighted sum of values
            context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)  # (batch, hidden)

            # residual connection + norm
            context = self.norm(context + query)

            return context, attn_weights

class StableReasoningAttention(nn.Module):
    def __init__(self, query_dim, memory_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.key_proj = nn.Linear(memory_dim, hidden_dim)
        self.value_proj = nn.Linear(memory_dim, hidden_dim)
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

        # add projection so query and context are aligned
        self.query_out_proj = nn.Linear(query_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query, memory, mask=None):
        keys = self.key_proj(memory)       # (batch, num_nodes, hidden)
        values = self.value_proj(memory)   # (batch, num_nodes, hidden)
        queries = self.query_proj(query).unsqueeze(1)  # (batch, 1, hidden)

        scores = torch.bmm(queries, keys.transpose(1, 2)).squeeze(1) / self.scale

        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), float('-1e18'))

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), values).squeeze(1)  # (batch, hidden)

        # project query to same dim as context
        query_proj = self.query_out_proj(query)

        # residual + layer norm
        context = self.norm(context + query_proj)

        return context, attn_weights

