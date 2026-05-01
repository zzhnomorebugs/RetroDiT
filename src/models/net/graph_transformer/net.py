import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.modules.linear import Linear
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.normalization import LayerNorm

from torch import Tensor
from typing import Optional
from omegaconf import DictConfig

from ..utils import TimestepEmbedder, PositionalEmbedding
from ..graph_model import GraphModel
from src.data.batch_class import DenseGraph

__all__ = ['GraphTransformer']

class GraphTransformer(GraphModel):
    def __init__(
            self,
            n_layers: int,
            hidden_mlp_dims: DictConfig,
            hidden_dims: DictConfig,
            n_dummy: int = 10,
            max_n_len: int = 100, 
            pos_emb: bool = False,
            dropout: float = 0.1,
            **kwargs
        ):
        super().__init__(**kwargs)
        self.n_layers = n_layers

        in_dim_X, in_dim_E, in_dim_y = self.in_dim_X, self.in_dim_E, self.in_dim_y

        if pos_emb:
            self.pos_emb = PositionalEmbedding(max_n_len + n_dummy, in_dim_X)
        else:
            self.pos_emb = None

        self.mlp_in_X = nn.Sequential(
            nn.Linear(in_dim_X, hidden_mlp_dims.X),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims.X, hidden_dims.dx),
            nn.ReLU()
        )

        self.mlp_in_E = nn.Sequential(
            nn.Linear(in_dim_E, hidden_mlp_dims.E),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims.E, hidden_dims.de),
            nn.ReLU()
        )

        self.mlp_in_y = nn.Sequential(
            nn.Linear(in_dim_y, hidden_mlp_dims.y),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims.y, hidden_dims.dy)
        )

        self.t_embed = TimestepEmbedder(hidden_dims.dy)

        self.tf_layers = nn.ModuleList([
            XEyTransformerLayer(
                dx=hidden_dims.dx,
                de=hidden_dims.de,
                dy=hidden_dims.dy,
                n_head=hidden_dims.n_head,
                dim_ffX=hidden_dims.dim_ffX,
                dim_ffE=hidden_dims.dim_ffE,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])

        self.mlp_out_X = nn.Sequential(
            nn.Linear(hidden_dims.dx, hidden_mlp_dims.X),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims.X, self.out_dim_X)
        )

        self.mlp_out_E = nn.Sequential(
            nn.Linear(hidden_dims.de, hidden_mlp_dims.E),
            nn.ReLU(),
            nn.Linear(hidden_mlp_dims.E, self.out_dim_E)
        )


    def model_forward(
            self,
            X: Tensor, E: Tensor, t: Tensor, y: Tensor,
            node_mask: Tensor,
        ) -> dict[str, Tensor]:
        bs, n = X.shape[0], X.shape[1]

        diag_mask = torch.eye(n)
        diag_mask = ~diag_mask.type_as(E).bool()
        diag_mask = diag_mask.unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, -1)

        X_skip = X[..., :self.out_dim_X]
        E_skip = E[..., :self.out_dim_E]

        new_E = self.mlp_in_E(E)
        new_E = 0.5 * (new_E + new_E.transpose(1, 2))
        after_in = DenseGraph(X=self.mlp_in_X(X), E=new_E, y=self.mlp_in_y(y)).mask(node_mask)
        X, E, y = after_in.X, after_in.E, after_in.y
        
        y = self.t_embed(t) + y

        for layer in self.tf_layers:
            X, E, y = layer(X, E, y, node_mask)

        X = (self.mlp_out_X(X) + X_skip)
        E = (self.mlp_out_E(E) + E_skip)

        E = E * diag_mask
        E = 0.5 * (E + torch.transpose(E, 1, 2))

        result = DenseGraph(X=X, E=E).mask(node_mask)
        return {k: getattr(result, k) for k in ['X', 'E', 'y']}

    def forward(
            self,
            t: Tensor, node_mask: Tensor,
            cond: Tensor, 
            t_X: Tensor, t_E: Tensor,

            p_mask: Tensor, p_X: Tensor, p_E: Tensor,
            **kwargs
        ) -> dict[str, Tensor]:
        
        assert p_X is not None and p_E is not None
        input_X = torch.cat((p_X, t_X), -1)
        input_E = torch.cat((p_E, t_E), -1)


        extra_data = self.extra_data(
            t_E=t_E, p_E=p_E, node_mask=node_mask
        )
        if extra_data:
            input_X = torch.cat((input_X, extra_data.X), -1)
            input_E = torch.cat((input_E, extra_data.E), -1)
            cond = torch.cat((cond, extra_data.y), -1)

        if self.pos_emb:
            input_X = self.pos_emb(input_X)

        pred = self.model_forward(
            input_X, input_E, t, cond, node_mask
        )

        if self.fix_product_nodes:
            pred['X'] = self.fix_nodes(
                pred['X'], node_mask, p_X, p_mask
            )
            
        return pred


class Xtoy(nn.Module):
    def __init__(self, dx, dy):
        """ Map node features to global features """
        super().__init__()
        self.lin = nn.Linear(4 * dx, dy)

    def forward(self, X):
        """ X: bs, n, dx. """
        m = X.mean(dim=1)
        mi = X.min(dim=1)[0]
        ma = X.max(dim=1)[0]
        std = X.std(dim=1)
        z = torch.hstack((m, mi, ma, std))
        out = self.lin(z)
        return out


class Etoy(nn.Module):
    def __init__(self, d, dy):
        """ Map edge features to global features. """
        super().__init__()
        self.lin = nn.Linear(4 * d, dy)

    def forward(self, E):
        """ E: bs, n, n, de
            Features relative to the diagonal of E could potentially be added.
        """
        m = E.mean(dim=(1, 2))
        mi = E.min(dim=2)[0].min(dim=1)[0]
        ma = E.max(dim=2)[0].max(dim=1)[0]
        std = torch.std(E, dim=(1, 2))
        z = torch.hstack((m, mi, ma, std))
        out = self.lin(z)
        return out


def masked_softmax(x, mask, **kwargs):
    if mask.sum() == 0:
        return x
    x_masked = x.clone()
    x_masked[mask == 0] = -float("inf")
    return torch.softmax(x_masked, **kwargs)

class XEyTransformerLayer(nn.Module):
    """ Transformer that updates node, edge and global features
        d_x: node features
        d_e: edge features
        dz : global features
        n_head: the number of heads in the multi_head_attention
        dim_feedforward: the dimension of the feedforward network model after self-attention
        dropout: dropout probablility. 0 to disable
        layer_norm_eps: eps value in layer normalizations.
    """
    def __init__(self, dx: int, de: int, dy: int, n_head: int, dim_ffX: int = 2048,
                 dim_ffE: int = 128, dim_ffy: int = 2048, dropout: float = 0.1,
                 layer_norm_eps: float = 1e-5, device=None, dtype=None) -> None:
        kw = {'device': device, 'dtype': dtype}
        super().__init__()

        self.self_attn = NodeEdgeBlock(dx, de, dy, n_head, **kw)

        self.linX1 = Linear(dx, dim_ffX, **kw)
        self.linX2 = Linear(dim_ffX, dx, **kw)
        self.normX1 = LayerNorm(dx, eps=layer_norm_eps, **kw)
        self.normX2 = LayerNorm(dx, eps=layer_norm_eps, **kw)
        self.dropoutX1 = Dropout(dropout)
        self.dropoutX2 = Dropout(dropout)
        self.dropoutX3 = Dropout(dropout)

        self.linE1 = Linear(de, dim_ffE, **kw)
        self.linE2 = Linear(dim_ffE, de, **kw)
        self.normE1 = LayerNorm(de, eps=layer_norm_eps, **kw)
        self.normE2 = LayerNorm(de, eps=layer_norm_eps, **kw)
        self.dropoutE1 = Dropout(dropout)
        self.dropoutE2 = Dropout(dropout)
        self.dropoutE3 = Dropout(dropout)

        self.lin_y1 = Linear(dy, dim_ffy, **kw)
        self.lin_y2 = Linear(dim_ffy, dy, **kw)
        self.norm_y1 = LayerNorm(dy, eps=layer_norm_eps, **kw)
        self.norm_y2 = LayerNorm(dy, eps=layer_norm_eps, **kw)
        self.dropout_y1 = Dropout(dropout)
        self.dropout_y2 = Dropout(dropout)
        self.dropout_y3 = Dropout(dropout)

        self.activation = F.relu

    def forward(self, X: Tensor, E: Tensor, y, node_mask: Tensor):
        """ Pass the input through the encoder layer.
            X: (bs, n, d)
            E: (bs, n, n, d)
            y: (bs, dy)
            node_mask: (bs, n) Mask for the src keys per batch (optional)
            Output: newX, newE, new_y with the same shape.
        """

        newX, newE, new_y = self.self_attn(X, E, y, node_mask=node_mask)

        newX_d = self.dropoutX1(newX)
        X = self.normX1(X + newX_d)

        newE_d = self.dropoutE1(newE)
        E = self.normE1(E + newE_d)

        new_y_d = self.dropout_y1(new_y)
        y = self.norm_y1(y + new_y_d)

        ff_outputX = self.linX2(self.dropoutX2(self.activation(self.linX1(X))))
        ff_outputX = self.dropoutX3(ff_outputX)
        X = self.normX2(X + ff_outputX)

        ff_outputE = self.linE2(self.dropoutE2(self.activation(self.linE1(E))))
        ff_outputE = self.dropoutE3(ff_outputE)
        E = self.normE2(E + ff_outputE)

        ff_output_y = self.lin_y2(self.dropout_y2(self.activation(self.lin_y1(y))))
        ff_output_y = self.dropout_y3(ff_output_y)
        y = self.norm_y2(y + ff_output_y)

        return X, E, y


class NodeEdgeBlock(nn.Module):
    """ Self attention layer that also updates the representations on the edges. """
    def __init__(self, dx, de, dy, n_head, **kwargs):
        super().__init__()
        assert dx % n_head == 0, f"dx: {dx} -- nhead: {n_head}"
        self.dx = dx
        self.de = de
        self.dy = dy
        self.df = int(dx / n_head)
        self.n_head = n_head

        # Attention
        self.q = Linear(dx, dx)
        self.k = Linear(dx, dx)
        self.v = Linear(dx, dx)

        # FiLM E to X
        self.e_add = Linear(de, dx)
        self.e_mul = Linear(de, dx)

        # FiLM y to E
        self.y_e_mul = Linear(dy, dx)           # Warning: here it's dx and not de
        self.y_e_add = Linear(dy, dx)

        # FiLM y to X
        self.y_x_mul = Linear(dy, dx)
        self.y_x_add = Linear(dy, dx)

        # Process y
        self.y_y = Linear(dy, dy)
        self.x_y = Xtoy(dx, dy)
        self.e_y = Etoy(de, dy)

        # Output layers
        self.x_out = Linear(dx, dx)
        self.e_out = Linear(dx, de)
        self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))

    def forward(self, X, E, y, node_mask):
        """
        :param X: bs, n, d        node features
        :param E: bs, n, n, d     edge features
        :param y: bs, dz           global features
        :param node_mask: bs, n
        :return: newX, newE, new_y with the same shape.
        """
        bs, n, _ = X.shape
        x_mask = node_mask.unsqueeze(-1)        # bs, n, 1
        e_mask1 = x_mask.unsqueeze(2)           # bs, n, 1, 1
        e_mask2 = x_mask.unsqueeze(1)           # bs, 1, n, 1

        # 1. Map X to keys and queries
        Q = self.q(X) * x_mask           # (bs, n, dx)
        K = self.k(X) * x_mask           # (bs, n, dx)
        # 2. Reshape to (bs, n, n_head, df) with dx = n_head * df

        Q = Q.reshape((Q.size(0), Q.size(1), self.n_head, self.df))
        K = K.reshape((K.size(0), K.size(1), self.n_head, self.df))

        Q = Q.unsqueeze(2)                              # (bs, 1, n, n_head, df)
        K = K.unsqueeze(1)                              # (bs, n, 1, n head, df)

        # Compute unnormalized attentions. Y is (bs, n, n, n_head, df)
        Y = Q * K
        Y = Y / math.sqrt(Y.size(-1))

        E1 = self.e_mul(E) * e_mask1 * e_mask2                        # bs, n, n, dx
        E1 = E1.reshape((E.size(0), E.size(1), E.size(2), self.n_head, self.df))

        E2 = self.e_add(E) * e_mask1 * e_mask2                        # bs, n, n, dx
        E2 = E2.reshape((E.size(0), E.size(1), E.size(2), self.n_head, self.df))

        # Incorporate edge features to the self attention scores.
        Y = Y * (E1 + 1) + E2                  # (bs, n, n, n_head, df)

        # Incorporate y to E
        newE = Y.flatten(start_dim=3)                    # bs, n, n, dx
        ye1 = self.y_e_add(y).unsqueeze(1).unsqueeze(1)  # bs, 1, 1, de
        ye2 = self.y_e_mul(y).unsqueeze(1).unsqueeze(1)
        newE = ye1 + (ye2 + 1) * newE

        # Output E
        newE = self.e_out(newE) * e_mask1 * e_mask2      # bs, n, n, de

        # Compute attentions. attn is still (bs, n, n, n_head, df)
        softmax_mask = e_mask2.expand(-1, n, -1, self.n_head)    # bs, 1, n, 1
        attn = masked_softmax(Y, softmax_mask, dim=2)  # bs, n, n, n_head

        V = self.v(X) * x_mask                        # bs, n, dx
        V = V.reshape((V.size(0), V.size(1), self.n_head, self.df))
        V = V.unsqueeze(1)                                     # (bs, 1, n, n_head, df)

        # Compute weighted values
        weighted_V = attn * V
        weighted_V = weighted_V.sum(dim=2)

        # Send output to input dim
        weighted_V = weighted_V.flatten(start_dim=2)            # bs, n, dx

        # Incorporate y to X
        yx1 = self.y_x_add(y).unsqueeze(1)
        yx2 = self.y_x_mul(y).unsqueeze(1)
        newX = yx1 + (yx2 + 1) * weighted_V

        # Output X
        newX = self.x_out(newX) * x_mask

        # Process y based on X axnd E
        y = self.y_y(y)
        e_y = self.e_y(E)
        x_y = self.x_y(X)
        new_y = y + x_y + e_y
        new_y = self.y_out(new_y)               # bs, dy

        return newX, newE, new_y


