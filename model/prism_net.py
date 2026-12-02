import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / max(d_model, 2))
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, pos_indices: torch.Tensor) -> torch.Tensor:
        clamped = pos_indices.clamp(min=0, max=self.pe.size(0) - 1)
        return self.pe[clamped]


def _chunked_dual_stream_ssm(
    log_alpha: torch.Tensor,
    u_sel: torch.Tensor,
    q: torch.Tensor = None,
    k: torch.Tensor = None,
    v_assoc: torch.Tensor = None,
    valid_mask: torch.Tensor = None,
    is_backward: bool = False,
    chunk_size: int = 64,
):
    batch_size, seq_len, hidden_dim = u_sel.shape
    dtype = u_sel.dtype
    mask_f = valid_mask.unsqueeze(-1).to(dtype)

    u_sel = u_sel * mask_f
    if q is not None:
        q = q * mask_f
        k = k * mask_f
        v_assoc = v_assoc * mask_f
    log_alpha = log_alpha.masked_fill(~valid_mask, 0.0)

    if is_backward:
        log_alpha = torch.flip(log_alpha, dims=[1])
        u_sel = torch.flip(u_sel, dims=[1])
        if q is not None:
            q = torch.flip(q, dims=[1])
            k = torch.flip(k, dims=[1])
            v_assoc = torch.flip(v_assoc, dims=[1])

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)
        u_sel = F.pad(u_sel, (0, 0, 0, pad_len), value=0.0)
        if q is not None:
            q = F.pad(q, (0, 0, 0, pad_len), value=0.0)
            k = F.pad(k, (0, 0, 0, pad_len), value=0.0)
            v_assoc = F.pad(v_assoc, (0, 0, 0, pad_len), value=0.0)

    padded_len = seq_len + pad_len
    num_chunks = padded_len // chunk_size
    log_alpha_chunks = log_alpha.view(batch_size, num_chunks, chunk_size).float()
    sel_chunks = u_sel.view(batch_size, num_chunks, chunk_size, hidden_dim)

    chunk_cum_log = torch.cumsum(log_alpha_chunks, dim=2)
    causal_mask = torch.tril(torch.ones(chunk_size, chunk_size, device=u_sel.device, dtype=torch.bool))
    diff = chunk_cum_log.unsqueeze(-1) - chunk_cum_log.unsqueeze(-2)
    safe_diff = torch.where(causal_mask, diff, torch.zeros_like(diff))
    intra_decay = (torch.exp(safe_diff) * causal_mask).to(dtype)

    y_sel_intra = torch.einsum("bnij,bnjd->bnid", intra_decay, sel_chunks)
    decay_to_end = torch.exp(chunk_cum_log[:, :, -1:] - chunk_cum_log).to(dtype)
    h_loc = torch.einsum("bnj,bnjd->bnd", decay_to_end, sel_chunks)
    chunk_decay = torch.exp(chunk_cum_log[:, :, -1]).to(dtype)

    h_prev = torch.zeros(batch_size, hidden_dim, device=u_sel.device, dtype=dtype)
    h_inits = []
    if q is not None:
        state_dim = q.shape[-1]
        q_chunks = q.view(batch_size, num_chunks, chunk_size, state_dim)
        k_chunks = k.view(batch_size, num_chunks, chunk_size, state_dim)
        v_chunks = v_assoc.view(batch_size, num_chunks, chunk_size, hidden_dim)
        qk = torch.einsum("bnis,bnjs->bnij", q_chunks, k_chunks)
        y_assoc_intra = torch.einsum("bnij,bnjd->bnid", qk * intra_decay, v_chunks)
        mem_local = torch.einsum("bnj,bnjd,bnjs->bnds", decay_to_end, v_chunks, k_chunks)
        mem_prev = torch.zeros(batch_size, hidden_dim, state_dim, device=u_sel.device, dtype=dtype)
        mem_inits = []

    for idx in range(num_chunks):
        h_inits.append(h_prev)
        chunk_gain = chunk_decay[:, idx]
        h_prev = chunk_gain.unsqueeze(-1) * h_prev + h_loc[:, idx]
        if q is not None:
            mem_inits.append(mem_prev)
            mem_prev = chunk_gain.view(batch_size, 1, 1) * mem_prev + mem_local[:, idx]

    h_init = torch.stack(h_inits, dim=1)
    decay_from_start = torch.exp(chunk_cum_log).to(dtype)
    y_sel = (y_sel_intra + decay_from_start.unsqueeze(-1) * h_init.unsqueeze(2)).reshape(
        batch_size, padded_len, hidden_dim
    )[:, :seq_len]

    if q is not None:
        mem_init = torch.stack(mem_inits, dim=1)
        y_assoc_inter = decay_from_start.unsqueeze(-1) * torch.einsum("bnds,bnis->bnid", mem_init, q_chunks)
        y_assoc = (y_assoc_intra + y_assoc_inter).reshape(batch_size, padded_len, hidden_dim)[:, :seq_len]
    else:
        y_assoc = None

    if is_backward:
        y_sel = torch.flip(y_sel, dims=[1])
        if y_assoc is not None:
            y_assoc = torch.flip(y_assoc, dims=[1])

    return y_sel * mask_f, (y_assoc * mask_f if y_assoc is not None else None)


class DecayAssociativeStateBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 32,
        dropout: float = 0.2,
        is_backward: bool = False,
        use_assoc_stream: bool = True,
        chunk_size: int = 64,
        dense_threshold: int = 256,
    ):
        super().__init__()
        self.is_backward = is_backward
        self.use_assoc_stream = use_assoc_stream
        self.chunk_size = chunk_size
        self.dense_threshold = dense_threshold

        self.in_proj = nn.Linear(d_model, d_model * 3)
        self.causal_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=0,
            groups=d_model,
            bias=False,
        )
        self.delta_proj = nn.Linear(d_model + 4, d_model)

        if self.use_assoc_stream:
            self.k_proj = nn.Linear(d_model, d_state, bias=False)
            self.q_proj = nn.Linear(d_model, d_state, bias=False)
            self.beta_proj = nn.Linear(d_model, 1)
            self.out_proj = nn.Linear(d_model * 2, d_model)
        else:
            self.out_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _reverse_cumsum(z: torch.Tensor) -> torch.Tensor:
        return torch.flip(torch.cumsum(torch.flip(z, dims=[1]), dim=1), dims=[1])

    def forward(self, x: torch.Tensor, step_feats: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        valid_mask_f = valid_mask.unsqueeze(-1).float()
        residual = x
        x_norm = self.norm(x) * valid_mask_f

        u, v, gate = (self.in_proj(x_norm) * valid_mask_f).chunk(3, dim=-1)

        pad_spec = (0, 2) if self.is_backward else (2, 0)
        u_pad = F.pad(u.transpose(1, 2), pad_spec)
        u_conv = F.silu(self.causal_conv(u_pad).transpose(1, 2)) * valid_mask_f

        cond_input = torch.cat([u_conv, step_feats * valid_mask_f], dim=-1)
        delta_t = F.softplus(self.delta_proj(cond_input)) * valid_mask_f
        alpha_t = torch.exp(-delta_t.clamp(max=5.0))

        log_alpha_mean = (torch.log(alpha_t.clamp(min=1e-6)) * valid_mask_f).mean(dim=-1)
        u_sel = torch.sigmoid(delta_t) * valid_mask_f * v

        if seq_len <= self.dense_threshold:
            if not self.is_backward:
                cum_log_alpha = torch.cumsum(log_alpha_mean, dim=1)
                diff_log = cum_log_alpha.unsqueeze(2) - cum_log_alpha.unsqueeze(1)
                dir_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)).unsqueeze(0)
            else:
                rev_cum_log_alpha = self._reverse_cumsum(log_alpha_mean)
                diff_log = rev_cum_log_alpha.unsqueeze(2) - rev_cum_log_alpha.unsqueeze(1)
                dir_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)).unsqueeze(0)

            valid_pair = dir_mask & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
            diff_log = diff_log.masked_fill(~valid_pair, -1e9).clamp(max=0.0)
            decay_matrix = torch.exp(diff_log) * valid_pair.float()
            ssm_stream = torch.bmm(decay_matrix, u_sel)

            if self.use_assoc_stream:
                q = F.normalize(self.q_proj(u_conv) + 1e-8, p=2, dim=-1) * valid_mask_f
                k = F.normalize(self.k_proj(u_conv) + 1e-8, p=2, dim=-1) * valid_mask_f
                beta = torch.sigmoid(self.beta_proj(u_conv)) * valid_mask_f
                assoc_scores = torch.bmm(q, k.transpose(1, 2)) * decay_matrix
                assoc_stream = torch.bmm(assoc_scores, beta * v)
                combined = torch.cat([ssm_stream, assoc_stream], dim=-1)
            else:
                combined = ssm_stream
        else:
            if self.use_assoc_stream:
                q = F.normalize(self.q_proj(u_conv) + 1e-8, p=2, dim=-1) * valid_mask_f
                k = F.normalize(self.k_proj(u_conv) + 1e-8, p=2, dim=-1) * valid_mask_f
                v_assoc = torch.sigmoid(self.beta_proj(u_conv)) * valid_mask_f * v
                ssm_stream, assoc_stream = _chunked_dual_stream_ssm(
                    log_alpha_mean,
                    u_sel,
                    q,
                    k,
                    v_assoc,
                    valid_mask,
                    is_backward=self.is_backward,
                    chunk_size=self.chunk_size,
                )
                combined = torch.cat([ssm_stream, assoc_stream], dim=-1)
            else:
                ssm_stream, _ = _chunked_dual_stream_ssm(
                    log_alpha_mean,
                    u_sel,
                    None,
                    None,
                    None,
                    valid_mask,
                    is_backward=self.is_backward,
                    chunk_size=self.chunk_size,
                )
                combined = ssm_stream

        out = self.out_proj(combined) * F.silu(gate)
        return (residual + self.dropout(out)) * valid_mask_f


class PRISMNet(nn.Module):
    def __init__(
        self,
        attribute_dims,
        max_seq_len: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        use_ssm: bool = True,
        use_assoc_stream: bool = True,
        use_clean_act_cond: bool = True,
    ):
        super().__init__()
        self.attribute_dims = [int(dim) for dim in attribute_dims]
        self.num_attrs = len(self.attribute_dims)
        self.use_ssm = use_ssm
        self.use_clean_act_cond = use_clean_act_cond

        self.embeddings = nn.ModuleList([
            nn.Embedding(dim + 1, hidden_dim, padding_idx=0) for dim in self.attribute_dims
        ])
        self.pos_encoder = SinusoidalPositionalEncoding(hidden_dim, max_len=max(max_seq_len + 32, 512))
        self.mult_emb = nn.Embedding(32, hidden_dim, padding_idx=0)

        if self.num_attrs > 1:
            self.attr_to_event_proj = nn.Linear(hidden_dim * (self.num_attrs - 1), hidden_dim)

        if self.use_ssm:
            self.fwd_act1 = DecayAssociativeStateBlock(
                hidden_dim, d_state=32, dropout=dropout, is_backward=False, use_assoc_stream=use_assoc_stream
            )
            self.fwd_act2 = DecayAssociativeStateBlock(
                hidden_dim, d_state=32, dropout=dropout, is_backward=False, use_assoc_stream=use_assoc_stream
            )
            self.bwd_act1 = DecayAssociativeStateBlock(
                hidden_dim, d_state=32, dropout=dropout, is_backward=True, use_assoc_stream=use_assoc_stream
            )
            self.bwd_act2 = DecayAssociativeStateBlock(
                hidden_dim, d_state=32, dropout=dropout, is_backward=True, use_assoc_stream=use_assoc_stream
            )

            if self.num_attrs > 1:
                self.attr_fwd_blocks = nn.ModuleList([
                    DecayAssociativeStateBlock(
                        hidden_dim, d_state=16, dropout=dropout, is_backward=False, use_assoc_stream=use_assoc_stream
                    )
                    for _ in range(self.num_attrs - 1)
                ])
                self.attr_bwd_blocks = nn.ModuleList([
                    DecayAssociativeStateBlock(
                        hidden_dim, d_state=16, dropout=dropout, is_backward=True, use_assoc_stream=use_assoc_stream
                    )
                    for _ in range(self.num_attrs - 1)
                ])

        fwd_concat_blocks = 4 if self.use_ssm else 3
        self.head_act_fwd = nn.Sequential(
            nn.Linear(hidden_dim * fwd_concat_blocks, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, self.attribute_dims[0] + 1),
        )
        bwd_concat_blocks = 3 if self.use_ssm else 2
        self.head_act_bwd = nn.Sequential(
            nn.Linear(hidden_dim * bwd_concat_blocks, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, self.attribute_dims[0] + 1),
        )

        if self.num_attrs > 1:
            attr_concat_blocks = 4
            if self.use_ssm:
                attr_concat_blocks += 2
            if self.use_clean_act_cond:
                attr_concat_blocks += 1
            self.attr_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim * attr_concat_blocks, hidden_dim * 2),
                    nn.LayerNorm(hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, self.attribute_dims[i] + 1),
                )
                for i in range(1, self.num_attrs)
            ])

    @staticmethod
    def _shift_right(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x[:, :-1, :], (0, 0, 1, 0))

    @staticmethod
    def _shift_left(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        shifted = F.pad(x[:, 1:, :], (0, 0, 0, 1))
        return shifted * valid_mask.unsqueeze(-1).float()

    def forward(
        self,
        xs_list,
        pos_indices: torch.Tensor,
        mult_counts: torch.Tensor,
        step_feats: torch.Tensor,
        mask: torch.Tensor,
        bwd_mult_counts: torch.Tensor = None,
        bwd_step_feats: torch.Tensor = None,
    ):
        valid_mask = ~mask
        valid_mask_f = valid_mask.unsqueeze(-1).float()
        if bwd_mult_counts is None:
            bwd_mult_counts = mult_counts
        if bwd_step_feats is None:
            bwd_step_feats = step_feats

        pos_emb = self.pos_encoder(pos_indices) * valid_mask_f
        raw_embs = [self.embeddings[i](xs_list[i]) * valid_mask_f for i in range(self.num_attrs)]

        fwd_mult_emb = self.mult_emb(mult_counts.clamp(0, 31)) * valid_mask_f
        bwd_mult_emb = self.mult_emb(bwd_mult_counts.clamp(0, 31)) * valid_mask_f
        prev_mult_emb = self._shift_right(fwd_mult_emb) * valid_mask_f

        act_emb_pos = (raw_embs[0] + pos_emb + fwd_mult_emb) * valid_mask_f
        bwd_act_emb_pos = (raw_embs[0] + pos_emb + bwd_mult_emb) * valid_mask_f

        if self.num_attrs > 1:
            attr_proj = 0.5 * self.attr_to_event_proj(torch.cat(raw_embs[1:], dim=-1))
            event_emb = (act_emb_pos + attr_proj) * valid_mask_f
            bwd_event_emb = (bwd_act_emb_pos + attr_proj) * valid_mask_f
        else:
            event_emb = act_emb_pos
            bwd_event_emb = bwd_act_emb_pos

        prev_act_emb = self._shift_right(raw_embs[0]) * valid_mask_f
        next_act_emb = self._shift_left(raw_embs[0], valid_mask)

        if self.use_ssm:
            fwd_h = self.fwd_act2(self.fwd_act1(event_emb, step_feats, valid_mask), step_feats, valid_mask)
            h_fwd = self._shift_right(fwd_h) * valid_mask_f

            bwd_h = self.bwd_act2(self.bwd_act1(bwd_event_emb, bwd_step_feats, valid_mask), bwd_step_feats, valid_mask)
            h_bwd = self._shift_left(bwd_h, valid_mask)

            logits_act_fwd = self.head_act_fwd(torch.cat([h_fwd, prev_act_emb, prev_mult_emb, pos_emb], dim=-1))
            logits_act_bwd = self.head_act_bwd(torch.cat([h_bwd, next_act_emb, pos_emb], dim=-1))
        else:
            logits_act_fwd = self.head_act_fwd(torch.cat([prev_act_emb, prev_mult_emb, pos_emb], dim=-1))
            logits_act_bwd = self.head_act_bwd(torch.cat([next_act_emb, pos_emb], dim=-1))

        attr_logits_list = [logits_act_fwd]
        if self.num_attrs > 1:
            current_act_emb = raw_embs[0]
            for i in range(1, self.num_attrs):
                attr_idx = i - 1
                attr_x_pos = (raw_embs[i] + pos_emb) * valid_mask_f
                prev_attr_emb = self._shift_right(raw_embs[i]) * valid_mask_f
                next_attr_emb = self._shift_left(raw_embs[i], valid_mask)

                attr_parts = []
                if self.use_ssm:
                    attr_fwd_out = self.attr_fwd_blocks[attr_idx](attr_x_pos, step_feats, valid_mask)
                    attr_bwd_out = self.attr_bwd_blocks[attr_idx](attr_x_pos, bwd_step_feats, valid_mask)
                    attr_parts.extend([
                        self._shift_right(attr_fwd_out) * valid_mask_f,
                        self._shift_left(attr_bwd_out, valid_mask),
                    ])
                attr_parts.extend([prev_attr_emb, next_attr_emb])
                if self.use_clean_act_cond:
                    attr_parts.append(current_act_emb)
                attr_parts.extend([prev_act_emb, next_act_emb])

                attr_logits_list.append(self.attr_heads[attr_idx](torch.cat(attr_parts, dim=-1)))

        return {
            "attr_logits": attr_logits_list,
            "logits_act_fwd": logits_act_fwd,
            "logits_act_bwd": logits_act_bwd,
        }
