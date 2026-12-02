import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from model.prism_net import PRISMNet


def apply_tailsig_threshold(attr_scores: np.ndarray, trace_scores: np.ndarray, threshold: float = 0.98):
    attr_pred = (attr_scores > threshold).astype(np.int64)
    event_pred = (attr_pred.sum(axis=2) >= 1).astype(np.int64)
    trace_pred = (trace_scores > threshold).astype(np.int64)
    return trace_pred, event_pred, attr_pred


class PRISM:
    def __init__(
        self,
        seed: int = 42,
        n_epochs: int = 18,
        batch_size: int = 128,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        use_ssm: bool = True,
        use_assoc_stream: bool = True,
        use_clean_act_cond: bool = True,
        use_mad: bool = True,
        use_psra: bool = True,
        psra_r_max: int = 3,
        psra_entry_th: float = 0.40,
        psra_clean_th: float = 0.35,
        psra_dfg_th: float = 0.15,
        infer_trim: bool = True,
        verbose: bool = True,
    ):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_ssm = use_ssm
        self.use_assoc_stream = use_assoc_stream
        self.use_clean_act_cond = use_clean_act_cond
        self.use_mad = use_mad
        self.use_psra = use_psra
        self.psra_r_max = psra_r_max
        self.psra_entry_th = psra_entry_th
        self.psra_clean_th = psra_clean_th
        self.psra_dfg_th = psra_dfg_th
        self.infer_trim = infer_trim
        self.verbose = verbose
        self.name = "PRISM"

        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)

        self.model = None
        self.num_params = 0
        self.peak_vram_mb = 0.0
        self._cached_dataset_id = None
        self._cached_struct = None
        self._trained_priors = None

    def _extract_process_structural_features(self, dataset, priors=None):
        acts = np.asarray(dataset.features[0], dtype=np.int64)
        case_lens = np.asarray(dataset.case_lens, dtype=np.int64)
        mask = np.asarray(dataset.mask, dtype=bool)
        num_traces, max_seq_len = acts.shape
        num_act_classes = int(dataset.attribute_dims[0]) + 1

        if priors is None:
            dfg_counts = np.zeros((num_act_classes, num_act_classes), dtype=np.float64)
            act_counts = np.zeros(num_act_classes, dtype=np.float64)
            for case_idx in range(num_traces):
                trace_len = case_lens[case_idx]
                if trace_len > 1:
                    np.add.at(dfg_counts, (acts[case_idx, : trace_len - 1], acts[case_idx, 1:trace_len]), 1.0)
                    np.add.at(act_counts, acts[case_idx, :trace_len], 1.0)

            dfg_prob = dfg_counts / np.maximum(dfg_counts.sum(axis=1, keepdims=True), 1.0)
            dfg_bwd_prob = dfg_counts / np.maximum(dfg_counts.sum(axis=0, keepdims=True), 1.0)

            log_fwd = np.where(dfg_prob > 1e-12, dfg_prob * np.log(np.maximum(dfg_prob, 1e-12)), 0.0)
            act_out_entropy = -log_fwd.sum(axis=1) / max(math.log(num_act_classes), 1.0)
            log_bwd = np.where(dfg_bwd_prob > 1e-12, dfg_bwd_prob * np.log(np.maximum(dfg_bwd_prob, 1e-12)), 0.0)
            act_in_entropy = -log_bwd.sum(axis=0) / max(math.log(num_act_classes), 1.0)
            n_train = num_traces
            norm_t_ref = max_seq_len
        else:
            dfg_prob = priors["dfg_prob_np"]
            dfg_bwd_prob = priors["dfg_bwd_prob_np"]
            act_counts = priors["act_counts_np"]
            act_out_entropy = priors["act_out_entropy"]
            act_in_entropy = priors["act_in_entropy"]
            n_train = int(priors["n_train"])
            norm_t_ref = int(priors["norm_t_ref"])

        pos_indices = np.zeros((num_traces, max_seq_len), dtype=np.int64)
        mult_counts = np.zeros((num_traces, max_seq_len), dtype=np.int64)
        bwd_mult_counts = np.zeros((num_traces, max_seq_len), dtype=np.int64)
        step_feats = np.zeros((num_traces, max_seq_len, 4), dtype=np.float32)
        bwd_step_feats = np.zeros((num_traces, max_seq_len, 4), dtype=np.float32)
        norm_log_len = math.log(max(norm_t_ref, 2) + 1.0)

        for case_idx in range(num_traces):
            trace_len = int(case_lens[case_idx])
            seq = acts[case_idx, :trace_len]

            last_pos = {}
            occ_counter = {}
            for t in range(trace_len):
                act_id = int(seq[t])
                pos_indices[case_idx, t] = t
                occ_count = occ_counter.get(act_id, 0) + 1
                occ_counter[act_id] = occ_count
                mult_counts[case_idx, t] = min(occ_count, 31)

                interval = (t - last_pos[act_id]) if act_id in last_pos else 0
                last_pos[act_id] = t

                prev_act = int(seq[t - 1]) if t > 0 else 0
                trans_p = (
                    dfg_prob[prev_act, act_id]
                    if (t > 0 and prev_act < dfg_prob.shape[0] and act_id < dfg_prob.shape[1])
                    else 1.0
                )
                trans_ent = act_out_entropy[prev_act] if (t > 0 and prev_act < len(act_out_entropy)) else 0.0

                step_feats[case_idx, t, 0] = math.log1p(occ_count)
                step_feats[case_idx, t, 1] = math.log1p(interval) / norm_log_len
                step_feats[case_idx, t, 2] = float(trans_ent)
                step_feats[case_idx, t, 3] = float(trans_p)

            next_pos = {}
            bwd_occ_counter = {}
            for t in range(trace_len - 1, -1, -1):
                act_id = int(seq[t])
                bwd_count = bwd_occ_counter.get(act_id, 0) + 1
                bwd_occ_counter[act_id] = bwd_count
                bwd_mult_counts[case_idx, t] = min(bwd_count, 31)

                bwd_interval = (next_pos[act_id] - t) if act_id in next_pos else 0
                next_pos[act_id] = t

                next_act = int(seq[t + 1]) if t < trace_len - 1 else 0
                bwd_trans_p = (
                    dfg_bwd_prob[act_id, next_act]
                    if (t < trace_len - 1 and act_id < dfg_bwd_prob.shape[0] and next_act < dfg_bwd_prob.shape[1])
                    else 1.0
                )
                bwd_trans_ent = act_in_entropy[next_act] if (t < trace_len - 1 and next_act < len(act_in_entropy)) else 0.0

                bwd_step_feats[case_idx, t, 0] = math.log1p(bwd_count)
                bwd_step_feats[case_idx, t, 1] = math.log1p(bwd_interval) / norm_log_len
                bwd_step_feats[case_idx, t, 2] = float(bwd_trans_ent)
                bwd_step_feats[case_idx, t, 3] = float(bwd_trans_p)

        return {
            "dfg_prob_np": dfg_prob,
            "dfg_bwd_prob_np": dfg_bwd_prob,
            "act_counts_np": act_counts,
            "act_out_entropy": act_out_entropy,
            "act_in_entropy": act_in_entropy,
            "n_train": n_train,
            "norm_t_ref": norm_t_ref,
            "pos_indices": torch.tensor(pos_indices, dtype=torch.long),
            "mult_counts": torch.tensor(mult_counts, dtype=torch.long),
            "bwd_mult_counts": torch.tensor(bwd_mult_counts, dtype=torch.long),
            "step_feats": torch.tensor(step_feats, dtype=torch.float32),
            "bwd_step_feats": torch.tensor(bwd_step_feats, dtype=torch.float32),
            "mask": torch.tensor(mask, dtype=torch.bool),
        }

    def fit(self, dataset, n_epochs=None, batch_size=None):
        num_traces = len(dataset)
        num_act_classes = int(dataset.attribute_dims[0])
        if num_traces / max(num_act_classes, 1) > 100 and n_epochs is None and batch_size is None:
            n_epochs = 6
            batch_size = 256
        else:
            n_epochs = int(self.n_epochs if n_epochs is None else n_epochs)
            batch_size = int(self.batch_size if batch_size is None else batch_size)

        if torch.cuda.is_available():
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(self.device)

        struct_data = self._extract_process_structural_features(dataset)
        self._cached_struct = struct_data
        self._cached_dataset_id = id(dataset)
        self._trained_priors = {
            k: struct_data[k]
            for k in (
                "dfg_prob_np", "dfg_bwd_prob_np", "act_counts_np",
                "act_out_entropy", "act_in_entropy", "n_train", "norm_t_ref",
            )
        }

        self.model = PRISMNet(
            attribute_dims=dataset.attribute_dims,
            max_seq_len=dataset.max_len,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            use_ssm=self.use_ssm,
            use_assoc_stream=self.use_assoc_stream,
            use_clean_act_cond=self.use_clean_act_cond,
        ).to(self.device)
        self.num_params = sum(p.numel() for p in self.model.parameters())

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, betas=(self.beta1, self.beta2), weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=self.lr * 0.1)

        feature_tensors = [torch.LongTensor(dataset.features[i]) for i in range(len(dataset.attribute_dims))]
        num_attrs = len(dataset.attribute_dims)

        ema_trace_surprise = torch.zeros(num_traces, dtype=torch.float32, device=self.device)
        sample_weights = torch.ones(num_traces, dtype=torch.float32, device=self.device)
        warmup_epochs = max(4, n_epochs // 4)

        if self.verbose:
            print("*" * 10 + "training PRISM" + "*" * 10)
        self.model.train()

        for epoch in range(n_epochs):
            train_loss = 0.0
            train_batches = 0
            indexes = list(range(num_traces))
            random.shuffle(indexes)

            iterator = tqdm(range(0, num_traces, batch_size), leave=False) if self.verbose else range(0, num_traces, batch_size)
            for start_idx in iterator:
                batch_idx = indexes[start_idx : start_idx + batch_size]
                if len(batch_idx) < 2:
                    continue

                batch_mask_full = struct_data["mask"][batch_idx].to(self.device)
                batch_max_len = max(int((~batch_mask_full).sum(dim=1).max().item()), 2)

                batch_mask = batch_mask_full[:, :batch_max_len]
                valid_eval = ~batch_mask.clone()
                valid_eval[:, 0] = False

                xs_batch = [feature_tensors[i][batch_idx, :batch_max_len].to(self.device) for i in range(num_attrs)]
                w_batch = sample_weights[batch_idx].unsqueeze(1)

                out = self.model(
                    xs_list=xs_batch,
                    pos_indices=struct_data["pos_indices"][batch_idx, :batch_max_len].to(self.device),
                    mult_counts=struct_data["mult_counts"][batch_idx, :batch_max_len].to(self.device),
                    step_feats=struct_data["step_feats"][batch_idx, :batch_max_len].to(self.device),
                    mask=batch_mask,
                    bwd_mult_counts=struct_data["bwd_mult_counts"][batch_idx, :batch_max_len].to(self.device),
                    bwd_step_feats=struct_data["bwd_step_feats"][batch_idx, :batch_max_len].to(self.device),
                )

                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                batch_surprises = torch.zeros(len(batch_idx), device=self.device)

                for i in range(num_attrs):
                    logits_i = out["attr_logits"][i]
                    ce_i = F.cross_entropy(logits_i.transpose(1, 2), xs_batch[i], reduction="none")
                    total_loss = total_loss + (ce_i * w_batch)[valid_eval].mean()

                    if self.use_mad:
                        with torch.no_grad():
                            probs_i = F.softmax(logits_i, dim=-1)
                            ent_i = -(probs_i * torch.log(probs_i.clamp(min=1e-9))).sum(dim=-1)
                            net_surprise = F.relu(ce_i - 0.5 * ent_i) * valid_eval.float()
                            denom = valid_eval.float().sum(dim=1).clamp(min=1.0)
                            batch_surprises = batch_surprises + (net_surprise.sum(dim=1) / denom) / num_attrs

                ce_bwd = F.cross_entropy(out["logits_act_bwd"].transpose(1, 2), xs_batch[0], reduction="none")
                total_loss = total_loss + 0.3 * (ce_bwd * w_batch)[valid_eval].mean()

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()

                if self.use_mad:
                    with torch.no_grad():
                        idx_t = torch.tensor(batch_idx, dtype=torch.long, device=self.device)
                        if epoch == 0:
                            ema_trace_surprise[idx_t] = batch_surprises
                        else:
                            ema_trace_surprise[idx_t] = 0.8 * ema_trace_surprise[idx_t] + 0.2 * batch_surprises

                train_loss += total_loss.item()
                train_batches += 1

            scheduler.step()

            if self.use_mad and (epoch + 1 >= warmup_epochs):
                with torch.no_grad():
                    median_surp = torch.median(ema_trace_surprise)
                    mad = torch.median((ema_trace_surprise - median_surp).abs()).clamp(min=1e-4)
                    excess = F.relu(ema_trace_surprise - (median_surp + 1.5 * mad))
                    sample_weights = torch.exp(-excess / (2.0 * mad)).clamp(min=0.25, max=1.0)

            if self.verbose:
                print(f"[Epoch {epoch + 1:2d}/{n_epochs}] [loss: {train_loss / max(train_batches, 1):.4f}]")

        if torch.cuda.is_available():
            self.peak_vram_mb = max(self.peak_vram_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))
        return self

    @staticmethod
    def _compute_tail_score(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        obs_prob = probs.gather(2, targets.unsqueeze(-1))
        greater_mask = (probs > obs_prob).float()
        tail_sum = (probs * greater_mask).sum(dim=-1)
        comp_prob = (1.0 - obs_prob.squeeze(-1)).clamp(0.0, 1.0)
        return 0.85 * tail_sum + 0.15 * comp_prob

    @staticmethod
    def align_control_flow_spans(
        s_fwd_np: np.ndarray,
        p_fwd_np: np.ndarray,
        dfg_prob_np: np.ndarray,
        acts_np: np.ndarray,
        case_lens: np.ndarray,
        r_max: int = 3,
        entry_th: float = 0.40,
        clean_th: float = 0.35,
        dfg_th: float = 0.15,
    ) -> np.ndarray:
        batch_size, _ = s_fwd_np.shape
        aligned = s_fwd_np.copy()

        for batch_idx in range(batch_size):
            trace_len = int(case_lens[batch_idx])
            if trace_len <= 2:
                continue
            seq = acts_np[batch_idx, :trace_len]
            scores = aligned[batch_idx, :trace_len].copy()
            t0 = 1
            while t0 < trace_len - 1:
                if scores[t0] > entry_th:
                    matched_span_len = 0
                    resumption_surp = 1.0
                    dist_t0 = p_fwd_np[batch_idx, t0]

                    for span_len in range(1, r_max + 1):
                        t_exit = t0 + span_len
                        if t_exit >= trace_len:
                            break
                        next_is_clean = (t_exit + 1 >= trace_len) or (scores[t_exit + 1] < clean_th)
                        if scores[t_exit] > entry_th and next_is_clean:
                            act_exit = int(seq[t_exit])
                            p_obs = dist_t0[act_exit]
                            tail_score = float(dist_t0[dist_t0 > p_obs].sum())
                            resumed_surprise = 0.85 * tail_score + 0.15 * float(1.0 - p_obs)

                            max_dfg_bridge = 0.0
                            for src_pos in range(max(0, t0 - 1), t_exit - 1):
                                src_act = int(seq[src_pos])
                                if src_act < dfg_prob_np.shape[0] and act_exit < dfg_prob_np.shape[1]:
                                    max_dfg_bridge = max(max_dfg_bridge, float(dfg_prob_np[src_act, act_exit]))

                            if (resumed_surprise < clean_th and resumed_surprise < scores[t_exit] * 0.5) or (
                                max_dfg_bridge > dfg_th
                            ):
                                matched_span_len = span_len
                                resumption_surp = min(resumed_surprise, 1.0 - max_dfg_bridge)
                                break

                    if matched_span_len > 0:
                        t_exit = t0 + matched_span_len
                        span_score = max(scores[t0], scores[t_exit])
                        for pos in range(t0, t_exit):
                            scores[pos] = max(scores[pos], span_score)
                        scores[t_exit] = min(resumption_surp, 0.10)
                        t0 = t_exit + 1
                        continue
                t0 += 1

            aligned[batch_idx, :trace_len] = scores
        return aligned

    def detect_with_raw(self, dataset):
        self.model.eval()
        if self._cached_dataset_id == id(dataset) and self._cached_struct is not None:
            struct_data = self._cached_struct
        else:
            struct_data = self._extract_process_structural_features(dataset, priors=self._trained_priors)

        num_traces = len(dataset)
        max_seq_len = dataset.max_len
        num_attrs = len(dataset.attribute_dims)
        case_lens = np.asarray(dataset.case_lens, dtype=np.int64)
        feature_tensors = [torch.LongTensor(dataset.features[i]) for i in range(num_attrs)]
        act_counts_np = struct_data["act_counts_np"]
        dfg_prob_np = struct_data["dfg_prob_np"]
        n_train = int(struct_data["n_train"])

        attr_scores_all = np.zeros((num_traces, max_seq_len, num_attrs), dtype=np.float32)
        raw_cf_scores_all = np.zeros((num_traces, max_seq_len), dtype=np.float32)
        term_surprise_all = np.zeros(num_traces, dtype=np.float32)

        with torch.no_grad():
            iterator = tqdm(range(0, num_traces, self.batch_size), leave=False) if self.verbose else range(0, num_traces, self.batch_size)
            for start_idx in iterator:
                end_idx = min(start_idx + self.batch_size, num_traces)
                batch_idx = list(range(start_idx, end_idx))

                batch_mask_full = struct_data["mask"][batch_idx].to(self.device)
                batch_max_len = max(int((~batch_mask_full).sum(dim=1).max().item()), 2) if self.infer_trim else max_seq_len

                batch_mask = batch_mask_full[:, :batch_max_len]
                valid_mask = ~batch_mask
                xs_batch = [feature_tensors[i][batch_idx, :batch_max_len].to(self.device) for i in range(num_attrs)]

                out = self.model(
                    xs_list=xs_batch,
                    pos_indices=struct_data["pos_indices"][batch_idx, :batch_max_len].to(self.device),
                    mult_counts=struct_data["mult_counts"][batch_idx, :batch_max_len].to(self.device),
                    step_feats=struct_data["step_feats"][batch_idx, :batch_max_len].to(self.device),
                    mask=batch_mask,
                    bwd_mult_counts=struct_data["bwd_mult_counts"][batch_idx, :batch_max_len].to(self.device),
                    bwd_step_feats=struct_data["bwd_step_feats"][batch_idx, :batch_max_len].to(self.device),
                )

                p_fwd = F.softmax(out["logits_act_fwd"], dim=-1)
                s_fwd_np = (self._compute_tail_score(p_fwd, xs_batch[0]) * valid_mask.float()).cpu().numpy()
                p_fwd_np = p_fwd.cpu().numpy()
                acts_np = xs_batch[0].cpu().numpy()
                lens_b = case_lens[batch_idx]

                s_fwd_np[:, 0] = 0.0
                raw_cf_scores_all[start_idx:end_idx, :batch_max_len] = np.clip(s_fwd_np, 0.0, 1.0)

                if self.use_psra:
                    aligned_act_scores = self.align_control_flow_spans(
                        s_fwd_np, p_fwd_np, dfg_prob_np, acts_np, lens_b,
                        r_max=self.psra_r_max, entry_th=self.psra_entry_th,
                        clean_th=self.psra_clean_th, dfg_th=self.psra_dfg_th,
                    )
                else:
                    aligned_act_scores = s_fwd_np.copy()

                for local_idx, case_idx in enumerate(batch_idx):
                    trace_len = int(lens_b[local_idx])
                    aligned_act_scores[local_idx, 0] = 0.0
                    if trace_len >= 2:
                        term_surprise_all[case_idx] = aligned_act_scores[local_idx, trace_len - 1]
                        aligned_act_scores[local_idx, trace_len - 1 :] = 0.0

                attr_scores_all[start_idx:end_idx, :batch_max_len, 0] = np.clip(aligned_act_scores, 0.0, 1.0)

                p_bwd = F.softmax(out["logits_act_bwd"], dim=-1)
                s_bwd_np = (self._compute_tail_score(p_bwd, xs_batch[0]) * valid_mask.float()).cpu().numpy()

                for i in range(1, num_attrs):
                    p_attr_i = F.softmax(out["attr_logits"][i], dim=-1)
                    s_attr_np = (self._compute_tail_score(p_attr_i, xs_batch[i]) * valid_mask.float()).cpu().numpy()

                    for local_idx, trace_len in enumerate(lens_b):
                        trace_len = int(trace_len)
                        s_attr_np[local_idx, 0] = 0.0
                        if trace_len >= 1:
                            s_attr_np[local_idx, trace_len - 1 :] = 0.0
                        for t in range(1, trace_len - 1):
                            act_id = int(acts_np[local_idx, t])
                            is_rare_act = (act_id >= len(act_counts_np)) or (act_counts_np[act_id] < 0.03 * n_train)
                            if is_rare_act and aligned_act_scores[local_idx, t] > 0.7 and s_bwd_np[local_idx, t] > 0.7:
                                s_attr_np[local_idx, t] = max(s_attr_np[local_idx, t], 0.90 * aligned_act_scores[local_idx, t])

                    attr_scores_all[start_idx:end_idx, :batch_max_len, i] = np.clip(s_attr_np, 0.0, 1.0)

        if torch.cuda.is_available():
            self.peak_vram_mb = max(self.peak_vram_mb, torch.cuda.max_memory_allocated() / (1024 ** 2))

        event_scores = attr_scores_all.max(axis=2)
        trace_scores = np.maximum(event_scores.max(axis=1), 0.9 * term_surprise_all)
        return trace_scores, event_scores, attr_scores_all, raw_cf_scores_all

    def detect(self, dataset):
        trace_scores, event_scores, attr_scores, _ = self.detect_with_raw(dataset)
        return trace_scores, event_scores, attr_scores
