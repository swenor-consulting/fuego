"""Text-only, one-rank forward from the official V4.1 inference recipe.

Checkpoint tensors are read on demand. Only the current projection (or expert)
needs decoding, even when several sequences share the same layer pass.
"""

import json
import math
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ds1214_reference_math import act4, act8, decode_e8m0, decode_weight, rms, rope_freqs, rotate


# Official engram.py's PCG64(10007 * layer) outputs for the 1017/1214
# tokenizer (99,092 normalized IDs, 4-grams). Not the hash table contents.
_HASH_MULTIPLIERS = {
    1: (76632096046245, 4839876093313, 35959672319349, 73987337458391),
    14: (67716810739261, 51510806800915, 30921347202721, 82619226485591),
}
_BF16 = torch.bfloat16


def _next_prime(start, used):
    n = max(2, start + 1)
    while n in used or any(n % d == 0 for d in range(2, math.isqrt(n) + 1)):
        n += 1
    return n


def engram_layout(cfg):
    """The head primes are unique across layers and n-gram sizes, offsets per layer."""
    used = set()
    layers = cfg['engram_layer_ids']
    if len(layers) != len(cfg['engram_num_embeddings']):
        raise ValueError('Engram layer and table counts differ')
    if (cfg['engram_compressed_vocab_size'], cfg['engram_max_ngram_size']) != (99092, 4):
        raise ValueError('unsupported Engram hash multiplier geometry')
    result = {}
    for layer, rows in zip(layers, cfg['engram_num_embeddings']):
        first = cfg['engram_vocab_size'] - 1
        primes = []
        for _ in range(3):
            prime = first
            for _ in range(cfg['engram_n_heads']):
                prime = _next_prime(prime, used)
                used.add(prime)
                primes.append(prime)
        offsets, count = [], 0
        for prime in primes:
            offsets.append(count)
            count += prime
        if count != rows:
            raise ValueError(f'Engram bucket sizes do not fill table at layer {layer}')
        result[layer] = (torch.tensor(_HASH_MULTIPLIERS[layer]), torch.tensor(primes), torch.tensor(offsets))
    return result


def engram_ids(ids, token_map, pad_id, layout):
    """Text path: signed int64 wraparound products, Euclidean buckets."""
    weights, primes, offsets = layout
    ids = token_map[ids]
    context = F.pad(ids, (len(weights) - 1, 0), value=pad_id).unfold(0, len(weights), 1).flip(-1)
    prods = context * weights
    n = len(primes) // (len(weights) - 1)
    current, hashes = prods[:, 0], []
    for i in range(1, len(weights)):
        current = current ^ prods[:, i]
        hashes.append(current[:, None] % primes[(i-1)*n:i*n])
    return torch.cat(hashes, dim=-1) + offsets


def _hc_mixes(x, weight, scale, base, eps, iters, floor):
    m = x.size(-2)
    flat = x.flatten(-2).float()
    v = F.linear(flat, weight.float()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    pre, post, comb = [(part * scale[i] + bias) for i, (part, bias) in enumerate(zip(
        v.split((m, m, m*m), dim=-1), base.split((m, m, m*m))))]
    comb = comb.unflatten(-1, (m, m)).softmax(dim=-1) + floor
    comb = comb / (comb.sum(dim=-2, keepdim=True) + floor)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + floor)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + floor)
    return pre.sigmoid() + floor, 2 * post.sigmoid(), comb


def _hc_pre(h, pre):
    return (h.float() * pre.unsqueeze(-1)).sum(-2).to(_BF16)


def _hc_post(x, residual, post, comb):
    mixed = (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(-3)
    return (post.unsqueeze(-1) * x.unsqueeze(-2) + mixed).to(_BF16)


def _window_indices(length, window, device):
    p = torch.arange(length, device=device)[:, None]
    indices = (p - window + 1).clamp_min(0) + torch.arange(min(length, window), device=device)
    return indices.masked_fill(indices > p, -1)


def _candidate_mask(scores, visible, blocks, size):
    width = scores.size(-1)
    block_scores = F.pad(scores, (0, -width % size), value=-torch.inf).unflatten(-1, (-1, size)).amax(-1)
    block_scores.masked_fill_(torch.arange(block_scores.size(-1), device=scores.device) == (visible - 1) // size, torch.inf)
    best = block_scores.topk(min(blocks, block_scores.size(-1)), dim=-1)
    keep = torch.zeros_like(block_scores, dtype=torch.bool).scatter_(-1, best.indices, best.values > -torch.inf)
    return keep.repeat_interleave(size, dim=-1)[:, :width]


def sparse_attention(q, kv, sink, indices):
    """Online FP32 softmax; exactly the BF16 numerator cut and 64-key tiles."""
    q = q.float()
    out = torch.empty_like(q, dtype=_BF16)
    for first in range(0, q.size(0), 32):
        block_q = q[first:first+32]
        block_ids = indices[first:first+32]
        maximum = q.new_full((*block_q.shape[:2], 1), -1e30)
        denom = torch.zeros_like(maximum)
        acc = torch.zeros_like(block_q)
        for ids in block_ids.split(64, dim=-1):
            valid = ids >= 0
            keys = kv[ids.clamp_min(0)].float().masked_fill_(~valid.unsqueeze(-1), 0)
            logits = torch.bmm(block_q, keys.transpose(1, 2)) * (q.size(-1) ** -0.5)
            logits.masked_fill_(~valid[:, None, :], -torch.inf)
            next_max = torch.maximum(maximum, logits.amax(-1, keepdim=True))
            rescale = (maximum - next_max).exp()
            numer = (logits - next_max).exp()
            denom = denom * rescale + numer.sum(-1, keepdim=True)
            acc = acc * rescale + torch.bmm(numer.to(_BF16).float(), keys)
            maximum = next_max
        denom += (sink[None, :, None] - maximum).exp()
        out[first:first+32] = acc / denom
    return out


def quantized_linear(x, weight, scale, activation_rounding=True):
    w = decode_weight(weight, scale)
    x = act8(x, activation_rounding)
    # FP8/FP4 kernels accumulate one scaled 32-wide dot at a time (kernel.py).
    # UE8M0 multiplication commutes with the dot on normal FP32 values. Keep
    # the inter-block FP32 additions separate, then apply the one BF16 cut.
    acc = F.linear(x[..., :32], w[:, :32])
    for first in range(32, x.size(-1), 32):
        acc.add_(F.linear(x[..., first:first+32], w[:, first:first+32]))
    return acc.to(_BF16)


@dataclass
class _Sequence:
    ids: torch.Tensor   # CPU IDs for sparse Engram reads
    length: int
    window: torch.Tensor
    compressed: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    selected: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


class Reference:
    def __init__(self, checkpoint, config, device, activation_rounding=True, token_map=None):
        self.ckpt = checkpoint
        self.cfg = config
        self.device = torch.device(device)
        self.rounding = activation_rounding
        self.eps = config['norm_eps']
        # Never let TF32 replace the recipe's FP32 contractions on CUDA.
        torch.set_float32_matmul_precision('highest')
        self.engram = engram_layout(config) if config.get('engram_layer_ids') else {}
        if self.engram:
            pad_id = config['engram_pad_id']
            if token_map is None:
                from export_engram_token_map import build_token_map
                lookup = build_token_map((checkpoint.directory / 'tokenizer.json').read_bytes(), {
                    'vocab_size': config['vocab_size'],
                    'engram_compressed_vocab_size': config['engram_compressed_vocab_size'],
                    'engram_pad_token_id': pad_id,
                })['token_map']
            else:
                with open(token_map, encoding='utf-8') as f:
                    data = json.load(f)
                lookup = data.get('token_map') if isinstance(data, dict) else None
                vocab = config['engram_compressed_vocab_size']
                if (not isinstance(lookup, list) or len(lookup) != config['vocab_size']
                        or any(type(token) is not int or not 0 <= token < vocab for token in lookup)
                        or len(set(lookup)) != vocab):
                    raise ValueError('Engram token map does not match the checkpoint configuration')
            self.lookup = torch.tensor(lookup, dtype=torch.int64)
            self.pad = lookup[pad_id]

    def _weight(self, name):
        return self.ckpt.get(name).to(self.device)

    def _decoded(self, name):
        return decode_weight(self._weight(name + '.weight'), self._weight(name + '.scale'))

    def _qlinear(self, name, x):
        return quantized_linear(x, self._weight(name + '.weight'), self._weight(name + '.scale'), self.rounding)

    def _linear(self, name, x, dtype=_BF16):
        return F.linear(x.float(), self._weight(name + '.weight').float()).to(dtype)

    def _rms(self, name, x):
        return rms(x, self._weight(name + '.weight'), self.eps)

    def _hc(self, prefix, h):
        return _hc_mixes(h, *(self._weight(f'{prefix}_{part}') for part in ('fn', 'scale', 'base')),
                         self.eps, self.cfg['hc_sinkhorn_iters'], self.cfg['hc_eps'])

    def _engram(self, prefix, h, seq, layer):
        emb = prefix + '.embed'
        ids = engram_ids(seq.ids, self.lookup, self.pad, self.engram[layer])
        unique, gather = ids.flatten().unique(sorted=True, return_inverse=True)
        row_ids = unique.tolist()
        values = self.ckpt.rows(emb + '.weight', row_ids).to(self.device).float()
        scales = decode_e8m0(self.ckpt.rows(emb + '.scale', row_ids).to(self.device)).unsqueeze(-1)
        rows = (values.unflatten(-1, (-1, 32)) * scales).flatten(-2).to(_BF16)
        kv = self._engram_wkv(prefix + '.wkv', rows[gather.to(self.device)].reshape(seq.length, -1))
        key, value = kv.split([h.size(-2) * h.size(-1), h.size(-1)], dim=-1)
        key = key.float().unflatten(-1, h.shape[-2:])
        h = h.float()
        weight = self._weight(prefix + '.q_weight').float() * self._weight(prefix + '.k_weight').float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * h.size(-1)**-0.5
        gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(_BF16)

    def _engram_wkv(self, name, x):
        return self._qlinear(name, x)

    def _compress(self, prefix, x, ratio):
        if ratio == 1:
            return self._rms(prefix + '.norm', self._linear(prefix + '.wkv', x))
        kv = self._linear(prefix + '.wkv', x, torch.float32)
        gate = self._linear(prefix + '.wgate', x, torch.float32)
        stop = x.size(0) - x.size(0) % ratio
        v = kv[:stop].unflatten(0, (stop // ratio, ratio))
        p = gate[:stop].unflatten(0, (stop // ratio, ratio)).softmax(dim=1)
        return self._rms(prefix + '.norm', (v * p).sum(dim=1).to(_BF16))

    def _index(self, seq, layer, q, weights, ratio):
        c = self.cfg
        count = seq.index_k.size(0)
        k = min(c['index_topk'], count)
        if not k:
            seq.selected = torch.empty((seq.length, 0), dtype=torch.long, device=self.device)
            return
        keep = []
        key = seq.index_k.float()
        best = []
        candidate_layer = c['candidate_source_layer']
        cols = torch.arange(count, device=self.device)
        weight_scale = c['index_head_dim']**-0.5 * c['index_n_heads']**-0.5
        for first in range(0, seq.length, 32):
            last = min(seq.length, first+32)
            visible = torch.arange(first+1, last+1, device=self.device)[:, None] // ratio
            # Match the three distinct BF16 boundaries in the official indexer.
            dot = (q[first:last].float() @ key.T).to(_BF16).relu_()
            w = (weights[first:last] * weight_scale).unsqueeze(-1)
            scores = (dot * w).sum(dim=1)
            scores.masked_fill_(cols >= visible, -torch.inf)
            if layer == candidate_layer:
                keep.append(_candidate_mask(scores, visible, c['candidate_topk_blocks'], c['candidate_block_size']))
            elif 0 <= candidate_layer < layer:
                scores.masked_fill_(~seq.candidates[first:last], -torch.inf)
            which = scores.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
            best.append(which.masked_fill(which >= visible, -1))
        if layer == candidate_layer:
            seq.candidates = torch.cat(keep)
        seq.selected = torch.cat(best)

    def _attention(self, prefix, layer, x, seq, freqs):
        c = self.cfg
        ratio = c['compress_ratios'][layer]
        qr = self._rms(prefix + '.q_norm', self._qlinear(prefix + '.wq_a', x))
        q = self._qlinear(prefix + '.wq_b', qr).unflatten(-1, (c['n_heads'], c['head_dim']))
        kv = self._rms(prefix + '.kv_norm', self._qlinear(prefix + '.wkv', x))
        owns_k = ratio and layer in c['kv_source_layers']
        is_index_source = ratio and layer in c['index_source_layers']
        idx_prefix = prefix + '.indexer'
        if owns_k:
            latent = self._compress(prefix + '.compressor', x, ratio)
            key = self._rms(idx_prefix + '.k_norm', self._linear(idx_prefix + '.wk', latent))
            f = freqs[::ratio][:latent.size(0)]
            seq.index_k = act4(rotate(key, f), 32, e4m3=False, enabled=self.rounding)
            seq.compressed = act4(rotate(latent, f), 16, e4m3=True, enabled=self.rounding)
        local_q = rotate(q, freqs)
        local_kv = act8(rotate(kv, freqs), self.rounding).to(_BF16)
        ids = seq.window
        if ratio:
            if is_index_source:
                iq = self._qlinear(idx_prefix + '.wq_b', qr).unflatten(-1, (c['index_n_heads'], c['index_head_dim']))
                w = self._linear(idx_prefix + '.weights_proj', x)
                local_iq = act4(rotate(iq, freqs), 32, e4m3=False, enabled=self.rounding)
                self._index(seq, layer, local_iq, w, ratio)
            cmp_ids = torch.where(seq.selected >= 0, seq.selected + seq.length, -1)
            ids = torch.cat((ids, cmp_ids), dim=-1)
            local_kv = torch.cat((local_kv, seq.compressed))
        sink = self._weight(prefix + '.attn_sink').float()
        o = sparse_attention(local_q, local_kv, sink, ids)
        grouped = rotate(o, freqs, inverse=True).reshape(x.size(0), c['o_groups'], -1)
        grouped = act8(grouped, self.rounding).to(_BF16)
        a = self._decoded(prefix + '.wo_a').to(_BF16).reshape(c['o_groups'], c['o_lora_rank'], -1)
        low = torch.einsum('tgd,grd->tgr', grouped.float(), a.float()).to(_BF16)
        return self._qlinear(prefix + '.wo_b', low.flatten(-2))

    def _expert(self, prefix, x, weight=None):
        gate = self._qlinear(prefix + '.w1', x).float()
        up = self._qlinear(prefix + '.w3', x).float()
        limit = self.cfg['swiglu_limit']
        if limit > 0:
            gate.clamp_max_(limit)
            up.clamp_(-limit, limit)
        mid = F.silu(gate) * up
        if weight is not None:
            mid.mul_(weight)
        return self._qlinear(prefix + '.w2', mid.to(_BF16))

    def _ffn(self, prefix, x):
        c = self.cfg
        gate = prefix + '.gate'
        scores = self._linear(gate, x, torch.float32) / c.get('gate_temp', 1.0)
        match c['score_func']:
            case 'sqrtsoftplus': scores = F.softplus(scores).sqrt()
            case 'sigmoid': scores = scores.sigmoid()
            case 'softmax': scores = scores.softmax(-1)
            case _: raise ValueError('unsupported router score function')
        k = c['n_activated_experts']
        ids = (scores + self._weight(gate + '.bias').float()).topk(k, dim=-1).indices
        weights = scores.gather(1, ids)
        if c.get('norm_topk_prob', True) and k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights *= c['route_scale']
        routed = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(ids.flatten(), minlength=c['n_routed_experts']).tolist()
        for expert, count in enumerate(counts):
            if count:
                row, rank = torch.where(ids == expert)
                routed[row] += self._expert(f'{prefix}.experts.{expert}', x[row], weights[row, rank, None]).float()
        routed += self._expert(prefix + '.shared_experts', x).float()
        return routed.to(_BF16)

    def _block(self, layer, h, pre, seq, freqs):
        prefix = f'layers.{layer}'
        if layer in self.engram:
            h = self._engram(prefix + '.engram', h, seq, layer)
        attn_pre, post, comb = self._hc(prefix + '.hc_attn', h)
        x = self._rms(prefix + '.attn_norm', _hc_pre(h, pre))
        x = self._attention(prefix + '.attn', layer, x, seq, freqs)
        h = _hc_post(x, h, post, comb)
        pre, post, comb = self._hc(prefix + '.hc_ffn', h)
        x = self._rms(prefix + '.ffn_norm', _hc_pre(h, attn_pre))
        return _hc_post(self._ffn(prefix + '.ffn', x), h, post, comb), pre

    def _head_input(self, h, pre, norm):
        return rms(_hc_pre(h, pre), norm, self.eps)

    @torch.inference_mode()
    def score_many(self, token_lists, *, layers=False, positions=(), hidden_sequence=None):
        if not token_lists:
            raise ValueError('expected at least one sequence')
        c = self.cfg
        sequences, states = [], []
        freqs = {}
        cuda = self.device.type == 'cuda'
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        for number, tokens in enumerate(token_lists):
            t = len(tokens)
            if not t or any(type(i) is not int or not 0 <= i < c['vocab_size'] for i in tokens):
                raise ValueError('expected nonempty sequences of in-vocabulary token IDs')
            if (hidden_sequence is None or hidden_sequence == number) and any(not 0 <= p < t for p in positions):
                raise ValueError('hidden position is outside an input sequence')
            ids = torch.tensor(tokens)
            sequences.append(_Sequence(ids, t, _window_indices(t, c['window_size'], self.device)))
            if t not in freqs:
                freqs[t] = tuple(rope_freqs(c, t, cmp, self.device) for cmp in (False, True))
        with self.ckpt.layer():
            for seq in sequences:
                unique, inv = seq.ids.unique(sorted=True, return_inverse=True)
                embedding = self.ckpt.rows('embed.weight', unique.tolist()).to(self.device)
                h = embedding[inv.to(self.device)].unsqueeze(1).expand(-1, c['hc_mult'], -1)
                del embedding
                pre = torch.zeros((seq.length, c['hc_mult']), dtype=torch.float32, device=self.device)
                pre[:, 0] = 1
                states.append((h, pre))
        norms = [[] for _ in sequences]
        hidden = [[] for _ in sequences]
        total = sum(seq.length for seq in sequences)
        score_started = time.monotonic()
        for layer in range(c['n_layers']):
            started = time.monotonic()
            compressed = c['compress_ratios'][layer] > 0
            # Share checkpoint mappings, never a token/expert GEMM across cases.
            with self.ckpt.layer():
                for i, seq in enumerate(sequences):
                    h, pre = self._block(layer, *states[i], seq, freqs[seq.length][compressed])
                    states[i] = h, pre
                    if layers:
                        norms[i].append(h.float().flatten(-2).norm(dim=-1).tolist())
                    if positions and (hidden_sequence is None or hidden_sequence == i):
                        hidden[i].append(h[list(positions)].cpu())
            if cuda:
                torch.cuda.synchronize(self.device)
            print(f'layer {layer+1}/{c["n_layers"]}: {total} tokens, {time.monotonic()-started:.2f} s',
                  file=sys.stderr, flush=True)
            if layer == 2:
                forecast = (time.monotonic() - score_started) * c['n_layers'] / (3 * 60)
                note = ' (>60 minutes; continuing)' if forecast > 60 else ''
                print(f'first-three-layer estimate: {forecast:.1f} minutes{note}', file=sys.stderr, flush=True)

        with self.ckpt.layer():
            norm = self._weight('norm.weight')
            head = self._weight('head.weight').float()
        result = []
        for i, seq in enumerate(sequences):
            h, pre = states[i]
            h = self._head_input(h, pre, norm)
            logprobs, best = [None], [None]
            for first in range(0, seq.length-1, 32):
                last = min(seq.length-1, first+32)
                logits = F.linear(h[first:last].float(), head)
                lp = logits.log_softmax(dim=-1)
                targets = seq.ids[first+1:last+1].to(self.device)
                logprobs.extend(lp.gather(1, targets[:, None]).squeeze(1).tolist())
                values, top_ids = lp.topk(min(5, c['vocab_size']), dim=-1)
                best.extend([{'token_id': ident, 'logprob': value} for ident, value in zip(row_ids, row_values)]
                            for row_ids, row_values in zip(top_ids.tolist(), values.tolist()))
            record = {'tokens': seq.ids.tolist(), 'logprobs': logprobs, 'top5': best}
            if layers:
                record['layer_norms'] = norms[i]
            if hidden[i]:
                record['hidden'] = torch.stack(hidden[i])
            result.append(record)
        if cuda:
            print(f'CUDA peak allocated {torch.cuda.max_memory_allocated(self.device)/(1<<20):.0f} MiB, '
                  f'peak reserved {torch.cuda.max_memory_reserved(self.device)/(1<<20):.0f} MiB',
                  file=sys.stderr, flush=True)
        return result

    def score(self, token_ids, *, layers=False, positions=()):
        return self.score_many([token_ids], layers=layers, positions=positions)[0]
