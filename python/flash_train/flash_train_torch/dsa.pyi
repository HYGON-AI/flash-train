from enum import Enum

import torch

class CompressedLayout(Enum):
    """Where a compressed group's physical row comes from: from the group's number within its sequence, mapped
    through seq_to_rank_row to the row of a rank-major block (RANK_MAJOR) or taken as the row of a sequence-major
    block (SEQUENCE_MAJOR); with PHYSICAL the entries of compressed_topk are such rows already."""

    RANK_MAJOR = 0
    SEQUENCE_MAJOR = 1
    PHYSICAL = 2

def indexer_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    *,
    scale: float,
    ratio: int,
    cu_seqlens_q: torch.Tensor | None = ...,
    cu_seqlens_kv: torch.Tensor | None = ...,
    max_seqlen_kv: int | None = ...,
    q_causal_offsets: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """The indexer's logits for every key up to the compressed-KV causal limit.

    q is [B,Sq,Hq,D], k is [B,Sk,1,D] and w the per-head weights [B,Sq,Hq]. Returns the FP32 scores [B,Sq,Sk], whose
    entry [b,t,s] is the sum over heads of w[b,t,h] * relu(scale * dot(q[b,t,h], k[b,s,0])) for the keys s <
    (t+1)//ratio, and -inf for the others. q, k and w are bf16, fp16 or fp32.

    With a packed batch q is [Tq,Hq,D], k is [Tk,1,D] and w is [Tq,Hq], and the call takes the int32 prefixes
    cu_seqlens_q and cu_seqlens_kv [B+1] and max_seqlen_kv, the width of a score row. A query at local position p of
    sequence b sees the keys s < min(len_kv_b, (offset+p+1)//ratio), where len_kv_b is the sequence's entry count in
    cu_seqlens_kv and offset its entry of the int32 q_causal_offsets [B], zero when q_causal_offsets is omitted.
    Returns [Tq,max_seqlen_kv], with -inf in the invisible columns.
    """
    ...

def dense_indexer_score(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    *,
    scale: float,
    ratio: int,
    cu_seqlens_q: torch.Tensor | None = ...,
    cu_seqlens_kv: torch.Tensor | None = ...,
    max_seqlen_kv: int | None = ...,
    q_causal_offsets: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scores of indexer_forward and their log-sum-exp over the visible keys.

    The inputs are those of indexer_forward, dense or packed. Returns the FP32 scores [B,Sq,Sk] and the FP32 denom
    [B,Sq], the log-sum-exp of each row's visible scores; packed, [Tq,max_seqlen_kv] and [Tq].
    """
    ...

def dense_attention_score(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    ratio: int,
    cu_seqlens_q: torch.Tensor | None = ...,
    cu_seqlens_kv: torch.Tensor | None = ...,
    max_seqlen_kv: int | None = ...,
    q_causal_offsets: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention's weights over every key up to the compressed-KV causal limit, before their normalization.

    q is [B,Sq,Hq,D], k is [B,Sk,1,D] and lse the FP32 [B,Sq,Hq] log-sum-exp of the forward attention. Returns the
    FP32 out [B,Sq,Sk]: entry [b,t,s] is the sum over heads of exp(scale * dot(q[b,t,h], k[b,s,0]) - lse[b,t,h]) for the
    keys s < (t+1)//ratio and -inf for the others; and the FP32 denom [B,Sq], each row's sum over its visible keys.
    The packed form is that of indexer_forward, with lse [Tq,Hq], out [Tq,max_seqlen_kv] and denom [Tq].
    """
    ...

def indexer_backward_dense(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    attn_score: torch.Tensor,
    attn_l1norm: torch.Tensor,
    index_score: torch.Tensor,
    index_lse: torch.Tensor,
    *,
    scale: float,
    ratio: int,
    loss_coeff: float = ...,
    grad_loss: float | torch.Tensor = ...,
    cu_seqlens_q: torch.Tensor | None = ...,
    cu_seqlens_k: torch.Tensor | None = ...,
    q_causal_offsets: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of the KL divergence from the attention to the indexer over every visible key.

    index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D]; attn_score and attn_l1norm are the outputs of
    dense_attention_score, index_score and index_lse those of dense_indexer_score, all FP32. The loss is the mean over
    the B*Sq queries of the KL divergence from attn_score/(attn_l1norm+1e-10) to the indexer's softmax of index_score,
    times loss_coeff. index_score is overwritten with its gradient and returned first; d_index_q, d_weights and
    d_index_k follow, shaped like their inputs. grad_loss multiplies every gradient: a number, or a tensor holding one
    element; an FP32 tensor on the device is read on the stream.

    With a packed batch index_q is [Tq,H,D], weights [Tq,H], index_k [Tk,D], attn_score and index_score [Tq,W], the
    two norms [Tq], and the call takes the int32 cu_seqlens_q and cu_seqlens_k [B+1] and the int32 q_causal_offsets
    [B] as indexer_forward does.
    """
    ...

def indexer_topk(
    scores: torch.Tensor,
    *,
    top_k: int,
    seq_lens: torch.Tensor | None = ...,
    next_n: int = ...,
    cu_seqlens_q: torch.Tensor | None = ...,
    cu_seqlens_kv: torch.Tensor | None = ...,
    ratio: int | None = ...,
    q_causal_offsets: torch.Tensor | None = ...,
    order_values: bool = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The top_k largest scores of every row within the row's visible prefix.

    scores is FP32 [rows,columns]. seq_lens is the int32 vector whose entry row//next_n is the key count of the row's
    block of next_n rows; the row that is i-th in its block sees all but the last next_n - 1 - i of them, and next_n is
    1 when omitted. For a packed batch pass the int32 cu_seqlens_q and cu_seqlens_kv [B+1] and ratio instead: a query
    at local position p of sequence b sees min(len_kv_b, (offset+p+1)//ratio) keys, with the int32 q_causal_offsets [B]
    as in indexer_forward, and the returned indices count from the sequence's start.

    Returns the int32 indices [rows,top_k] and the FP32 values [rows,top_k] in descending order; a slot beyond the
    visible prefix is -1 and -inf. With order_values=False the values are not returned and the order within a row is
    unspecified.
    """
    ...

def compactify(indices: torch.Tensor, *, stream: torch.cuda.Stream | None = ...) -> tuple[torch.Tensor, torch.Tensor]:
    """The valid entries of every row of indices, packed to the front.

    indices is int32 [rows,topk]; an entry is valid when it is at least zero. Returns the int32 output [rows,topk],
    whose first topk_length[row] entries are the row's valid entries in their order, and the int32 topk_length [rows].
    The rest of output is not written.
    """
    ...

def sparse_indexer_predict(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    topk_indices_global: bool = ...,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """The indexer's distribution over the selected keys.

    q is [B,Sq,Hq,D], k is [B,Sk,D], w is [B,Sq,Hq] and topk_indices the int32 [B,Sq,K] selection. Returns the FP32
    predict [B,Sq,K]: for each row the softmax over its selected entries of the indexer logits, the sum over heads of
    w * relu(scale * dot(q, k)). topk_indices_global=True when the indices are row ids of the flattened batch, not ids
    within the batch entry.
    """
    ...

def sparse_attention_target(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    topk_indices_global: bool = ...,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """The attention's distribution over the selected keys, recomputed from the forward's lse.

    q is [B,Sq,Hq,D], k is [B,Sk,D], lse is the FP32 [B,Sq,Hq] log-sum-exp of the forward attention and topk_indices
    the int32 [B,Sq,K] selection. Returns the FP32 target [B,Sq,K]: for each row the sum over heads of
    exp(scale * dot(q, k) - lse) over each selected entry, normalized over the row's selected entries.
    topk_indices_global=True when the indices are row ids of the flattened batch.
    """
    ...

def indexer_backward_sparse(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_k: torch.Tensor,
    attn_score: torch.Tensor,
    index_score: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    loss_coeff: float = ...,
    grad_loss: float | torch.Tensor = ...,
    topk_indices_global: bool = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of the KL divergence from the attention to the indexer over the selected keys.

    index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D]; attn_score is the output of
    sparse_attention_target, index_score that of sparse_indexer_predict and topk_indices the int32 [B,Sq,K] selection
    they share, all FP32. The loss is the mean over the B*Sq queries of the cross-entropy of predict under target,
    times loss_coeff. attn_score is overwritten with the gradient of that loss with respect to the indexer's logits and
    returned first; d_index_q, d_weights and d_index_k follow, shaped like their inputs. grad_loss multiplies every
    gradient: a number, or a tensor holding one element; an FP32 tensor on the device is read on the stream.
    topk_indices_global=True when the indices are row ids of the flattened batch.
    """
    ...

def sparse_attention_forward(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    topk_length: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention over the selected entries of a shared KV cache, with the attention sink folded into the softmax.

    q is [Tq,Hq,D] and kv is [Tk,D] or [Tk,1,D] with the same D; attn_sink is the FP32 [Hq] sink logit of each head;
    topk_indices is the int32 [Tq,K] selection, -1 for an unused slot. Returns out [Tq,Hq,512] in q's dtype, the
    weighted sum of the first 512 channels of the selected entries, and the FP32 lse [Tq,Hq] of the selected entries
    alone. topk_length, int32 [Tq], limits a row to its first topk_length entries; omitted, every entry of the row
    counts. q and kv are bf16, fp16 or fp32.
    """
    ...

def sparse_attention_forward_indexer(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    indexer_topk: int,
    topk_length: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse attention as in sparse_attention_forward, with the statistics of the indexer's selections.

    The first indexer_topk columns of topk_indices are the indexer's selections, the rest the sliding window. Returns
    out [Tq,Hq,512]; the FP32 max_logits [Tq,Hq], the largest selected logit of each query; the FP32 lse [Tq,Hq] of
    every selected entry without the sink; and the FP32 lse_indexer [Tq,Hq] of the indexer's columns with the sink.
    """
    ...

def sparse_attention_backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    grad_out: torch.Tensor,
    lse: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    scale: float,
    topk_length: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of sparse_attention_forward.

    out is its output and grad_out the gradient of the loss with respect to it, both [Tq,Hq,512]; lse, attn_sink,
    topk_indices and topk_length are those of the forward call. Returns dq [Tq,Hq,D], dkv shaped like kv and the FP32
    dsink [Hq].
    """
    ...

def csa_compressor_forward(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_comp: torch.Tensor,
    *,
    head_dim: int,
    total_comp: int,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """Compresses each block of ratio tokens into one row, gated per column.

    kv and score are bf16 [T,coff*head_dim] and ape is fp32 [ratio,coff*head_dim], the position embedding that counts
    from the block's first token; ratio is ape.shape[0] and coff is kv.shape[1]//head_dim. cu_seqlens and
    cu_seqlens_comp are the int32 [B+1] prefixes of the tokens and of the blocks. For every complete block, the output
    row holds, per column, the block's kv weighted by the softmax over the block's tokens of score + ape; with coff=2
    the previous block's tokens join the softmax, read from the first head_dim columns while the block's own come from
    the second. Returns the bf16 compressed [total_comp,head_dim], total_comp being the block count of every sequence;
    a block without its full window is zero.
    """
    ...

def csa_compressor_backward(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_comp: torch.Tensor,
    grad_compressed: torch.Tensor,
    *,
    head_dim: int,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of csa_compressor_forward.

    grad_compressed is bf16 [total_comp,head_dim] and the other inputs are the forward's. Returns grad_kv, grad_score
    and grad_ape, shaped like kv, score and ape: every position is zeroed and then receives the gradients of the blocks
    that read it.
    """
    ...

def thd_compressor_compact_forward(
    hidden: torch.Tensor,
    halo: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    global_start: int,
    ratio: int,
    capacity: int,
    compressor_halo: int | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gathers the compressed groups a rank's compressor reads from its own hidden rows and their left halo, for a
    packed batch under context parallelism.

    hidden is [local_rows,...] and halo holds the rows of the same shape and dtype that precede it on the left
    neighbour; cu_seqlens is the int32 [B+1] prefix of the padded sequences and local row 0 is global token
    global_start. Each complete group of ratio tokens that lies within this rank, as far back as the compressor_halo
    halo rows allow (every halo row when omitted), takes the next of the capacity slots: compact [capacity*ratio,...]
    holds the group's rows and positions its first token's position within its sequence; an unused slot is zero, with
    the group id -1. Returns compact, the int32 group_ids [capacity], the group's number within its sequence, positions,
    and three int32 prefixes shaped like cu_seqlens: local_cu of the local rows the visible complete groups cover,
    local_cu_comp of the groups the compressor reads and global_cu_comp of every group of the sequences. hidden and
    halo are bf16, fp16 or fp32.
    """
    ...

def thd_compressor_compact_backward(
    grad_compact: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    global_start: int,
    ratio: int,
    local_rows: int,
    halo_rows: int,
    compressor_halo: int | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward of thd_compressor_compact_forward.

    grad_compact is [capacity*ratio,...] and cu_seqlens, global_start, ratio and compressor_halo are the forward's;
    local_rows and halo_rows are the row counts of the forward's hidden and halo, and compressor_halo is every halo
    row when omitted. Returns grad_hidden [local_rows,...] and grad_halo [halo_rows,...], zero outside the gathered
    rows.
    """
    ...

def thd_compressor_rank_row(
    cu_seqlens: torch.Tensor,
    cu_seqlens_comp: torch.Tensor,
    *,
    local_rows: int,
    cp_size: int,
    ratio: int,
    compressor_halo: int,
    capacity: int,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """Maps every sequence-major compressed group to the row of the rank that holds it.

    cu_seqlens and cu_seqlens_comp are the int32 [B+1] prefixes of the padded tokens and of their compressed groups;
    each of the cp_size ranks holds local_rows tokens and capacity compressed groups. Returns the int32 rank_rows
    [local_rows*cp_size//ratio]: for a sequence's group, capacity times the rank that holds the group's last token
    plus the group's slot there, as the compressor sees it given ratio and compressor_halo; -1 when no rank's
    capacity holds it.
    """
    ...

def thd_attention_indices(
    cu_seqlens: torch.Tensor,
    *,
    local_rows: int,
    window_size: int,
    window_halo: int,
    global_start: int,
    ratio: int = ...,
    compressed_width: int = ...,
    compressed_base: int | None = ...,
    compressed_rows: int | None = ...,
    sequence_major_rows: int | None = ...,
    cu_compressed: torch.Tensor | None = ...,
    compressed_topk: torch.Tensor | None = ...,
    seq_to_rank_row: torch.Tensor | None = ...,
    cu_unpadded: torch.Tensor | None = ...,
    layout: CompressedLayout = ...,
    for_indexer_loss: bool = ...,
    mask_padding_rows: bool = ...,
    window_indices: bool = ...,
    alignment: int = ...,
    stream: torch.cuda.Stream | None = ...,
) -> tuple[torch.Tensor, ...]:
    """Builds every local query's attention candidates in the block of halo rows, local rows and compressed rows of a
    packed batch under context parallelism.

    cu_seqlens is the int32 or int64 [B+1] prefix of the padded sequences; local row 0 is global token global_start. A
    query takes its previous window_size tokens, whose rows in the block start at window_halo + row - count + 1, and
    then, when compressed_width > 0, compressed keys: the first compressed_width columns of compressed_topk
    [local_rows,compressed_width], int32, or every visible one when compressed_topk is omitted. A key ends up as
    compressed_base + its physical row, -1 filling the rest of the row; compressed_base is window_halo + local_rows
    when omitted. ratio is the compression ratio, compressed_rows the row count of the compressed block and
    cu_compressed the [B+1] prefix of the compressed keys, the token prefix when omitted. layout says how a key's
    number within its sequence becomes its physical row; with CompressedLayout.RANK_MAJOR, seq_to_rank_row is the map
    and sequence_major_rows limits the numbers read through it: the map's length when omitted, compressed_rows with
    the other layouts.

    Returns the int32 indices [local_rows,width] and the int32 topk_length [local_rows]: a row holds its window, then
    its compressed keys, then -1, and width is window_size + compressed_width rounded up to alignment. With
    for_indexer_loss=True the compressed keys come first and the second return is the int32 physical_rows
    [local_rows,compressed_width], the physical row of every selection or -1. When cu_unpadded, the [B+1] prefix of the
    real lengths, is given, the bool padding_mask [local_rows] follows, True for a padding row, which mask_padding_rows
    then leaves all -1 with length 0 instead of the single index 0. With window_indices=True the int32 window_indices
    [local_rows,window_size] follows last, holding the window part alone.
    """
    ...
