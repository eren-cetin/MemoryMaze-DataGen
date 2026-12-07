"""Schema-agnostic WebDataset plumbing shared by the dataset modules.

The retrieval and NVS datasets store different payloads, but the *mechanism* of
writing and streaming ``.tar`` shards is identical. This module holds that shared
mechanism -- the local/remote shard-destination pattern and the distributed
streaming pipeline -- so :mod:`data.retrieval_webdataset` and
:mod:`data.nvs_webdataset` differ only in their per-sample schema
(``*_sample_dict`` / ``_decode_*``), not in the plumbing.
"""

from __future__ import annotations

import io
import logging
import math
import multiprocessing as mp
import os
import subprocess
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import webdataset as wds
from webdataset.writer import make_encoder

log = logging.getLogger(__name__)


def shard_pattern(remote, remote_dir, local_dir, basename="shard-%06d.tar"):
    """``ShardWriter`` pattern + dest label; an SSH ``pipe:`` if ``remote`` else local.

    With ``remote`` set the shards stream over SSH (``pipe:ssh ... 'cat > ...'``) so
    nothing large touches the local disk; otherwise they are written under
    ``local_dir``. ``basename`` is the shard filename template (e.g.
    ``train-%06d.tar`` or ``nvs-%06d.tar``).
    """
    if remote:
        subprocess.run(["ssh", remote, f"mkdir -p {remote_dir}"], check=True)
        return f"pipe:ssh {remote} 'cat > {remote_dir}/{basename}'", f"{remote}:{remote_dir}"

    Path(local_dir).mkdir(parents=True, exist_ok=True)
    return str(Path(local_dir) / basename), local_dir


def streaming_pipeline(
    urls,
    decode=None,
    shard_shuffle=100,
    sample_shuffle=1000,
    split_nodes=True,
    split_workers=True,
):
    """Build a streaming ``wds.DataPipeline`` over tar shards for distributed training.

    Shards are split across distributed **nodes** (``split_by_node``, from the
    ``RANK``/``WORLD_SIZE`` env) and DataLoader **workers** (``split_by_worker``),
    then shuffled at shard and sample level -- the standard large-scale streaming
    setup. Wrap the result in a plain ``torch.utils.data.DataLoader`` (no sampler;
    the pipeline handles sharding).

    Args:
        urls: Shard URL(s) -- a brace pattern (``nvs-{000000..000009}.tar``) or list.
        decode: Optional per-sample ``map`` callable; if ``None`` the raw byte
            samples are yielded undecoded.
        shard_shuffle: Shard-list shuffle buffer (0 to disable).
        sample_shuffle: In-stream sample shuffle buffer (0 to disable).
        split_nodes: Split shards across distributed nodes.
        split_workers: Split shards across DataLoader workers.
    """
    stages = [wds.SimpleShardList(urls)]
    if split_nodes:
        stages.append(wds.split_by_node)
    if split_workers:
        stages.append(wds.split_by_worker)
    if shard_shuffle:
        stages.append(wds.shuffle(shard_shuffle))

    stages.append(wds.tarfile_to_samples())
    if sample_shuffle:
        stages.append(wds.shuffle(sample_shuffle))
    if decode is not None:
        stages.append(wds.map(decode))

    return wds.DataPipeline(*stages)


# ---------------------------------------------------------------------------
# Writing: single-process SSH streaming, and parallel + resumable local shards.
# ---------------------------------------------------------------------------


def stream_shards(remote, remote_dir, local_dir, basename, samples, maxcount=256, compress=False):
    """Write ready WebDataset ``samples`` into sharded ``basename`` tar files.

    Single-process writer: a new shard opens every ``maxcount`` samples. With
    ``remote`` set the shards stream straight to the host over SSH (nothing large
    lands locally); otherwise they are written under ``local_dir``. ``samples`` is
    any iterable of encoded sample dicts (``{"__key__": ..., "<field>.npy": arr, ...}``).

    Prefer :func:`write_sharded_dataset` for local generation -- it is parallel and
    resumable. This path exists for the remote SSH push, which is inherently a single
    ordered stream.

    Args:
        remote: SSH host to stream to, or a falsey value for local.
        remote_dir: Destination directory on ``remote``.
        local_dir: Local destination directory when ``remote`` is falsey.
        basename: Shard filename template, e.g. ``"nvs-%06d.tar"``.
        samples: Iterable of encoded WebDataset sample dicts.
        maxcount: Samples per shard.
        compress: gzip each shard (see :func:`write_sharded_dataset`).

    Returns:
        ``(dest, n_samples)`` -- the destination label and the number written.
    """
    pattern, dest = shard_pattern(remote, remote_dir, local_dir, basename)
    n = 0
    with wds.ShardWriter(pattern, maxcount=maxcount, compress=compress) as sink:
        for sample in samples:
            sink.write(sample)
            n += 1

    return dest, n


def append_sample(tar_path, sample):
    """Append one encoded WebDataset ``sample`` to an existing (or new) tar shard.

    :func:`stream_shards` and :func:`write_sharded_dataset` both write a shard in one
    pass, which suits a generator that knows its episodes up front. The UI instead
    saves one hand-authored episode at a time, so it needs to grow a shard member by
    member; ``tarfile``'s append mode makes that O(new member) rather than a rewrite
    of the whole shard.

    Members are written exactly as ``wds.TarWriter`` writes them -- the same
    ``{key}.{field}`` names in sorted order, the same ``0o444`` / ``bigdata`` metadata,
    and the same payload encoding, which is delegated to WebDataset's own encoder
    rather than reimplemented here. A shard grown this way is therefore
    indistinguishable from one the dataset builders produced.

    Args:
        tar_path: Shard to append to; created if it does not exist.
        sample: Encoded sample dict (``{"__key__": ..., "<field>.npy": arr, ...}``).

    Returns:
        The tar member names written.

    Raises:
        ValueError: If ``sample`` has no ``__key__``.
    """
    encoded = make_encoder(True)(sample)
    key = encoded.get("__key__")
    if key is None:
        raise ValueError("sample must contain a __key__")

    written = []
    # One stamp for the whole sample; TarWriter stamps each member with time.time(),
    # and a TarInfo left at its default 0 would list as 1970 in `tar tvf`.
    now = time.time()
    # 'a' (not 'w') so an existing shard grows; it also creates the file when absent.
    # Uncompressed only -- a gzipped member stream cannot be appended to, which is why
    # the UI shards are always written raw.
    with tarfile.open(tar_path, "a") as tf:
        for field in sorted(k for k in encoded if k != "__key__" and not k.startswith("_")):
            payload = encoded[field]
            if isinstance(payload, str):
                payload = payload.encode("utf-8")

            info = tarfile.TarInfo(f"{key}.{field}")
            info.size = len(payload)
            info.mode = 0o444
            info.mtime = now
            info.uname = info.gname = "bigdata"
            tf.addfile(info, io.BytesIO(payload))
            written.append(info.name)

    return written


def _shard_indices(shard_index, samples_per_shard, n_samples):
    """Global sample indices belonging to ``shard_index`` (contiguous, deterministic)."""
    start = shard_index * samples_per_shard
    stop = min(start + samples_per_shard, n_samples)
    return list(range(start, stop))


def _shard_ok(path, expected):
    """True if ``path`` is a readable tar holding exactly ``expected`` distinct samples.

    WebDataset groups a tar's members by the key before the first dot, so the sample
    count is the number of distinct such prefixes. Used by ``verify`` on resume to
    reject a shard that a previous run left truncated.
    """
    try:
        keys = {m.name.split(".", 1)[0] for m in tarfile.open(path).getmembers() if m.isfile()}
        return len(keys) == expected

    except (tarfile.TarError, OSError):
        return False


def _write_shard(final_path, tmp_path, sample_indices, build_samples, ctx, compress=False):
    """Build one shard's samples and write them atomically to ``final_path``.

    Writes to ``tmp_path`` first and ``os.replace``s it into place only after the tar
    is fully closed; ``os.replace`` is atomic on POSIX, so a file at ``final_path`` is
    by construction complete. ``build_samples(sample_indices, ctx)`` yields the encoded
    sample dicts; it runs here, inside the worker process, so no large arrays cross the
    process boundary. Returns the number of samples written.
    """
    n = 0
    # compress is passed explicitly rather than inferred from the name: the temp file
    # is '<shard>.tmp.<n>', so TarWriter's own endswith('gz') sniff would miss it and
    # silently write an uncompressed tar under a .gz name.
    with wds.TarWriter(str(tmp_path), compress=compress) as sink:
        for sample in build_samples(sample_indices, ctx):
            sink.write(sample)
            n += 1

    os.replace(tmp_path, final_path)
    return n


def write_sharded_dataset(
    local_dir,
    basename,
    n_samples,
    samples_per_shard,
    build_samples,
    ctx,
    jobs=1,
    num_workers=1,
    worker_id=0,
    overwrite=False,
    verify=False,
    compress=False,
):
    """Generate a WebDataset in parallel to ``local_dir``, resumably.

    Shard ``s`` holds the contiguous samples ``[s * samples_per_shard, ...)`` and is
    built independently; ``build_samples`` must derive each sample only from its
    global index, so any worker can build any shard.

    - **Parallelism**: a ``spawn`` pool of ``jobs`` processes (MuJoCo GL is not fork-safe).
    - **Resume**: shards are written atomically and present ones are skipped on rerun.
    - **SLURM arrays**: worker ``k`` of ``num_workers`` owns shards with ``s % num_workers == k``.

    Args:
        local_dir: Output directory (a shared/scratch filesystem on the cluster).
        basename: Shard filename template, e.g. ``"nvs-%06d.tar"``.
        n_samples: Total samples in the dataset.
        samples_per_shard: Samples per shard.
        build_samples: Picklable callable ``(sample_indices, ctx) -> iterable`` of
            encoded sample dicts. Called in the worker; must be importable at module
            level (not a closure) for the ``spawn`` pool.
        ctx: Picklable payload passed through to ``build_samples`` (config snapshot).
        jobs: Worker processes in the pool.
        num_workers: Total workers across a SLURM array (1 = this process owns all shards).
        worker_id: This worker's index in ``[0, num_workers)``.
        overwrite: Rebuild shards even if their tar already exists.
        verify: On resume, re-open each present shard and check its sample count before
            skipping it (rejects truncated shards; slower startup).
        compress: gzip each shard. Member names are unaffected, and both ``tarfile``
            and WebDataset sniff the compression on read, so a gzipped shard stays a
            drop-in for readers that expect a plain tar.

    Returns:
        ``(n_shards_total, n_built, n_skipped, n_samples_written)`` for this worker.
    """
    local = Path(local_dir)
    local.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(n_samples / samples_per_shard) if samples_per_shard else 0
    mine = [s for s in range(n_shards) if s % num_workers == worker_id]

    # Clear any temp files a previous (killed) run left for my shards.
    for s in mine:
        for stale in local.glob(f"{basename % s}.tmp.*"):
            stale.unlink(missing_ok=True)

    todo, skipped = [], 0
    for s in mine:
        final = local / (basename % s)
        expected = len(_shard_indices(s, samples_per_shard, n_samples))
        if final.exists() and not overwrite and (not verify or _shard_ok(final, expected)):
            skipped += 1
            continue

        todo.append(s)

    if not todo:
        log.info("all %d of this worker's shards already present; nothing to build", skipped)
        return n_shards, 0, skipped, 0

    log.info(
        "building %d shard(s), skipping %d already present (worker %d/%d, jobs=%d)",
        len(todo), skipped, worker_id, num_workers, jobs,
    )

    def args(s):
        return (local / (basename % s), local / f"{basename % s}.tmp.{s}",
                _shard_indices(s, samples_per_shard, n_samples), build_samples, ctx, compress)

    written = 0
    if jobs <= 1:
        for s in todo:
            written += _write_shard(*args(s))
            log.info("wrote shard %d (%s)", s, basename % s)
    else:
        # spawn (not fork): the MuJoCo GL context is not fork-safe.
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            futures = {ex.submit(_write_shard, *args(s)): s for s in todo}
            for fut in as_completed(futures):
                s = futures[fut]
                written += fut.result()  # re-raises worker exceptions -> fail loudly
                log.info("wrote shard %d (%s)", s, basename % s)

    return n_shards, len(todo), skipped, written
