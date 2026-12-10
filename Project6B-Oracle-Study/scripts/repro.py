#!/usr/bin/env python3
"""TA reproducibility helper. READ-ONLY with respect to authoritative results.

Never writes under results/ or figures/ and never calls a provider API.
Sub-commands (see docs/TA_REPRODUCIBILITY.md):

  env                          print/check Python, key package pins, hardware
  inputs [--dataset D ...]     assert checksums of repo-controlled inputs; with
                               --dataset, load the dataset and assert counts,
                               split fingerprint, content hashes
  cache  [--verify|--write]    checksum embedding caches vs repro/cache_manifest.json
  embed-check --dataset D      cold re-embed a deterministic subset and compare to cache
  claims [--results-root R]    check every claim in repro/claims.json
  compare --regen-root R       compare regenerated result JSONs (working tree of --regen-root) to the committed baseline (git show REF:path)

Exit code 0 = every executed check passed, 1 = a check failed, 2 = usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EXPECTED_PY = (3, 13)
KEY_PINS = ["numpy", "scipy", "scikit-learn", "pandas", "torch", "transformers",
            "tokenizers", "safetensors", "huggingface_hub", "datasets", "PyYAML",
            "matplotlib", "pytest", "google-genai"]
FORBIDDEN_RESULT_DIRS = ("results/cuad/",)  # INVALID earlier CUAD run


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class Report:
    """Statuses: PASS, FAIL, DIFFERS (a scientifically material change), SENSITIVITY (partition
    sensitivity: informational, deliberately NOT a PASS and not a failure)."""
    def __init__(self):
        self.rows = []

    def add(self, ok, name: str, detail: str = ""):
        status = ok if isinstance(ok, str) else ("PASS" if ok else "FAIL")
        self.rows.append((status, name, detail))
        label = {"SENSITIVITY": "PARTITION-SENSITIVITY"}.get(status, status)
        print(f"[{label}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)

    @property
    def failed(self):
        return [r for r in self.rows if r[0] in ("FAIL", "DIFFERS")]

    def finish(self) -> int:
        n = lambda st: sum(1 for r in self.rows if r[0] == st)  # noqa: E731
        extra = f", {n('DIFFERS')} differs, {n('SENSITIVITY')} partition-sensitivity (not a pass)" if (n('DIFFERS') or n('SENSITIVITY')) else ""
        print(f"\nSUMMARY: {n('PASS')} passed, {n('FAIL')} failed{extra}, {len(self.rows)} checks")
        return 1 if self.failed else 0


# ----------------------------------------------------------------- env
def cmd_env(a) -> int:
    r = Report()
    r.add(sys.version_info[:2] == EXPECTED_PY, "python 3.13.x",
          f"found {platform.python_version()} (tested: 3.13.7)")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    r.add(in_venv, "running inside a virtualenv")
    lock = {}
    for line in (ROOT / "requirements.lock.txt").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            n, v = line.split("==", 1)
            lock[n.strip().lower().replace("_", "-")] = v.strip()
    from importlib import metadata
    for pkg in KEY_PINS:
        key = pkg.lower().replace("_", "-")
        try:
            got = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            r.add(False, f"pin {pkg}", "not installed")
            continue
        r.add(lock.get(key) == got, f"pin {pkg}=={lock.get(key)}", f"installed {got}")
    try:
        import torch
        r.add(True, "torch device", f"cpu build={not torch.cuda.is_available()} "
              f"cuda={torch.cuda.is_available()} threads={torch.get_num_threads()}")
    except Exception as e:  # pragma: no cover
        r.add(False, "import torch", repr(e))
    mem = None
    try:
        if sys.platform == "darwin":
            mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 2**30
        else:
            mem = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 2**20
    except Exception:
        pass
    print(f"hardware: {platform.platform()} machine={platform.machine()} "
          f"cpus={os.cpu_count()} ram_gib={mem and round(mem, 1)}")
    r.add(mem is None or mem >= 8, "RAM >= 8 GiB (16 GiB recommended for Civil/Jigsaw)",
          f"{mem and round(mem, 1)} GiB")
    return r.finish()


# ----------------------------------------------------------------- inputs
def _build_bundle(name: str):
    spec = importlib.util.spec_from_file_location("embed_dataset", ROOT / "scripts/embed_dataset.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if name == "cuad":
        from src.data.cuad import load_cuad
        local = ROOT / "data/raw/cuad/CUAD_v1/CUAD_v1.json"
        if not local.exists():
            raise SystemExit(f"missing {local}; see docs/TA_REPRODUCIBILITY.md section 2.5")
        return load_cuad(local_json=str(local), split_seed=0, test_frac=0.35)[0]
    return m.build_bundle(name, None)


def cmd_inputs(a) -> int:
    from src.utils.provenance import dataset_fingerprint
    r = Report()
    exp_files = {} if a.skip_files else json.loads((ROOT / "repro/expected_inputs.json").read_text())["files"]
    for rel, want in exp_files.items():
        p = ROOT / rel
        got = sha256_file(p) if p.exists() else None
        r.add(got == want, f"sha256 {rel}", "" if got == want else f"got {got}")
    exp = json.loads((ROOT / "repro/expected_datasets.json").read_text())
    for name in a.dataset or []:
        e = exp[name]
        if name == "cuad":
            p = ROOT / e["raw_file"]
            got = sha256_file(p) if p.exists() else None
            r.add(got == e["raw_sha256"], "sha256 CUAD_v1.json", f"got {got}")
        b = _build_bundle(name)
        d = b.distribution()
        for part in ("train", "test"):
            for k in ("n", "n_positive"):
                r.add(d[part][k] == e["distribution"][part][k], f"{name} {part}.{k}",
                      f"got {d[part][k]} want {e['distribution'][part][k]}")
        r.add(b.meta["split_fingerprint"] == e["split_fingerprint"], f"{name} split_fingerprint",
              f"got {b.meta['split_fingerprint']}")
        if e.get("dataset_manifest"):
            dm = b.meta["dataset_manifest"]
            for k, v in e["dataset_manifest"].items():
                r.add(dm.get(k) == v, f"{name} dataset_manifest.{k}")
        if e.get("test_label_fingerprint"):
            fp = dataset_fingerprint(b.test[b.id_col], b.test[b.text_col], b.test[b.label_col])
            for k, v in e["test_label_fingerprint"].items():
                r.add(fp.get(k) == v, f"{name} test_fingerprint.{k}")
        if e.get("hf_revision"):
            r.add(b.meta.get("hf_revision") == e["hf_revision"], f"{name} hf_revision")
    return r.finish()


# ----------------------------------------------------------------- cache
def _cache_row(p: Path) -> dict:
    import numpy as np
    row = {"file_sha256": sha256_file(p), "bytes": p.stat().st_size}
    with np.load(p, allow_pickle=False) as z:
        if "embeddings" in z.files:
            emb = z["embeddings"]
            row.update(kind="embeddings", shape=list(emb.shape), dtype=str(emb.dtype),
                       content_sha256=hashlib.sha256(np.ascontiguousarray(emb).tobytes()).hexdigest(),
                       ids_sha256=hashlib.sha256(bytes(z["ids_blob"])).hexdigest(),
                       text_hashes_sha256=hashlib.sha256(bytes(z["text_hashes_blob"])).hexdigest(),
                       meta=json.loads(bytes(z["meta_blob"]).decode()))
        else:
            row.update(kind="other", arrays=sorted(z.files))
    return row


def cmd_cache(a) -> int:
    cdir = ROOT / ".cache_embeddings"
    man_path = ROOT / "repro/cache_manifest.json"
    files = sorted(cdir.glob("*.npz")) if cdir.exists() else []
    if a.write:
        man = {p.name: _cache_row(p) for p in files}
        man_path.write_text(json.dumps(man, indent=1, sort_keys=True))
        print(f"wrote {man_path} ({len(man)} entries)")
        return 0
    man = json.loads(man_path.read_text())
    r = Report()
    names = a.only or sorted(man)
    if a.dataset:  # files of one dataset, selected by its split fingerprint
        fps = json.loads((ROOT / "repro/expected_datasets.json").read_text())
        names = [n for n in sorted(man) if fps[a.dataset]["split_fingerprint"] in n
                 and (a.include_kmeans or "kmeans" not in n)]
    for n in names:
        p = cdir / n
        if not p.exists():
            r.add(False, f"cache {n}", "MISSING (regenerate cold or obtain the checksummed cache)")
            continue
        row = _cache_row(p)
        w = man[n]
        ok = row["file_sha256"] == w["file_sha256"]
        if not ok and "content_sha256" in w:  # file bytes can differ by zip metadata; array content is the real identity
            ok = (row.get("content_sha256") == w["content_sha256"])
            r.add(ok, f"cache {n}", "file bytes differ but embedding content identical" if ok else "CONTENT MISMATCH")
        else:
            r.add(ok, f"cache {n}")
        if ok and w.get("meta"):
            r.add(row["meta"] == w["meta"], f"cache {n} embedder metadata")
    return r.finish()


# ----------------------------------------------------------------- embed-check
def cmd_embed_check(a) -> int:
    import numpy as np
    from src.embeddings.embedder import BGEEmbedder
    r = Report()
    b = _build_bundle(a.dataset)
    emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")
    cdir = ROOT / ".cache_embeddings"
    for part, frame in (("pool", b.train), ("test", b.test)):
        ids = frame[b.id_col].astype(str).tolist()
        tx = frame[b.text_col].astype(str).tolist()
        key = f"{b.name}_{b.meta.get('target')}_{part}_{b.meta['split_fingerprint']}"
        meta = emb.metadata()
        fp = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
        path = cdir / f"{key}__{fp}.npz"
        if not path.exists():
            r.add(False, f"{part}: cache file present", str(path.name))
            continue
        with np.load(path, allow_pickle=False) as z:
            cached = z["embeddings"]
        step = max(1, len(tx) // a.n)
        idx = list(range(0, len(tx), step))[: a.n]
        fresh = emb.embed([tx[i] for i in idx], cache=None)
        diff = float(np.max(np.abs(fresh - cached[idx])))
        cos = float(np.min(np.sum(fresh * cached[idx], axis=1)))
        r.add(diff <= a.atol and cos >= 1 - 1e-6, f"{part}: cold re-embed {len(idx)} rows vs cache",
              f"max|diff|={diff:.3e} (tol {a.atol:g}) min cosine={cos:.8f}")
    return r.finish()


# ----------------------------------------------------------------- claims
def _get(obj, path):
    cur = obj
    for p in path:
        cur = cur[p] if isinstance(cur, list) else cur[str(p)]
    return cur


def _close(got, want, tol) -> bool:
    if isinstance(want, bool) or isinstance(want, str) or want is None:
        return got == want
    if isinstance(want, (int,)) and isinstance(got, int):
        return got == want
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(_close(g, w, tol) for g, w in zip(got, want))
    return math.isclose(float(got), float(want), rel_tol=tol.get("rel", 0), abs_tol=tol.get("abs", 0))


def _sgn(x, eps=1e-12):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


EFFECT_FIELDS = ("observed_diff", "ci95_lo", "ci95_hi", "excludes_zero")


def partition_sensitivity(claim, art_json) -> tuple[str, str, list]:
    """Compare a FAST-LTS-dependent claim's COMMITTED values (claims.json) with a refit-partition
    regeneration. NEVER returns PASS: returns (status, detail, cells) with status DIFFERS when a
    reported sign or excludes-zero flag changes, else SENSITIVITY. Cells list original vs refit
    effect size, CI, sign and excludes-zero flag for every reported comparison."""
    groups = {}
    for ch in claim["checks"]:
        pth = ch["path"]
        if pth and pth[-1] in EFFECT_FIELDS and len(pth) >= 2:
            groups.setdefault(tuple(pth[:-1]), {})[pth[-1]] = ch["expected"]
    cells, material, other = [], [], []
    for g, orig in groups.items():
        if "observed_diff" not in orig or "excludes_zero" not in orig:
            continue
        try:
            new = {f: _get(art_json, list(g) + [f]) for f in EFFECT_FIELDS}
        except (KeyError, IndexError, TypeError):
            material.append(("/".join(map(str, g)), "comparison missing in refit"))
            continue
        cell = {"comparison": "/".join(map(str, g)),
                "original": {"effect": orig["observed_diff"], "ci95": [orig.get("ci95_lo"), orig.get("ci95_hi")],
                             "sign": _sgn(orig["observed_diff"]), "excludes_zero": orig["excludes_zero"]},
                "refit": {"effect": new["observed_diff"], "ci95": [new["ci95_lo"], new["ci95_hi"]],
                          "sign": _sgn(new["observed_diff"]), "excludes_zero": new["excludes_zero"]}}
        cell["sign_changed"] = cell["original"]["sign"] != cell["refit"]["sign"]
        cell["significance_flag_changed"] = cell["original"]["excludes_zero"] != cell["refit"]["excludes_zero"]
        cell["abs_effect_change"] = abs(new["observed_diff"] - orig["observed_diff"])
        cells.append(cell)
        if cell["sign_changed"] or cell["significance_flag_changed"]:
            material.append((cell["comparison"],
                             f"effect {orig['observed_diff']:+.4f}[{orig['ci95_lo']:+.4f},{orig['ci95_hi']:+.4f}] excl0={orig['excludes_zero']}"
                             f" -> refit {new['observed_diff']:+.4f}[{new['ci95_lo']:+.4f},{new['ci95_hi']:+.4f}] excl0={new['excludes_zero']}"))
    # non-effect leaves (per-seed metrics, diversity): descriptive max change only
    mx, nchg = 0.0, 0
    for ch in claim["checks"]:
        pth = ch["path"]
        if pth and pth[-1] in EFFECT_FIELDS and len(pth) >= 2:
            continue
        try:
            got = _get(art_json, pth)
        except (KeyError, IndexError, TypeError):
            other.append("/".join(map(str, pth))); continue
        w = ch["expected"]
        if isinstance(w, (int, float)) and not isinstance(w, bool) and isinstance(got, (int, float)):
            d = abs(float(got) - float(w)); mx = max(mx, d); nchg += d > 1e-9
    if material or other:
        head = f"{len(material)} reported comparison(s) changed sign or significance"
        if other:
            head += f"; {len(other)} leaves missing in the refit"
        return "DIFFERS", head + ": " + "; ".join(f"{k}: {v}" for k, v in material[:3]), cells
    max_eff = max((c["abs_effect_change"] for c in cells), default=0.0)
    return ("SENSITIVITY",
            f"refit partition: {len(cells)} comparisons compared, no sign or significance flag changed, "
            f"max|effect change|={max_eff:.4g}, max|other metric change|={mx:.4g} ({nchg} changed). "
            "This is NOT a numerical PASS and NOT evidence of robustness; FAST-LTS CIs are conditional on the saved partition",
            cells)


def cmd_claims(a) -> int:
    idx = json.loads(Path(a.index).read_text())
    root = Path(a.results_root).resolve()
    tiers = idx["tolerance_policy"]
    r = Report()
    cache = {}
    sens_cells = {}
    for c in idx["claims"]:
        if a.only and c["id"] not in a.only:
            continue
        art = c["artifact"]
        if any(art.startswith(f) for f in FORBIDDEN_RESULT_DIRS):
            r.add(False, c["id"], "claim points at the INVALID results/cuad/ directory")
            continue
        p = root / art
        if not p.exists():
            r.add(False, c["id"], f"artifact missing: {art}")
            continue
        if art not in cache:
            cache[art] = json.loads(p.read_text())
        tol = tiers[c["tolerance_class"]][a.tier]
        if tol.get("kind") == "partition_sensitivity":
            st, detail, cells = partition_sensitivity(c, cache[art])
            r.add(st, f"{c['id']} [{c['tolerance_class']}/{a.tier}]", detail)
            sens_cells.setdefault(c["id"], cells)
            continue
        bad = []
        for ch in c["checks"]:
            try:
                got = _get(cache[art], ch["path"])
            except (KeyError, IndexError, TypeError) as e:
                bad.append(f"{'/'.join(map(str, ch['path']))}: missing ({e!r})")
                continue
            if tol.get("kind") == "presence_only":
                continue
            if not _close(got, ch["expected"], tol):
                bad.append(f"{'/'.join(map(str, ch['path']))}: got {got!r} want {ch['expected']!r}")
        r.add(not bad, f"{c['id']} [{c['tolerance_class']}/{a.tier}] ({len(c['checks'])} checks)", "; ".join(bad[:3]))
    if a.sensitivity_report and sens_cells:
        Path(a.sensitivity_report).write_text(json.dumps(sens_cells, indent=1, sort_keys=True))
        print(f"partition-sensitivity table (original vs refit, every comparison) -> {a.sensitivity_report}")
    return r.finish()


# ----------------------------------------------------------------- compare
VOLATILE_KEYS = {"run_time_s", "provenance", "git", "embed_pool_s", "embed_test_s", "timing", "total_s",
                 "throughput_rows_per_s", "dirty_note", "etime", "elapsed_s", "wall_s", "time_s", "created_utc"}


def _walk(a, b, path, rtol, atol, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE_KEYS or str(k).endswith("_s") and "time" in str(k):
                continue
            if k not in a or k not in b:
                out.append((path + [k], "key only on one side"))
                continue
            _walk(a[k], b[k], path + [k], rtol, atol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"length {len(a)} vs {len(b)}"))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, path + [i], rtol, atol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                out.append((path, f"{a} != {b}"))
        elif not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
            out.append((path, f"{a!r} vs {b!r}"))
    elif a != b:
        out.append((path, f"{a!r} != {b!r}"))


def cmd_compare(a) -> int:
    regen = Path(a.regen_root).resolve()
    r = Report()
    for rel in a.files:
        p = regen / rel
        if not p.exists():
            r.add(False, f"compare {rel}", "regenerated file missing")
            continue
        base = subprocess.run(["git", "show", f"{a.baseline_ref}:{rel}"], cwd=ROOT, capture_output=True, text=True)
        if base.returncode != 0:
            r.add(False, f"compare {rel}", f"no baseline at {a.baseline_ref}")
            continue
        out = []
        _walk(json.loads(base.stdout), json.loads(p.read_text()), [], a.rtol, a.atol, out)
        r.add(not out, f"compare {rel} (rtol={a.rtol:g}, atol={a.atol:g})",
              f"{len(out)} differences; first: {'/'.join(map(str, out[0][0]))}: {out[0][1]}" if out else "identical")
    return r.finish()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("env").set_defaults(fn=cmd_env)
    s = sp.add_parser("inputs"); s.add_argument("--dataset", action="append",
                                                choices=["jigsaw", "civil", "20ng", "civil_natural", "cuad"])
    s.add_argument("--skip-files", action="store_true",
                   help="only check dataset content (use after results were regenerated in a scratch clone)")
    s.set_defaults(fn=cmd_inputs)
    s = sp.add_parser("cache"); g = s.add_mutually_exclusive_group()
    g.add_argument("--verify", action="store_true"); g.add_argument("--write", action="store_true")
    s.add_argument("--only", action="append")
    s.add_argument("--include-kmeans", action="store_true",
                   help="also require the k-means cluster file(s) (needed for byte-identical FAST-LTS replay)")
    s.add_argument("--dataset", choices=["jigsaw", "civil", "20ng", "civil_natural", "cuad"])
    s.set_defaults(fn=cmd_cache)
    s = sp.add_parser("embed-check"); s.add_argument("--dataset", required=True,
                                                    choices=["jigsaw", "civil", "20ng", "civil_natural", "cuad"])
    s.add_argument("--n", type=int, default=64); s.add_argument("--atol", type=float, default=1e-4)
    s.set_defaults(fn=cmd_embed_check)
    s = sp.add_parser("claims"); s.add_argument("--results-root", default=str(ROOT))
    s.add_argument("--index", default=str(ROOT / "repro/claims.json")); s.add_argument("--only", action="append")
    s.add_argument("--sensitivity-report", default=None,
                   help="write the original-vs-refit table for cluster-dependent claims (cold/cross tiers)")
    s.add_argument("--tier", default="saved", choices=["saved", "regen_same_platform", "regen_cold_clusters", "regen_cross_platform"])
    s.set_defaults(fn=cmd_claims)
    s = sp.add_parser("compare"); s.add_argument("--regen-root", required=True)
    s.add_argument("--baseline-ref", default="HEAD"); s.add_argument("--rtol", type=float, default=1e-6)
    s.add_argument("--atol", type=float, default=1e-9); s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
