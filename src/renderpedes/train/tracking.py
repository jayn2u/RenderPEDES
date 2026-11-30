from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ..paths import repository_root

REAL_TEST_DATASETS = ("cuhk-pedes", "icfg-pedes", "rstpreid")
STATUS_KINDS = ("generation", "filter", "caption", "evaluate", "eval", "backfill", "plan")
_ID_RE = re.compile(r"^[A-Za-z0-9]{8,128}$")
_SECRET_KEY = re.compile(r"(^|_)(api[_-]?key|token|secret|password|authorization|credential)($|_)", re.I)
_FORBIDDEN_STATUS = {None, "", "completed", "finished", "success"}
SYNC_ATTEMPTS = 8
SYNC_RETRY_SECONDS = 2.0
SYNC_RETRY_MAX_SECONDS = 16.0
# W&B's summary JSON can move a finite binary64 by at most a couple of ULPs.
# The 2026-11-11 P9a s0 read differed by <= 2 ULP (max relative error 1.9e-16).
SUMMARY_FLOAT_MAX_ULP = 2
# Canonical wire tokens. JSON null and {} do not survive W&B summary readback:
# null keys are omitted, and an empty mapping is returned as SummarySubDict.
SEED_SCOPE_N1 = "n1_no_seed"
SOURCE_TIMESTAMP_SCOPE_EMPTY = "empty"
_WANDB_SUMMARY_MODULE = "wandb.apis.public.summary"


class NoOpTracker:
    def log(self, metrics, **kwargs):
        pass

    def summary(self, metrics):
        pass

    def log_test_only(self, dataset, metrics):
        pass

    def before_confirm(self, callback):
        callback()

    def postpone_confirm(self):
        self._postpone_confirm = True

    def confirm(self):
        self._postpone_confirm = False

    def finish(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.finish()


class RunTracker:
    def __init__(self, run, mode, identity):
        self._run = run
        self._mode = mode
        self._identity = identity
        self._summary_values = {}
        self._history_marker = None
        self._before_confirm = []
        self._postpone_confirm = False
        self._awaiting_confirm = False

    def log(self, metrics, **kwargs):
        clean = _scrub(dict(metrics))
        marker = hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:16]
        clean["sync/marker"] = marker
        self._history_marker = marker
        self._run.log(clean, **kwargs)

    def summary(self, metrics):
        clean = _scrub(dict(metrics))
        self._summary_values.update(clean)
        for key, value in clean.items():
            self._run.summary[key] = value

    def log_test_only(self, dataset, metrics):
        if dataset not in REAL_TEST_DATASETS:
            raise ValueError("test_only summary is only for the real test sets")
        payload = {f"test_only/{dataset}/{key}": value for key, value in dict(metrics).items()}
        payload["test_only/role"] = "report_only_not_for_selection"
        self.summary(payload)

    def before_confirm(self, callback):
        self._before_confirm.append(callback)

    def postpone_confirm(self):
        self._postpone_confirm = True

    def confirm(self):
        if not self._awaiting_confirm:
            raise RuntimeError("wandb confirmation is not pending")
        self._awaiting_confirm = False
        self._confirm_now()

    def finish(self):
        resume = self._identity.get("resume_dir")
        if resume and self._history_marker:
            Path(resume).mkdir(parents=True, exist_ok=True)
            (Path(resume) / "sync_marker.txt").write_text(self._history_marker + "\n")
        if self._history_marker is not None:
            self._run.summary["sync/marker"] = self._history_marker
        self._run.finish()
        try:
            for callback in self._before_confirm:
                callback()
        except Exception as exc:
            _write_sync_status(self._identity, "local_output_failed", str(exc))
            raise
        if self._mode != "required":
            return
        if self._postpone_confirm:
            self._awaiting_confirm = True
            _write_sync_status(self._identity, "awaiting_confirm", "")
            return
        self._confirm_now()

    def _confirm_now(self):
        try:
            _confirm_run(self._identity, dict(self._summary_values), self._history_marker)
        except Exception as exc:
            _write_sync_status(self._identity, "failed", str(exc))
            raise
        _write_sync_status(self._identity, "confirmed", "")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.finish()


def resolve_wandb_mode(disabled=False, mode=None):
    if mode not in (None, "off", "required", "default"):
        raise ValueError("wandb mode must be off, required, or default")
    if disabled and mode == "required":
        raise ValueError("pass only one of --no-wandb and --wandb required")
    if disabled or mode == "off":
        return "off"
    if mode == "required":
        return "required"
    return "default"


def stable_run_id(*, group, name, seed, job_type):
    payload = json.dumps(
        {"group": group or "", "name": name or "", "seed": seed, "job_type": job_type or ""},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def legacy_no_wandb_launchers(root):
    hits = []
    directory = Path(root) / "out" / "logs"
    if not directory.is_dir():
        return hits
    for path in sorted(directory.glob("*.sh")):
        if "--no-wandb" in path.read_text(encoding="utf-8", errors="replace"):
            hits.append(path.name)
    return hits


def create_tracker(config, cli_args=None, job_type="finetune", disabled=False, name=None, group=None, tags=None, resume_dir=None, mode=None, backfilled=False):
    resolved = resolve_wandb_mode(disabled, mode)
    _load_env(resolved)
    if resolved == "off":
        return NoOpTracker()
    if not os.environ.get("WANDB_API_KEY"):
        if resolved == "required":
            raise RuntimeError("wandb required but WANDB_API_KEY is absent")
        return NoOpTracker()
    import wandb

    arguments = {key: value for key, value in (cli_args or {}).items() if not callable(value)}
    settings = json.loads(json.dumps({**arguments, **asdict(config), "cli_args": arguments}, default=str))
    settings = _scrub(settings)
    run_name = name or arguments.get("name") or Path(getattr(config, "run_dir", "run")).name
    run_group = group if group is not None else arguments.get("wandb_group")
    seed = getattr(config, "seed", arguments.get("seed"))
    identity_id = stable_run_id(group=run_group, name=run_name, seed=seed, job_type=job_type)
    run_id, id_source = (None, None)
    if resume_dir is not None:
        run_id, id_source = _persisted_id(resume_dir, identity_id, resolved)
    commit = _git_head()
    if commit is not None:
        settings["commit"] = commit
    prereg = arguments.get("prereg")
    if prereg:
        settings["prereg"] = prereg
        prereg_path = Path(prereg)
        if prereg_path.is_file():
            settings["prereg_sha256"] = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    settings["seed"] = seed
    settings["backfilled"] = bool(backfilled)
    settings["live"] = resolved == "required" and not backfilled
    settings["config_sha256"] = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
    root = repository_root()
    directory = root / "out" / "wandb"
    directory.mkdir(parents=True, exist_ok=True)
    run_tags = list(tags or [])
    if backfilled:
        for tag in ("backfilled", "not-live"):
            if tag not in run_tags:
                run_tags.append(tag)
    elif resolved == "required" and "live" not in run_tags:
        run_tags.append("live")
    entity = os.environ.get("WANDB_ENTITY")
    project = os.environ.get("WANDB_PROJECT", "RenderPEDES")
    init = {"entity": entity, "project": project, "name": run_name, "config": settings, "dir": str(directory), "job_type": job_type}
    if run_id is not None:
        init.update(id=run_id, resume="allow")
    if run_group is not None:
        init["group"] = run_group
    if run_tags:
        init["tags"] = run_tags
    if resolved == "required":
        online = _online_settings(wandb)
        if online is not None:
            init["settings"] = online
    try:
        run = wandb.init(**init)
    except Exception as exc:
        if resolved == "required":
            _fail(exc)
        raise
    if resolved == "required":
        _require_online(run)
    return RunTracker(run, resolved, {"entity": entity, "project": project, "id": run_id, "id_source": id_source, "resume_dir": None if resume_dir is None else str(resume_dir)})


def _wire_summary(summary):
    """Replace JSON values W&B summary readback does not preserve.

    An int seed stays an int. A record with no seed is n=1 and is marked
    seed_scope=n1_no_seed with the null seed omitted. An empty timestamp
    mapping is marked source_timestamp_scope=empty and the mapping is omitted.
    A non-empty timestamp mapping is unchanged.
    """
    wired = dict(summary)
    if "seed" in wired and wired["seed"] is None:
        del wired["seed"]
        wired["seed_scope"] = SEED_SCOPE_N1
    stamps = wired.get("source_timestamp")
    if isinstance(stamps, dict) and len(stamps) == 0:
        del wired["source_timestamp"]
        wired["source_timestamp_scope"] = SOURCE_TIMESTAMP_SCOPE_EMPTY
    return wired


def record_status(config, *, kind, serial, status, metrics=None, source_timestamp=None, mode="required", name=None, group=None, seed=None, resume_dir=None, cli_args=None, backfilled=False, job_type=None, history=None):
    if kind not in STATUS_KINDS:
        raise ValueError("status kind must be generation, filter, caption, evaluate, eval, backfill, or plan")
    if status in _FORBIDDEN_STATUS:
        raise ValueError("status must name the source state and cannot be invented as completed")
    metrics = dict(metrics or {})
    if any(str(key).startswith("train/") for key in metrics):
        raise ValueError("status records do not carry train curves")
    summary = {"serial": serial, "kind": kind, "status": status, "backfilled": bool(backfilled), "live": mode == "required" and not backfilled}
    if source_timestamp is not None:
        summary["source_timestamp"] = source_timestamp
    summary.update(metrics)
    if seed is not None or "seed" not in summary:
        summary["seed"] = seed
    summary = _wire_summary(summary)
    history = _unseen_history(history or [], group or serial, name or serial, seed, job_type or ("backfill" if backfilled else kind), resume_dir, mode, backfilled)
    tracker = create_tracker(
        config, cli_args, job_type or ("backfill" if backfilled else kind), name=name or serial, group=group or serial,
        resume_dir=resume_dir, mode=mode, backfilled=backfilled, tags=[kind, str(serial)],
    )
    with tracker:
        for point in history or []:
            tracker.log(dict(point))
        tracker.summary(_scrub(summary))
    return summary


def _load_env(mode):
    from dotenv import load_dotenv

    explicit = os.environ.get("RENDERPEDES_ENV_FILE")
    if explicit:
        path = Path(explicit)
        if path.name != ".env":
            raise ValueError("RENDERPEDES_ENV_FILE must be a file named .env")
        if not path.is_file():
            if mode == "required":
                raise RuntimeError("wandb required but RENDERPEDES_ENV_FILE is missing")
            return
        load_dotenv(path, override=False)
        return
    load_dotenv(repository_root() / ".env", override=False)


def _persisted_id(resume_dir, stable, mode):
    if resume_dir is None:
        return stable, "stable"
    path = Path(resume_dir) / "wandb_id.txt"
    if path.is_file():
        found = path.read_text().strip()
        if not _ID_RE.fullmatch(found):
            if mode == "required":
                raise RuntimeError("wandb required but wandb_id.txt is not a stable run id")
            return stable, "stable"
        return found, "file"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stable + "\n")
    return stable, "stable"


def _git_head():
    root = repository_root()
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    head = result.stdout.strip()
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", head):
        return None
    return head


def _online_settings(wandb):
    settings = getattr(wandb, "Settings", None)
    if settings is None:
        return None
    try:
        return settings(mode="online")
    except Exception:
        return None


def _require_online(run):
    if run is None:
        raise RuntimeError("wandb required but init returned no run")
    settings = getattr(run, "settings", None)
    online = getattr(settings, "mode", None)
    if online not in (None, "online"):
        raise RuntimeError(f"wandb required but run mode is {online}")


def _ordered_float_bits(value):
    bits = struct.unpack(">q", struct.pack(">d", value))[0]
    if bits < 0:
        return (1 << 63) - bits
    return bits


def _ulp_distance(left, right):
    return abs(_ordered_float_bits(left) - _ordered_float_bits(right))


def _exact_int_and_float(integer, real):
    if type(real) is not float or not math.isfinite(real):
        return False
    try:
        restored = int(real)
    except (OverflowError, ValueError):
        return False
    return restored == integer and float(integer) == real


def _is_wandb_summary_subdict(value):
    """W&B public summary nodes are SummarySubDict, not collections.abc.Mapping.

    The documented read protocol is keys() plus __getitem__.
    """
    kind = type(value)
    return kind.__module__ == _WANDB_SUMMARY_MODULE and kind.__name__ == "SummarySubDict"


def _plain_summary_mapping(value):
    if isinstance(value, dict):
        return value
    if _is_wandb_summary_subdict(value):
        return {key: value[key] for key in value.keys()}
    return None


def _values_match(expected, actual):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is bool and type(actual) is bool and expected == actual
    if isinstance(expected, str) or isinstance(actual, str):
        return type(expected) is str and type(actual) is str and expected == actual
    if isinstance(expected, int):
        if type(actual) is int:
            return expected == actual
        return _exact_int_and_float(expected, actual)
    if isinstance(expected, float):
        if type(actual) is float:
            if not math.isfinite(expected) or not math.isfinite(actual):
                return False
            return _ulp_distance(expected, actual) <= SUMMARY_FLOAT_MAX_ULP
        if type(actual) is int:
            return _exact_int_and_float(actual, expected)
        return False
    if isinstance(expected, Mapping):
        actual_mapping = _plain_summary_mapping(actual)
        if actual_mapping is None:
            return False
        return _mapping_match(dict(expected), actual_mapping)
    if isinstance(expected, list):
        if type(actual) is not list or len(actual) != len(expected):
            return False
        return all(_values_match(item, other) for item, other in zip(expected, actual))
    if expected is None:
        return actual is None
    return False


def _mapping_match(expected, actual):
    if set(expected) != set(actual):
        return False
    return all(_values_match(expected[key], actual[key]) for key in expected)


def _flattened_under(remote, key):
    prefix = key + "."
    return {name[len(prefix):]: value for name, value in remote.items() if name.startswith(prefix)}


def _flat_matches(flat, expected):
    grouped = {}
    for name, value in flat.items():
        head, separator, tail = name.partition(".")
        if not head:
            return False
        grouped.setdefault(head, {})[tail if separator else ""] = value
    if set(grouped) != set(expected):
        return False
    for head, expected_value in expected.items():
        parts = grouped[head]
        leaf = "" in parts
        if leaf and len(parts) != 1:
            return False
        if isinstance(expected_value, Mapping):
            if leaf:
                if not isinstance(parts[""], Mapping) or not _mapping_match(dict(expected_value), dict(parts[""])):
                    return False
            else:
                nested = {tail: value for tail, value in parts.items()}
                if not _flat_matches(nested, dict(expected_value)):
                    return False
        elif not leaf or not _values_match(expected_value, parts[""]):
            return False
    return True


def _seed_scope_matches(remote, expected):
    if expected != SEED_SCOPE_N1:
        return _summary_scalar_matches(remote, "seed_scope", expected)
    if "seed" in remote and remote["seed"] is not None:
        return False
    actual = remote.get("seed_scope")
    return actual in (None, SEED_SCOPE_N1)


def _empty_timestamp_scope_matches(remote, expected):
    if expected != SOURCE_TIMESTAMP_SCOPE_EMPTY:
        return _summary_scalar_matches(remote, "source_timestamp_scope", expected)
    if _flattened_under(remote, "source_timestamp"):
        return False
    if "source_timestamp" in remote:
        plain = _plain_summary_mapping(remote["source_timestamp"])
        if plain is None or len(plain) != 0:
            return False
    actual = remote.get("source_timestamp_scope")
    return actual in (None, SOURCE_TIMESTAMP_SCOPE_EMPTY)


def _summary_scalar_matches(remote, key, expected):
    flat = _flattened_under(remote, key)
    if flat or key not in remote:
        return False
    if key == "seed" and type(expected) is int and remote.get("seed_scope") == SEED_SCOPE_N1:
        return False
    return _values_match(expected, remote[key])


def _summary_matches(remote, key, expected):
    if key == "seed_scope":
        return _seed_scope_matches(remote, expected)
    if key == "source_timestamp_scope":
        return _empty_timestamp_scope_matches(remote, expected)
    parent_present = key in remote
    parent = remote[key] if parent_present else None
    flat = _flattened_under(remote, key)
    if isinstance(expected, Mapping):
        parent_mapping = _plain_summary_mapping(parent) if parent_present else None
        if parent_present and parent_mapping is None:
            return False
        nested_ok = _mapping_match(dict(expected), parent_mapping) if parent_present else False
        flat_ok = _flat_matches(flat, dict(expected)) if flat else False
        if parent_present and flat:
            return nested_ok and flat_ok
        if parent_present:
            return nested_ok
        return flat_ok
    return _summary_scalar_matches(remote, key, expected)


def _sync_pause(attempt):
    delay = min(SYNC_RETRY_SECONDS * (2 ** attempt), SYNC_RETRY_MAX_SECONDS)
    if delay > 0:
        time.sleep(delay)


def _write_sync_status(identity, status, detail):
    resume = None if not identity else identity.get("resume_dir")
    if not resume:
        return
    path = Path(resume)
    path.mkdir(parents=True, exist_ok=True)
    (path / "wandb_sync_status.json").write_text(json.dumps({"status": status, "detail": detail}) + "\n")


def _scan_values(found, key):
    scan = getattr(found, "scan_history", None)
    if not callable(scan):
        raise RuntimeError("wandb required but full history scan is unavailable")
    try:
        rows = scan(keys=[key], page_size=1000, use_cache=False)
    except TypeError:
        rows = scan(keys=[key], page_size=1000)
    values = []
    for row in rows:
        if isinstance(row, dict) and row.get(key) is not None:
            values.append(row.get(key))
    return values


def _confirm_run(identity, summary_values, history_marker):
    import wandb

    if not identity.get("id"):
        raise RuntimeError("wandb required but the run has no id to confirm")
    path = f"{identity['entity']}/{identity['project']}/{identity['id']}"
    last = None
    for attempt in range(SYNC_ATTEMPTS):
        try:
            found = wandb.Api().run(path)
        except Exception as exc:
            last = exc
            found = None
        if found is not None:
            remote = getattr(found, "summary", {}) or {}
            try:
                remote = dict(remote)
            except (TypeError, ValueError):
                remote = {}
            mismatched = [key for key, value in summary_values.items() if not _summary_matches(remote, key, value)]
            history_ok = history_marker is None
            summary_marker_ok = history_marker is None or remote.get("sync/marker") == history_marker
            if history_marker is not None:
                try:
                    history_ok = history_marker in _scan_values(found, "sync/marker")
                except Exception as exc:
                    last = exc
                    history_ok = False
            if not mismatched and history_ok and summary_marker_ok:
                return
            detail = []
            if mismatched:
                detail.append("summary " + ", ".join(mismatched))
            if not summary_marker_ok:
                detail.append("summary marker")
            if not history_ok:
                detail.append("history marker")
            last = RuntimeError("wandb required but sync is incomplete: " + "; ".join(detail))
        if attempt + 1 < SYNC_ATTEMPTS:
            _sync_pause(attempt)
    if isinstance(last, RuntimeError) and str(last).startswith("wandb required but sync is incomplete"):
        raise last
    if last is not None and not isinstance(last, RuntimeError):
        _fail_sync(last)
    raise RuntimeError("wandb required but sync is incomplete")


def remote_source_steps(entity, project, run_id):
    import wandb

    try:
        found = wandb.Api().run(f"{entity}/{project}/{run_id}")
    except Exception as exc:
        text = str(exc).lower()
        if "not found" in text or "404" in text:
            return set()
        _fail_sync(exc)
    if found is None:
        return set()
    try:
        values = _scan_values(found, "source_step")
    except Exception as exc:
        _fail_sync(exc)
    return set(values)


def confirm_marker(run_id, marker, entity=None, project=None):
    import wandb

    entity = entity or os.environ.get("WANDB_ENTITY")
    project = project or os.environ.get("WANDB_PROJECT", "RenderPEDES")
    last = None
    for attempt in range(SYNC_ATTEMPTS):
        try:
            found = wandb.Api().run(f"{entity}/{project}/{run_id}")
            summary = getattr(found, "summary", {}) or {}
            try:
                summary = dict(summary)
            except (TypeError, ValueError):
                summary = {}
            history_ok = found is not None and marker in _scan_values(found, "sync/marker")
            summary_ok = summary.get("sync/marker") == marker
            if history_ok and summary_ok:
                return
            missing = []
            if not summary_ok:
                missing.append("summary marker")
            if not history_ok:
                missing.append("history marker")
            last = RuntimeError("wandb required but sync is incomplete: " + "; ".join(missing))
        except Exception as exc:
            last = exc
        if attempt + 1 < SYNC_ATTEMPTS:
            _sync_pause(attempt)
    if isinstance(last, RuntimeError) and str(last).startswith("wandb required but sync is incomplete"):
        raise last
    if last is not None:
        _fail_sync(last)
    raise RuntimeError("wandb required but sync is incomplete: history marker")


def _unseen_history(history, group, name, seed, job_type, resume_dir, mode, backfilled):
    points = []
    for point in history:
        step = point.get("source_step")
        if not step:
            continue
        points.append(dict(point))
    if not points or not backfilled or mode != "required":
        return points
    run_id = stable_run_id(group=group, name=name, seed=seed, job_type=job_type)
    if resume_dir is not None:
        path = Path(resume_dir) / "wandb_id.txt"
        if path.is_file() and _ID_RE.fullmatch(path.read_text().strip() or ""):
            run_id = path.read_text().strip()
    seen = remote_source_steps(os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_PROJECT", "RenderPEDES"), run_id)
    return [point for point in points if point["source_step"] not in seen]


def _fail_sync(exc):
    text = str(exc)
    key = os.environ.get("WANDB_API_KEY")
    if key and key in text:
        text = text.replace(key, "[redacted]")
    lowered = text.lower()
    kind = type(exc).__name__.lower()
    if "auth" in kind or "unauthorized" in lowered or "401" in lowered:
        raise RuntimeError(f"wandb required but authentication failed: {text}") from None
    if "not found" in lowered or "404" in lowered:
        raise RuntimeError("wandb required but the run was not readable after finish") from None
    raise RuntimeError(f"wandb required but sync failed: network: {text}") from None


def _fail(exc):
    text = str(exc)
    key = os.environ.get("WANDB_API_KEY")
    if key and key in text:
        text = text.replace(key, "[redacted]")
    raise RuntimeError(f"wandb required but the operation failed: {text}") from None


def _scrub(value):
    key = os.environ.get("WANDB_API_KEY")
    if isinstance(value, dict):
        return {str(name): _scrub(item) for name, item in value.items() if not _SECRET_KEY.search(str(name))}
    if isinstance(value, (list, tuple)):
        return [_scrub(item) for item in value]
    if isinstance(value, str) and key and key in value:
        return value.replace(key, "[redacted]")
    return value
