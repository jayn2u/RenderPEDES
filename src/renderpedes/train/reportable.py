"""Common fail-closed boundary for synthetic-only reported results.

Provenance is embedded in artifacts, never inferred from their filename. Legacy
artifacts without this record must be audited/regenerated before reportable use.
"""
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

KEY = "reportable_provenance"
REAL = {"cuhk-pedes", "icfg-pedes", "rstpreid"}


class ReportableError(ValueError):
    """An artifact or operation crosses the synthetic-only reporting boundary."""


def _config(config):
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    return {"diagnostic_only": True}


def _reasons(config, diag=False):
    c = _config(config)
    reasons = []
    if c.get("diagnostic_only", False):
        reasons.append("explicit diagnostic-only operation")
    if diag:
        reasons.append("diagnostic-transfer oracle generation")
    if c.get("train_dataset", "synthetic") != "synthetic" or c.get("dataset", "custom") in REAL:
        reasons.append("real training data")
    validation = c.get("val_datasets", ())
    if not isinstance(validation, (list, tuple)):
        reasons.append("invalid validation metadata")
        validation = ()
    if any(name != "synthetic" for name in validation):
        reasons.append("real validation selection")
    if c.get("select_on", "mean") not in ("mean", "synthetic"):
        reasons.append("real select_on")
    if c.get("time_target_dataset", "synthetic") not in ("", "synthetic"):
        reasons.append("real timing target")
    return reasons


def require_provenance(payload, *, label="artifact"):
    if not isinstance(payload, dict):
        raise ReportableError(f"{label}: missing reportable provenance")
    if (_oracle(payload) or payload.get("diagnostic_only") is True
            or str(payload.get("label", "")).startswith("DIAGNOSTIC")
            or payload.get("status") == "DIAGNOSTIC"):
        raise ReportableError(f"{label}: contradictory diagnostic/oracle/real metadata")
    for key in ("checkpoint", "source", "sources", "init_checkpoint", "resume"):
        if "real_best.pt" in str(payload.get(key, "")).lower():
            raise ReportableError(f"{label}: oracle checkpoint reference is forbidden")
    p = payload.get(KEY)
    if not isinstance(p, dict) or p.get("version") != 1:
        raise ReportableError(f"{label}: missing reportable provenance; legacy/model-only weights require an audit")
    if p.get("eligible") is not True or p.get("training") != "synthetic" or p.get("selection") != "synthetic" or p.get("exclusions") != []:
        raise ReportableError(f"{label}: diagnostic/oracle/real-trained or selected artifact is excluded from reporting")
    if not isinstance(p.get("parents"), list):
        raise ReportableError(f"{label}: incomplete parent lineage")
    for parent in p["parents"]:
        require_provenance({KEY: parent}, label=label)
    return p


def _oracle(payload):
    if not isinstance(payload, dict):
        return False
    return ("diag" in payload or "real_best" in payload or payload.get("oracle") is True
            or payload.get("selection") in ("real", "oracle")
            or bool(_reasons(payload.get("config", {})))
            or bool(_reasons({key: payload[key] for key in ("train_dataset", "val_datasets", "select_on", "time_target_dataset") if key in payload})))


def load_checkpoint(path, *, reportable=True):
    import torch
    path = Path(path)
    if path.name.lower() == "real_best.pt" or path.resolve().name.lower() == "real_best.pt":
        raise ReportableError(f"{path}: oracle real_best.pt is forbidden")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    # An oracle remains forbidden after renaming, even in diagnostic reuse.
    if isinstance(payload, dict) and ("diag" in payload or payload.get("oracle") is True):
        raise ReportableError(f"{path}: embedded oracle metadata is forbidden")
    if reportable:
        if _oracle(payload):
            raise ReportableError(f"{path}: embedded real/diagnostic training or selection metadata")
        require_provenance(payload, label=str(path))
    return payload


def provenance(config=None, *, parents=(), exclusions=()):
    reasons = list(exclusions)
    if config is not None:
        reasons.extend(_reasons(config))
    parents = list(parents)
    if any(p.get("eligible") is not True for p in parents):
        reasons.append("excluded parent lineage")
    return {"version": 1, "eligible": not reasons, "training": "synthetic" if not reasons else "excluded",
            "selection": "synthetic" if not reasons else "excluded", "exclusions": sorted(set(reasons)), "parents": parents}


def inputs(config, paths):
    diagnostic = getattr(config, "diagnostic_only", False)
    parents = []
    for path in paths:
        if path is not None:
            payload = load_checkpoint(path, reportable=not diagnostic)
            parents.append(payload.get(KEY, provenance(exclusions=("unverified legacy parent",))))
    return provenance(config if diagnostic else None, parents=parents)


REAL_ANCHORS = {"C2-RealAnchor-20261115": "cuhk-pedes"}
REAL_ANCHOR_EXCLUSION = "real-anchor training on the official CUHK-PEDES train split"


def real_anchor_boundary(config, diag=False):
    """Explicit real-trained reference provenance (docs/c2_c3_prereg.md, Real anchor).

    The record is never synthetic-reportable: require_provenance rejects it, so
    the anchor cannot enter a synthetic table. It is validated only by
    require_real_anchor_provenance.
    """
    c = _config(config)
    serial = c.get("real_anchor")
    if serial not in REAL_ANCHORS:
        raise ReportableError(f"unregistered real anchor: {serial!r}")
    dataset = REAL_ANCHORS[serial]
    if diag or c.get("diagnostic_only"):
        raise ReportableError("real anchor refuses diagnostic flags; it is a separately labelled reference")
    if c.get("dataset") != dataset:
        raise ReportableError(f"real anchor {serial} trains only on {dataset}")
    for key, expected in (("init_checkpoint", None), ("lora_rank", 0), ("train_persona", "both"), ("train_id_fraction", 1.0),
                          ("train_source_ratio", None), ("retain_epoch_snapshots", False), ("epoch_snapshot_manifest", None)):
        if c.get(key, expected) != expected:
            raise ReportableError(f"real anchor requires {key}={expected!r}")
    if not c.get("data_root"):
        raise ReportableError("real anchor requires an explicit data_root")
    from .data import resolve_dataset
    annotations, image_root, _ = resolve_dataset(dataset, c.get("data_root"), None, None)
    if Path(c.get("annotations")) != annotations or Path(c.get("image_root")) != image_root:
        raise ReportableError("real anchor annotations/images must be the official benchmark files under data_root")
    if c.get("resume") is not None:
        parent = require_real_anchor_provenance(load_checkpoint(c["resume"], reportable=False), label=str(c["resume"]))
        if parent.get("real_anchor") != serial:
            raise ReportableError("real anchor resume lineage mismatch")
    return {"version": 1, "eligible": False, "training": "real_anchor", "selection": "final_epoch", "real_anchor": serial,
            "train_split": f"{dataset}:train", "exclusions": [REAL_ANCHOR_EXCLUSION], "parents": []}


def require_real_anchor_provenance(payload, *, label="artifact"):
    if not isinstance(payload, dict):
        raise ReportableError(f"{label}: missing real-anchor provenance")
    p = payload.get(KEY)
    if (not isinstance(p, dict) or p.get("version") != 1 or p.get("training") != "real_anchor" or p.get("eligible") is not False
            or p.get("selection") != "final_epoch" or p.get("real_anchor") not in REAL_ANCHORS or p.get("exclusions") != [REAL_ANCHOR_EXCLUSION]
            or p.get("parents") != []):
        raise ReportableError(f"{label}: not an explicit real-anchor artifact")
    if "diag" in payload or "real_best" in payload or payload.get("oracle") is True:
        raise ReportableError(f"{label}: embedded oracle metadata is forbidden")
    return p


C1_SCALE_ARMS = {"C1-N-20261115": 9668, "C1-2N-20261115": 19336, "C1-H-20261116": 4834, "C1-Q-20261116": 2417,
                 "C1-E-20261116": 1208, "C1-S-20261116": 604, "C1-T-20261116": 302, "C1-U-20261116": 151}
C1_SCALE_EXCLUSION = "C1 count-matched real CUHK-PEDES train subset (not the full official split)"
C1_SCALE_PREFIX = "C1-N-v1:20261115|cuhk-pedes|"


def _manifest_images(path, serial, annotations):
    from ..gen.fingerprint import sha256_file
    from .subset import select_paths_by_sha

    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text())
    expected_n = C1_SCALE_ARMS[serial]
    images = manifest.get("images")
    if (manifest.get("serial") != serial or manifest.get("n") != expected_n
            or not isinstance(images, list) or len(images) != expected_n or len(set(images)) != expected_n):
        raise ReportableError(f"C1 scale {serial} manifest does not match the preregistered subset")
    digest = __import__("hashlib").sha256(json.dumps(images, separators=(",", ":")).encode()).hexdigest()
    if manifest.get("images_sha256") != digest:
        raise ReportableError(f"C1 scale {serial} manifest image hash mismatch")
    if manifest.get("annotation_sha256") != sha256_file(annotations):
        raise ReportableError(f"C1 scale {serial} manifest annotation hash mismatch")
    selection = manifest.get("selection") or {}
    if selection.get("algorithm") != "sha256_asc" or selection.get("prefix") != C1_SCALE_PREFIX or selection.get("tie_break") != "bytewise_path":
        raise ReportableError(f"C1 scale {serial} manifest uses an unregistered selection rule")
    rows = json.loads(Path(annotations).read_text())
    key = "file_path" if "file_path" in rows[0] else "img_path"
    train_paths = [row[key] for row in rows if row["split"] == "train"]
    if images != select_paths_by_sha(train_paths, expected_n, C1_SCALE_PREFIX):
        raise ReportableError(f"C1 scale {serial} manifest is not the preregistered SHA prefix of the official train split")
    return manifest, digest


def c1_scale_boundary(config, diag=False):
    """Count-matched real CUHK subset (docs/c1_scale_prereg.md). Never synthetic-reportable."""
    c = _config(config)
    serial = c.get("c1_scale")
    if serial not in C1_SCALE_ARMS:
        raise ReportableError(f"unregistered C1 scale arm: {serial!r}")
    if c.get("real_anchor") is not None:
        raise ReportableError("C1 scale and the real anchor cannot share a run")
    if diag or c.get("diagnostic_only"):
        raise ReportableError("C1 scale refuses diagnostic flags")
    if c.get("dataset") != "cuhk-pedes":
        raise ReportableError(f"C1 scale {serial} trains only on cuhk-pedes")
    for key, expected in (("init_checkpoint", None), ("lora_rank", 0), ("train_persona", "both"), ("train_id_fraction", 1.0),
                          ("train_source_ratio", None), ("retain_epoch_snapshots", False), ("epoch_snapshot_manifest", None)):
        if c.get(key, expected) != expected:
            raise ReportableError(f"C1 scale requires {key}={expected!r}")
    if c.get("train_num_samples") is None:
        raise ReportableError("C1 scale requires train_num_samples")
    if not c.get("data_root"):
        raise ReportableError("C1 scale requires an explicit data_root")
    if not c.get("train_image_manifest"):
        raise ReportableError("C1 scale requires a frozen train image manifest")
    from .data import resolve_dataset
    annotations, image_root, _ = resolve_dataset("cuhk-pedes", c.get("data_root"), None, None)
    if Path(c.get("annotations")) != annotations or Path(c.get("image_root")) != image_root:
        raise ReportableError("C1 scale annotations/images must be the official benchmark files under data_root")
    manifest, digest = _manifest_images(c.get("train_image_manifest"), serial, annotations)
    if c.get("resume") is not None:
        parent = require_c1_scale_provenance(load_checkpoint(c["resume"], reportable=False), label=str(c["resume"]))
        if parent.get("c1_scale") != serial or parent.get("images_sha256") != digest:
            raise ReportableError("C1 scale resume lineage mismatch")
    return {"version": 1, "eligible": False, "training": "c1_scale", "selection": "final_epoch", "c1_scale": serial,
            "train_split": "cuhk-pedes:train", "images_count": C1_SCALE_ARMS[serial], "images_sha256": digest,
            "exclusions": [C1_SCALE_EXCLUSION], "parents": []}


def require_c1_scale_provenance(payload, *, label="artifact"):
    if not isinstance(payload, dict):
        raise ReportableError(f"{label}: missing C1-scale provenance")
    p = payload.get(KEY)
    if (not isinstance(p, dict) or p.get("version") != 1 or p.get("training") != "c1_scale" or p.get("eligible") is not False
            or p.get("selection") != "final_epoch" or p.get("c1_scale") not in C1_SCALE_ARMS
            or p.get("images_count") != C1_SCALE_ARMS.get(p.get("c1_scale"))
            or not isinstance(p.get("images_sha256"), str) or len(p.get("images_sha256") or "") != 64
            or p.get("exclusions") != [C1_SCALE_EXCLUSION] or p.get("parents") != [] or p.get("train_split") != "cuhk-pedes:train"):
        raise ReportableError(f"{label}: not an explicit C1-scale artifact")
    if "diag" in payload or "real_best" in payload or payload.get("oracle") is True:
        raise ReportableError(f"{label}: embedded oracle metadata is forbidden")
    return p


def training_boundary(config, diag=False, *, include_selected=True):
    cfg = _config(config)
    if cfg.get("defer_test") and diag:
        raise ReportableError("--defer-test cannot be combined with --diag-transfer")
    if cfg.get("real_anchor") is not None and cfg.get("c1_scale") is not None:
        raise ReportableError("real anchor and C1 scale cannot share a run")
    if cfg.get("c1_scale") is not None:
        return c1_scale_boundary(config, diag)
    if cfg.get("real_anchor") is not None:
        return real_anchor_boundary(config, diag)
    reasons = _reasons(config, diag)
    if not getattr(config, "diagnostic_only", False):
        from .data import assert_synthetic_location
        try:
            locations = [getattr(config, name, "") for name in ("annotations", "image_root")]
            assert_synthetic_location(*locations, *(Path(value).resolve() for value in locations))
        except ValueError as error:
            raise ReportableError(str(error)) from error
    if not getattr(config, "diagnostic_only", False):
        synthetic_records(config, ("train", "val"))
    if reasons and not getattr(config, "diagnostic_only", False):
        raise ReportableError("synthetic-only reporting refuses " + ", ".join(reasons) + "; use --diagnostic-only for excluded research")
    paths = [getattr(config, name, None) for name in ("init_checkpoint", "init_adapters", "resume")]
    selected = Path(config.run_dir) / "best.pt"
    if include_selected and selected.exists():
        paths.append(selected)
    p = inputs(config, paths)
    return provenance(config, parents=p["parents"], exclusions=("diagnostic-transfer oracle generation",) if diag else ())


def evaluation_boundary(config, checkpoint=None):
    return inputs(config, (checkpoint,))


def selection_boundary(config, paths):
    """Synthetic validation/alpha/timing selection, distinct from real-test eval."""
    run = training_boundary(config, include_selected=False)
    parents = inputs(config, paths)
    return provenance(parents=(run, parents))


def synthetic_records(config, splits):
    """Read used annotation paths without constructing datasets or opening images."""
    import json
    from .data import assert_synthetic_location
    annotations = Path(config.annotations)
    locations = [annotations, Path(config.image_root)]
    try:
        assert_synthetic_location(*locations, *(path.resolve() for path in locations))
        if not annotations.is_file():
            return
        records = json.loads(annotations.read_text())
        for record in records:
            if record.get("split") not in splits:
                continue
            key = getattr(config, "image_key", None) or ("file_path" if "file_path" in record else "img_path")
            image = Path(record[key])
            resolved = (Path(config.image_root) / image).resolve()
            assert_synthetic_location(image, resolved)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ReportableError(f"synthetic-only annotation boundary: {error}") from error


def reject_oracle_origins(payload, *, label="artifact"):
    """Reject known oracle origins even in explicitly diagnostic result tables."""
    if not isinstance(payload, dict):
        return
    if "diag" in payload or "real_best" in payload or payload.get("oracle") is True:
        raise ReportableError(f"{label}: embedded oracle metadata is forbidden")
    for key in ("checkpoint", "source", "sources", "init_checkpoint", "resume"):
        if "real_best.pt" in str(payload.get(key, "")).lower():
            raise ReportableError(f"{label}: oracle checkpoint reference is forbidden")
