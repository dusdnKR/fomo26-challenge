import json
import os
import re
import numpy as np
import pandas as pd
from monai.data import Dataset


# ── Modality vocabulary ───────────────────────────────────────────────────────
# Preprocessing writes one brain-extracted volume per sequence, in a folder whose
# LAST underscore-token is the modality:
#   <dataset>_<sub>_<ses>_<MODALITY>/mri/brainmask.nii.gz
# MODALITY_CLASSES maps that token -> class index for the modality-classification
# task ('modality' in --tasks, Methods track). Tokens outside the vocabulary map
# to -1 and are ignored by CrossEntropyLoss(ignore_index=-1).
# Both tracks pretrain on T1w and T2w only, so the vocabulary is exactly those.
MODALITY_CLASSES = ["t1w", "t2w"]
_MODALITY_ALIASES = {"t1": "t1w", "t2": "t2w"}


def _modality_to_index(mod_token):
    """Map a folder modality suffix (e.g. 'T1w', 't2') to a class index, or -1."""
    m = _MODALITY_ALIASES.get(str(mod_token).strip().lower(), str(mod_token).strip().lower())
    return MODALITY_CLASSES.index(m) if m in MODALITY_CLASSES else -1


def _split_modality(folder_name):
    """'PT001_X_sub-1_ses-1_T1w' -> ('PT001_X_sub-1_ses-1', 'T1w')."""
    base, sep, mod = folder_name.rpartition("_")
    return (base, mod) if sep else (folder_name, "")


def _load_subjects_from_txt(data_path, data_name):
    """Load the QC-passed subject list written by preprocessing/mriqc_qc.py."""
    if not data_name:
        return None, None

    repo_root = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(repo_root, "data", f"{data_name}.txt"),
        os.path.join(data_path, f"{data_name}.txt"),
    ]

    txt_path = None
    for path in candidates:
        if os.path.isfile(path):
            txt_path = path
            break

    if txt_path is None:
        return None, candidates[0]

    subjects = set()
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first = line.split(",", 1)[0].strip()
            subject = first.split()[0].strip()
            if subject:
                subjects.add(subject)
    return subjects, txt_path


def _load_age(data_path):
    """Map subject folder name -> z-scored age from participants.tsv.

    Returns np.nan when age is missing; that sentinel is masked out of the loss.

    The tsv ``dataset`` column uses ``/`` where folder names use ``_``, and folder
    names carry an optional ``_run-N`` token the tsv key lacks (stripped by the
    caller). participants.tsv contains non-UTF-8 bytes, so it is read as latin-1.
    """
    tsv_path = os.path.join(data_path, "participants.tsv")
    if not os.path.isfile(tsv_path):
        print("participants.tsv : not found - age labels unavailable")
        return {}, 0.0, 1.0

    df = pd.read_csv(tsv_path, sep="\t", dtype=str, encoding="latin-1")
    ages = pd.to_numeric(df["age"], errors="coerce").to_numpy(dtype=np.float64)
    valid = ages[np.isfinite(ages)]
    age_mean = float(valid.mean()) if valid.size else 0.0
    age_std = float(valid.std()) if valid.size else 1.0
    if not np.isfinite(age_std) or age_std < 1e-6:
        age_std = 1.0

    # Key by <dataset>_<sub>_<ses> WITHOUT the modality suffix, so every modality
    # of the same session shares one age label.
    keys = (df["dataset"].str.replace("/", "_", regex=False)
            + "_" + df["participant_id"] + "_" + df["session_id"])
    lut = {}
    for key, age in zip(keys, ages):
        age_norm = (age - age_mean) / age_std if np.isfinite(age) else np.nan
        lut[str(key)] = np.float32(age_norm)
    return lut, age_mean, age_std


# Fixed output dims of SSLHead_Swin's feat/radiomics heads. Used to zero-fill
# targets for subjects whose seg-derived CSVs are unavailable (Methods-track data
# is skull-strip only and has none), so remove_zerotensor() in main.py skips
# those losses per sample.
FEAT_DIM = 566  # nfeats_global (440) + nfeats_local (126)
RAD_DIM = 72    # radiomics_texture columns


def _load_csv_or_none(path):
    if not os.path.isfile(path):
        return None
    return pd.read_csv(path, index_col="subject").fillna(0)


def _readable(path):
    """True if `path` resolves to a non-empty file (stat follows symlinks)."""
    try:
        return os.stat(path).st_size > 0
    except OSError:
        return False


def get_brain_dataset(args, transform):
    data = []

    # Expose modality-vocabulary size for SSLHead_Swin's modality head.
    args.n_modalities = len(MODALITY_CLASSES)

    # When a sequence has no tabular targets of its own (T2w never gets
    # FastSurfer morphometry), fall back to the same session's <borrow> volume
    # and, failing that, zero-fill rather than dropping the sample.
    # remove_zerotensor() in main.py drops all-zero targets per sample.
    borrow = getattr(args, "borrow_labels_from", None) or None
    if borrow:
        print(f"tabular fallback : missing rows retried as *_{borrow}, then zero-filled")

    data_path = args.data_path
    selected_subjects, txt_file = _load_subjects_from_txt(data_path, getattr(args, "data", None))
    # os.scandir gets is_dir() from the readdir entry, so listing 171k subject
    # folders costs one pass instead of 171k stat() round-trips.
    with os.scandir(data_path) as it:
        all_subjects = [e.name for e in it if e.is_dir()]
    filtered_subjects = [
        s for s in all_subjects
        if selected_subjects is None or str(s) in selected_subjects
    ]

    print(f"subjects before txt filter: {len(all_subjects)}")
    if selected_subjects is None:
        print(f"subjects after txt filter: {len(filtered_subjects)} (txt not applied: {txt_file})")
    else:
        print(f"txt applied: {txt_file}")
        print(f"subjects listed in txt: {len(selected_subjects)}")
        print(f"subjects after txt filter: {len(filtered_subjects)}")

    # Tabular targets. Absent for the Methods track (skull-strip only data);
    # present for the Open track, whose atlas/morphometry/radiomics targets come
    # from the corpus assembled by preprocessing/build_open_track_root.py.
    feat_df = _load_csv_or_none(os.path.join(data_path, "results/nfeats_global.csv"))
    loc_df = _load_csv_or_none(os.path.join(data_path, "results/nfeats_local.csv"))
    rad_df = _load_csv_or_none(os.path.join(data_path, "results/radiomics_texture.csv"))
    for name, df in [("nfeats_global.csv", feat_df), ("nfeats_local.csv", loc_df),
                     ("radiomics_texture.csv", rad_df)]:
        print(f"{name} : not found - feat/texture targets zero-filled" if df is None
              else f"{name} : {len(df)} subjects")

    # Z-score radiomics so texture_loss has the same scale as the other tasks.
    if rad_df is not None:
        rad_mean = rad_df.mean()
        rad_std = rad_df.std().replace(0, 1)
        rad_df = ((rad_df - rad_mean) / rad_std).fillna(0)

    age_lut, age_mean, age_std = _load_age(data_path)
    if age_lut:
        print(f"participants.tsv : {len(age_lut)} subjects "
              f"(age z-score mean={age_mean:.1f}, std={age_std:.1f})")

    # Probing image/atlas existence is 2 stat() calls per subject; at 171k
    # subjects, across DDP ranks and concurrent runs, that alone can take longer
    # than an epoch. The answer only changes when the dataset directory changes,
    # so cache it next to the data and reuse it.
    cache_path = os.path.join(data_path, "_file_index.json")
    file_index = None
    if os.path.isfile(cache_path):
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            if cached.get("n_subjects") == len(all_subjects):
                file_index = cached["index"]
                print(f"file index : loaded {len(file_index)} entries from cache")
            else:
                print("file index : cache stale (subject count changed) - rebuilding")
        except Exception as e:
            print(f"file index : cache unreadable ({e}) - rebuilding")
    if file_index is None:
        file_index = {}
        for s in all_subjects:
            mri = os.path.join(data_path, s, "mri")
            try:
                with os.scandir(mri) as it:
                    names = {e.name for e in it}
            except OSError:
                continue
            # A name appearing in mri/ is not proof the volume is readable: a
            # dangling symlink is listed by scandir, and LoadImaged then kills the
            # whole DDP group with FileNotFoundError. Confirm with a stat (which
            # follows the link) before admitting the subject.
            if "brainmask.nii.gz" in names and _readable(
                    os.path.join(mri, "brainmask.nii.gz")):
                file_index[s] = "aparc+aseg.nii.gz" in names
        print(f"file index : built {len(file_index)} entries")
        try:
            tmp = cache_path + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump({"n_subjects": len(all_subjects), "index": file_index}, f)
            os.replace(tmp, cache_path)   # atomic: safe under concurrent ranks
        except Exception as e:
            print(f"file index : could not write cache ({e})")

    for subject in filtered_subjects:
        sub_path = os.path.join(data_path, subject)
        image = os.path.join(sub_path, "mri/brainmask.nii.gz")
        atlas = os.path.join(sub_path, "mri/aparc+aseg.nii.gz")
        has_atlas = file_index.get(subject)
        if has_atlas is None:      # no brainmask for this subject
            continue

        # Row key for the tabular targets: the subject itself, or - with
        # --borrow-labels-from - the same session's other sequence, whose
        # morphometry/radiomics describe the same brain on the same day.
        def _row_key(df):
            if df is None:
                return None
            if subject in df.index:
                return subject
            if borrow:
                alt = _split_modality(subject)[0] + "_" + borrow
                if alt in df.index:
                    return alt
            return None

        k_feat, k_loc, k_rad = _row_key(feat_df), _row_key(loc_df), _row_key(rad_df)
        # A CSV that exists but doesn't list this subject excludes it; a CSV
        # that is entirely absent does not. Under --borrow-labels-from the
        # sample is kept and the head skipped.
        if not borrow:
            if feat_df is not None and k_feat is None:
                continue
            if loc_df is not None and k_loc is None:
                continue
            if rad_df is not None and k_rad is None:
                continue

        if k_feat is not None and k_loc is not None:
            features = np.concatenate([feat_df.loc[k_feat].values,
                                       loc_df.loc[k_loc].values]).reshape(1, -1)
        else:
            features = np.zeros((1, FEAT_DIM), dtype=np.float32)

        if k_rad is not None:
            radiomics = rad_df.loc[k_rad].values.reshape(1, -1)
        else:
            radiomics = np.zeros((1, RAD_DIM), dtype=np.float32)

        # Strip the modality token before the age lookup so all sequences of a
        # session share one demographic label. NaN age / -1 modality sentinels
        # are masked out in the loss.
        base_key, mod_token = _split_modality(subject)
        lut_key = re.sub(r"_run-\d+", "", base_key)
        age = age_lut.get(lut_key, np.float32(np.nan))
        modality = np.int64(_modality_to_index(mod_token))

        item = {
            "image": image,
            "features": features,
            "radiomics": radiomics,
            "age": age,
            "modality": modality,
        }
        # Omit "label" entirely (rather than pointing at a missing file) when
        # there is no atlas - LoadImaged(allow_missing_keys=True) and
        # image.get('label') downstream treat an absent key as "no atlas".
        if has_atlas:
            item["label"] = atlas
        data.append(item)

    print("subjects after data validity checks:", len(data))
    return Dataset(data=data, transform=transform)
