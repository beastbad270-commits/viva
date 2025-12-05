"""
Soil Classification Pipeline with Stacking Ensemble
====================================================

A comprehensive machine learning pipeline for soil classification using:
- Advanced feature extraction (color moments, LBP, HOG, Gabor filters, etc.)
- 9 optimized models with GridSearchCV hyperparameter tuning
- Stacking ensemble with out-of-fold predictions
- Robust preprocessing and feature selection
- Multiprocessing support for efficient feature extraction
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import time
import warnings
import multiprocessing as mp
from collections import Counter
from typing import List, Tuple, Sequence, cast

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from skimage.feature import local_binary_pattern, hog

from sklearn.preprocessing import RobustScaler, PowerTransformer, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, classification_report
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone, BaseEstimator

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    SMOTE = None  # type: ignore
    print("Warning: imbalanced-learn not available. Install with: pip install imbalanced-learn")

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Path Configuration
TRAIN_DIR = "train"
TEST_DIR = "test"
TRAIN_CSV = "train/train.csv"
CACHE_DIR = "feature_cache"

# Image Processing
IMG_SIZE = 150  # Larger size for better feature quality

# Execution Settings
RANDOM_STATE = 42
USE_MULTIPROCESSING = True
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
NFOLDS = 5  # For stacking cross-validation

# Hyperparameter Search Spaces
# Random Forest
RF_N_EST = [300, 400]
RF_MAX_DEPTH = [20, 25, None]
RF_MIN_SAMPLES_SPLIT = [2, 5]
RF_MIN_SAMPLES_LEAF = [1, 2]

# Extra Trees
ET_N_EST = [300, 400]
ET_MAX_DEPTH = [20, 25, None]
ET_MIN_SAMPLES_SPLIT = [2, 5]

# Gradient Boosting (reduced for speed)
GB_N_EST = [100, 150]
GB_LR = [0.1, 0.15]
GB_MAX_DEPTH = [3, 5]
GB_SUBSAMPLE = [0.8, 1.0]

# Histogram Gradient Boosting
HISTGB_N_EST = [200, 300]
HISTGB_LR = [0.08, 0.1]
HISTGB_MAX_DEPTH = [5, 7]

# AdaBoost
ADA_N_EST = [100, 200]
ADA_LR = [0.5, 1.0]

# SVM
SVM_C = [10.0, 15.0, 20.0]
SVM_GAMMA = ["scale", 0.01]

# KNN
KNN_N = [5, 7, 9]
KNN_WEIGHTS = ["uniform", "distance"]
KNN_METRIC = ["euclidean", "manhattan"]

# Create cache directory
os.makedirs(CACHE_DIR, exist_ok=True)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def color_moments(channel: np.ndarray) -> List[float]:
    """
    Calculate statistical moments for image channel.

    Args:
        channel: 1D array of pixel values

    Returns:
        List of [mean, std, skewness, kurtosis]
    """
    ch = channel.astype(float)
    mean = np.mean(ch)
    std = np.std(ch)
    n = ch.size

    if std <= 0 or n == 0:
        return [float(mean), float(std), 0.0, 0.0]

    z = (ch - mean) / std
    skew = float(np.sum(z ** 3) / n)
    kurt = float(np.sum(z ** 4) / n - 3.0)
    return [float(mean), float(std), skew, kurt]


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================


def extract_features_single(img_path: str) -> np.ndarray | None:
    """
    Extract comprehensive features from a single image.

    Returns:
        numpy array of features or None if error
    """
    try:
        # Load and resize image
        img = cv2.imread(img_path)
        if img is None:
            return None

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        feats: List[float] = []

        # --- Color Features ---
        # RGB color moments (12 features)
        for i in range(3):
            ch = img[:, :, i].ravel()
            feats.extend(color_moments(ch))

        # HSV mean/std (6 features)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for i in range(3):
            ch = hsv[:, :, i].ravel()
            feats.extend([float(np.mean(ch)), float(np.std(ch))])

        # LAB mean/std (6 features)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        for i in range(3):
            ch = lab[:, :, i].ravel()
            feats.extend([float(np.mean(ch)), float(np.std(ch))])

        # YCrCb statistics (9 features)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        for i in range(3):
            ch = ycrcb[:, :, i].ravel()
            feats.extend(
                [float(np.mean(ch)), float(np.std(ch)), float(np.median(ch))]
            )

        # --- Texture Features ---
        # Local Binary Pattern (18 features)
        radius = 2
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method="uniform")
        lbp_hist, _ = np.histogram(
            lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2)
        )
        lbp_hist = lbp_hist.astype(float)
        if lbp_hist.sum() > 0:
            lbp_hist /= lbp_hist.sum()
        feats.extend(cast(Sequence[float], lbp_hist.tolist()))

        # Histogram of Oriented Gradients (128 features)
        hog_vec = hog(
            gray,
            pixels_per_cell=(16, 16),
            cells_per_block=(1, 1),
            feature_vector=True,
        )
        if hog_vec.size >= 128:
            hog_vec = hog_vec[:128]
        else:
            hog_vec = np.pad(hog_vec, (0, 128 - hog_vec.size))
        feats.extend(
            cast(Sequence[float], hog_vec.astype(float).tolist())
        )

        # Gabor filters for texture (16 features)
        for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
            for frequency in [0.1, 0.2]:
                kernel = cv2.getGaborKernel(
                    (21, 21),
                    4.0,
                    theta,
                    10.0,
                    frequency,
                    0,
                    ktype=cv2.CV_32F,
                )
                filtered = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
                feats.extend(
                    [float(np.mean(filtered)), float(np.std(filtered))]
                )

        # Texture contrast and homogeneity (3 features)
        feats.extend(
            [float(np.std(gray)), float(np.var(gray)), float(gray.mean())]
        )

        # --- Gradient and Edge Features ---
        # Sobel gradients (2 features)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(sobelx ** 2 + sobely ** 2)
        feats.extend([float(np.mean(grad)), float(np.std(grad))])

        # Laplacian (2 features)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        feats.extend(
            [float(np.mean(np.abs(lap))), float(np.var(lap))]
        )

        # Canny edges (2 features)
        edges = cv2.Canny(gray, 50, 150)
        feats.extend(
            [float(edges.mean()), float(edges.sum() / edges.size)]
        )

        # --- Histogram Features ---
        # Gray histogram (32 features)
        hist_gray = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
        hist_gray = hist_gray.astype(float)
        if hist_gray.sum() > 0:
            hist_gray /= hist_gray.sum()
        feats.extend(cast(Sequence[float], hist_gray.tolist()))

        # Color histograms (24 features: 8 bins × 3 channels)
        for i in range(3):
            h = cv2.calcHist([img], [i], None, [8], [0, 256]).flatten()
            h = h.astype(float)
            if h.sum() > 0:
                h /= h.sum()
            feats.extend(cast(Sequence[float], h.tolist()))

        # --- Shape Features ---
        # Hu moments (7 features)
        hu = cv2.HuMoments(cv2.moments(gray)).flatten()
        hu_log = np.sign(hu) * np.log1p(np.abs(hu))
        feats.extend(
            cast(Sequence[float], hu_log.astype(float).tolist())
        )

        # Convert to numpy and handle edge cases
        feats_arr = np.array(feats, dtype=float)
        feats_arr = np.nan_to_num(
            feats_arr, nan=0.0, posinf=0.0, neginf=0.0
        )
        return feats_arr

    except Exception as e:
        print(f"Error extracting {img_path}: {e}")
        return None


def _extract_seq(file_list: List[str], folder: str) -> Tuple[np.ndarray, List[str]]:
    """Sequential feature extraction (fallback when multiprocessing fails)."""
    X_list: List[np.ndarray] = []
    files: List[str] = []
    feat_dim: int | None = None

    for f in tqdm(file_list, desc="Extracting features"):
        path = os.path.join(folder, f)
        res = extract_features_single(path)
        if res is None:
            if feat_dim is None:
                print(
                    f"Skipping {f} - could not extract features and no baseline dimension yet."
                )
                continue
            res = np.zeros(feat_dim, dtype=float)
        else:
            if feat_dim is None:
                feat_dim = int(res.shape[0])

        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        X_list.append(res)
        files.append(f)

    if not X_list:
        raise RuntimeError("No features could be extracted from any images.")

    X = np.vstack(X_list)
    return X, files


def extract_features(
    file_list: List[str],
    folder: str,
    cache_path: str,
    use_mp: bool = USE_MULTIPROCESSING,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract features from images with caching and optional multiprocessing.
    """
    # Check cache first
    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return data["X"], list(data["files"])

    print(
        f"Extracting {len(file_list)} features (IMG_SIZE={IMG_SIZE}) using {N_JOBS} workers..."
    )

    files: List[str] = list(file_list)

    # Attempt multiprocessing for speed
    if use_mp and N_JOBS > 1 and len(files) > 20:
        try:
            ctx = mp.get_context("spawn")
            paths = [os.path.join(folder, f) for f in files]

            with ctx.Pool(N_JOBS) as pool:
                results = list(
                    tqdm(
                        pool.imap(extract_features_single, paths),
                        total=len(paths),
                        desc="Processing",
                    )
                )

            # First pass: find feature dimension
            feat_dim: int | None = None
            for res in results:
                if res is not None:
                    feat_dim = int(res.shape[0])
                    break

            if feat_dim is None:
                raise RuntimeError("All feature extractions returned None.")

            # Second pass: replace None with zeros, clean NaNs
            X_list: List[np.ndarray] = []
            for res in results:
                if res is None:
                    arr = np.zeros(feat_dim, dtype=float)
                else:
                    arr = np.nan_to_num(
                        res, nan=0.0, posinf=0.0, neginf=0.0
                    )
                X_list.append(arr)

            X = np.vstack(X_list)
            print(f"Parallel extraction complete. Shape: {X.shape}")
        except Exception as e:
            print(f"Multiprocessing failed, falling back to sequential: {e}")
            X, files = _extract_seq(files, folder)
    else:
        X, files = _extract_seq(files, folder)

    # Cache for future use
    np.savez_compressed(cache_path, X=X, files=np.array(files))
    return X, files


# ============================================================================
# MODEL TRAINING UTILITIES
# ============================================================================


def get_oof_preds(
    models: Sequence[BaseEstimator],
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = NFOLDS,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Generate out-of-fold predictions for stacking ensemble.
    """
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )
    n_samples = X.shape[0]
    n_classes = len(np.unique(y))
    oof_probas_per_model: List[np.ndarray] = [
        np.zeros((n_samples, n_classes), dtype=float) for _ in models
    ]

    for fold_index, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  Fold {fold_index}/{n_splits}")
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        # Apply SMOTE if available
        if SMOTE_AVAILABLE and SMOTE is not None:
            class_counts = Counter(y_tr)
            min_count = min(class_counts.values())
            k_neighbors = min(3, max(1, min_count - 1))
            sm = SMOTE(
                random_state=RANDOM_STATE, k_neighbors=k_neighbors
            )
            X_tr_sm, y_tr_sm = sm.fit_resample(X_tr, y_tr)
        else:
            X_tr_sm, y_tr_sm = X_tr, y_tr

        # Train each model
        for m_i, model in enumerate(models):
            m: BaseEstimator = clone(model)
            if isinstance(m, (SVC, RidgeClassifier)):
                m = CalibratedClassifierCV(m, cv=3)
            m.fit(X_tr_sm, y_tr_sm)
            proba = m.predict_proba(X_val)  # type: ignore[attr-defined]
            oof_probas_per_model[m_i][val_idx] = proba

    oof_concat = np.hstack(oof_probas_per_model)
    return oof_probas_per_model, oof_concat


# ============================================================================
# MAIN EXECUTION PIPELINE
# ============================================================================


def main() -> None:
    """
    Main execution pipeline for soil classification.
    """
    start_time = time.time()

    # ========================================================================
    # STAGE 1: Data Loading and Feature Extraction
    # ========================================================================
    print("\n" + "=" * 80)
    print("STAGE 1: DATA LOADING AND FEATURE EXTRACTION")
    print("=" * 80)

    # Load training data
    df = pd.read_csv(TRAIN_CSV)
    df.columns = df.columns.str.strip()
    img_col, label_col = df.columns[0], df.columns[1]
    files = df[img_col].astype(str).tolist()
    labels = df[label_col].astype(str).tolist()

    # Extract train features (with caching)
    cache_train = os.path.join(CACHE_DIR, f"train_feat_{IMG_SIZE}.npz")
    X_all, cached_files = extract_features(files, TRAIN_DIR, cache_train)

    # Align labels with cached file order
    if not np.array_equal(np.array(files), np.array(cached_files)):
        idx_map = {f: i for i, f in enumerate(files)}
        labels = [labels[idx_map[f]] for f in cached_files]

    y = np.array(labels)
    print(f"Feature shape: {X_all.shape}")
    print(f"Classes: {np.unique(y)}")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # ========================================================================
    # STAGE 2: Preprocessing and Feature Selection
    # ========================================================================
    print("\n" + "=" * 80)
    print("STAGE 2: PREPROCESSING AND FEATURE SELECTION")
    print("=" * 80)

    # Train/validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_all,
        y_enc,
        test_size=0.15,
        stratify=y_enc,
        random_state=RANDOM_STATE,
    )
    print(
        f"Train size: {X_tr.shape[0]}, Validation size: {X_val.shape[0]}"
    )

    # Preprocessing pipeline
    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    rs = RobustScaler()
    X_tr = pt.fit_transform(X_tr)
    X_tr = rs.fit_transform(X_tr)
    X_val = pt.transform(X_val)
    X_val = rs.transform(X_val)
    print(f"Preprocessed shapes: {X_tr.shape}, {X_val.shape}")

    # Feature selection using Random Forest importance
    print("Selecting features using Random Forest importance...")
    sel_est = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    )
    sel_est.fit(X_tr, y_tr)
    selector = SelectFromModel(sel_est, threshold="median", prefit=True)
    X_tr_sel = selector.transform(X_tr)
    X_val_sel = selector.transform(X_val)
    print(f"After feature selection: {X_tr_sel.shape}")

    # ========================================================================
    # STAGE 3: Hyperparameter Tuning
    # ========================================================================
    print("\n" + "=" * 80)
    print("STAGE 3: COMPREHENSIVE HYPERPARAMETER TUNING - 9 MODELS")
    print("=" * 80)

    tuned_models: List[BaseEstimator] = []
    model_names: List[str] = []
    cv_scores: List[float] = []

    # Model 1: Random Forest
    print("\n[1/9] Tuning Random Forest...")
    rf_params = {
        "n_estimators": RF_N_EST,
        "max_depth": RF_MAX_DEPTH,
        "min_samples_split": RF_MIN_SAMPLES_SPLIT,
        "min_samples_leaf": RF_MIN_SAMPLES_LEAF,
        "max_features": ["sqrt", "log2"],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        rf_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    rf_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {rf_grid.best_params_}")
    print(f"Best CV score: {rf_grid.best_score_:.4f}")
    tuned_models.append(rf_grid.best_estimator_)
    model_names.append("RandomForest")
    cv_scores.append(float(rf_grid.best_score_))

    # Model 2: Extra Trees
    print("\n[2/9] Tuning Extra Trees...")
    et_params = {
        "n_estimators": ET_N_EST,
        "max_depth": ET_MAX_DEPTH,
        "min_samples_split": ET_MIN_SAMPLES_SPLIT,
        "max_features": ["sqrt", "log2"],
    }
    et_grid = GridSearchCV(
        ExtraTreesClassifier(
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        et_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    et_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {et_grid.best_params_}")
    print(f"Best CV score: {et_grid.best_score_:.4f}")
    tuned_models.append(et_grid.best_estimator_)
    model_names.append("ExtraTrees")
    cv_scores.append(float(et_grid.best_score_))

    # Model 3: Gradient Boosting
    print("\n[3/9] Tuning Gradient Boosting (reduced search for speed)...")
    gb_params = {
        "n_estimators": GB_N_EST,
        "learning_rate": GB_LR,
        "max_depth": GB_MAX_DEPTH,
        "subsample": GB_SUBSAMPLE,
    }
    gb_grid = GridSearchCV(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        gb_params,
        cv=2,
        n_jobs=4,
        verbose=2,
        scoring="accuracy",
    )
    gb_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {gb_grid.best_params_}")
    print(f"Best CV score: {gb_grid.best_score_:.4f}")
    tuned_models.append(gb_grid.best_estimator_)
    model_names.append("GradientBoosting")
    cv_scores.append(float(gb_grid.best_score_))

    # Model 4: Histogram Gradient Boosting
    print("\n[4/9] Tuning HistGradientBoosting...")
    hgb_params = {
        "max_iter": HISTGB_N_EST,
        "learning_rate": HISTGB_LR,
        "max_depth": HISTGB_MAX_DEPTH,
    }
    hgb_grid = GridSearchCV(
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        hgb_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    hgb_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {hgb_grid.best_params_}")
    print(f"Best CV score: {hgb_grid.best_score_:.4f}")
    tuned_models.append(hgb_grid.best_estimator_)
    model_names.append("HistGradientBoosting")
    cv_scores.append(float(hgb_grid.best_score_))

    # Model 5: AdaBoost
    print("\n[5/9] Tuning AdaBoost...")
    ada_params = {"n_estimators": ADA_N_EST, "learning_rate": ADA_LR}
    ada_grid = GridSearchCV(
        AdaBoostClassifier(random_state=RANDOM_STATE),
        ada_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    ada_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {ada_grid.best_params_}")
    print(f"Best CV score: {ada_grid.best_score_:.4f}")
    tuned_models.append(ada_grid.best_estimator_)
    model_names.append("AdaBoost")
    cv_scores.append(float(ada_grid.best_score_))

    # Model 6: SVM
    print("\n[6/9] Tuning SVM...")
    svm_params = {"C": SVM_C, "gamma": SVM_GAMMA}
    svm_grid = GridSearchCV(
        SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            cache_size=500,
            random_state=RANDOM_STATE,
        ),
        svm_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    svm_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {svm_grid.best_params_}")
    print(f"Best CV score: {svm_grid.best_score_:.4f}")
    tuned_models.append(svm_grid.best_estimator_)
    model_names.append("SVM")
    cv_scores.append(float(svm_grid.best_score_))

    # Model 7: K-Nearest Neighbors
    print("\n[7/9] Tuning KNN...")
    knn_params = {
        "n_neighbors": KNN_N,
        "weights": KNN_WEIGHTS,
        "metric": KNN_METRIC,
    }
    knn_grid = GridSearchCV(
        KNeighborsClassifier(n_jobs=-1),
        knn_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    knn_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {knn_grid.best_params_}")
    print(f"Best CV score: {knn_grid.best_score_:.4f}")
    tuned_models.append(knn_grid.best_estimator_)
    model_names.append("KNN")
    cv_scores.append(float(knn_grid.best_score_))

    # Model 8: Bagging Classifier
    print("\n[8/9] Tuning Bagging Classifier...")
    bag_params = {
        "n_estimators": [50, 100],
        "max_samples": [0.8, 1.0],
        "max_features": [0.8, 1.0],
    }
    bag_grid = GridSearchCV(
        BaggingClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        bag_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    bag_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {bag_grid.best_params_}")
    print(f"Best CV score: {bag_grid.best_score_:.4f}")
    tuned_models.append(bag_grid.best_estimator_)
    model_names.append("Bagging")
    cv_scores.append(float(bag_grid.best_score_))

    # Model 9: Ridge Classifier
    print("\n[9/9] Tuning Ridge Classifier...")
    ridge_params = {"alpha": [0.1, 1.0, 10.0, 100.0]}
    ridge_grid = GridSearchCV(
        RidgeClassifier(random_state=RANDOM_STATE),
        ridge_params,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring="accuracy",
    )
    ridge_grid.fit(X_tr_sel, y_tr)
    print(f"Best params: {ridge_grid.best_params_}")
    print(f"Best CV score: {ridge_grid.best_score_:.4f}")
    tuned_models.append(ridge_grid.best_estimator_)
    model_names.append("Ridge")
    cv_scores.append(float(ridge_grid.best_score_))

    # Print tuning summary
    print("\n" + "=" * 80)
    print("MODEL TUNING SUMMARY")
    print("=" * 80)
    for name, score in zip(model_names, cv_scores):
        print(f"{name:25s}: {score:.4f}")

    # Select top 5 models for stacking
    top_indices = np.argsort(cv_scores)[-5:][::-1]
    base_models: List[BaseEstimator] = [tuned_models[i] for i in top_indices]
    base_names = [model_names[i] for i in top_indices]
    print(f"\nTop 5 models selected for stacking: {base_names}")

    # ========================================================================
    # STAGE 4: STACKING ENSEMBLE
    # ========================================================================
    print("\n" + "=" * 80)
    print("STAGE 4: STACKING ENSEMBLE")
    print("=" * 80)

    # Generate out-of-fold predictions
    print("Generating out-of-fold predictions...")
    oof_per_model, oof_concat = get_oof_preds(
        base_models, X_tr_sel, y_tr, n_splits=NFOLDS
    )
    print(f"OOF predictions shape: {oof_concat.shape}")

    # Train meta-learner on OOF predictions
    print("Training meta-learner (Logistic Regression)...")
    meta = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    meta.fit(oof_concat, y_tr)

    # Train base models on full training set for validation
    print("\nTraining base models on full training data...")
    k_neighbors: int = 3
    if SMOTE_AVAILABLE and SMOTE is not None:
        class_counts = Counter(y_tr)
        min_count = min(class_counts.values())
        k_neighbors = min(3, max(1, min_count - 1))
        sm = SMOTE(
            random_state=RANDOM_STATE, k_neighbors=k_neighbors
        )
        X_tr_sm, y_tr_sm = sm.fit_resample(X_tr_sel, y_tr)
    else:
        X_tr_sm, y_tr_sm = X_tr_sel, y_tr

    base_trained: List[BaseEstimator] = []
    val_probas: List[np.ndarray] = []
    for model in base_models:
        m: BaseEstimator = clone(model)
        if isinstance(m, (SVC, RidgeClassifier)):
            m = CalibratedClassifierCV(m, cv=3)
        m.fit(X_tr_sm, y_tr_sm)
        base_trained.append(m)
        val_probas.append(
            m.predict_proba(X_val_sel)  # type: ignore[attr-defined]
        )

    # Stacked validation prediction
    val_concat = np.hstack(val_probas)
    y_val_pred_stack = meta.predict(val_concat)
    acc_stack = accuracy_score(y_val, y_val_pred_stack)

    print(f"\nStacked ensemble validation accuracy: {acc_stack:.4f}")
    print("\nClassification Report (Stacked):")
    print(
        classification_report(
            y_val, y_val_pred_stack, target_names=le.classes_
        )
    )

    # Evaluate individual base models
    print("\nIndividual base model validation accuracies:")
    single_accs: List[float] = []
    for i, (m, name) in enumerate(zip(base_trained, base_names)):
        preds = np.argmax(val_probas[i], axis=1)
        acc = accuracy_score(y_val, preds)
        single_accs.append(float(acc))
        print(f"  {name:25s}: {acc:.4f}")

    best_single_idx = int(np.argmax(single_accs))
    print(
        f"\nBest single model: {base_names[best_single_idx]} ({single_accs[best_single_idx]:.4f})"
    )

    # ========================================================================
    # STAGE 5: FINAL TRAINING AND TEST PREDICTIONS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STAGE 5: FINAL TRAINING AND TEST PREDICTIONS")
    print("=" * 80)

    # Retrain on full dataset
    print("Retraining all components on full training data...")
    X_full = pt.fit_transform(X_all)
    X_full = rs.fit_transform(X_full)
    X_full_sel = selector.transform(X_full)

    if SMOTE_AVAILABLE and SMOTE is not None:
        sm_full = SMOTE(
            random_state=RANDOM_STATE, k_neighbors=k_neighbors
        )
        X_full_sm, y_full_sm = sm_full.fit_resample(X_full_sel, y_enc)
    else:
        X_full_sm, y_full_sm = X_full_sel, y_enc

    # Train final models
    final_models: List[BaseEstimator] = []
    for model in base_models:
        m: BaseEstimator = clone(model)
        if isinstance(m, (SVC, RidgeClassifier)):
            m = CalibratedClassifierCV(m, cv=3)
        m.fit(X_full_sm, y_full_sm)
        final_models.append(m)

    # Extract and process test features
    print("\nExtracting test features...")
    test_files = sorted(
        [
            f
            for f in os.listdir(TEST_DIR)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
    )
    cache_test = os.path.join(CACHE_DIR, f"test_feat_{IMG_SIZE}.npz")
    X_test_all, test_cached_files = extract_features(
        test_files, TEST_DIR, cache_test
    )

    X_test = pt.transform(X_test_all)
    X_test = rs.transform(X_test)
    X_test_sel = selector.transform(X_test)
    print(f"Test features shape: {X_test_sel.shape}")

    # Generate predictions
    print("\nGenerating predictions...")
    test_probas = [
        m.predict_proba(X_test_sel)  # type: ignore[attr-defined]
        for m in final_models
    ]
    test_concat = np.hstack(test_probas)
    preds_stack = meta.predict(test_concat)

    # Weighted-average ensemble as fallback
    val_weights = np.array(single_accs, dtype=float)
    if val_weights.sum() == 0:
        val_weights = np.ones_like(val_weights)
    val_weights /= val_weights.sum()

    avg_proba = np.zeros_like(test_probas[0])
    for w, p in zip(val_weights, test_probas):
        avg_proba += w * p
    preds_avg = np.argmax(avg_proba, axis=1)

    # Use weighted average if stacking underperforms
    if acc_stack < single_accs[best_single_idx]:
        print("\nStacking underperformed best single model.")
        print("Using weighted-average ensemble for final predictions.")
        final_idx = preds_avg
    else:
        print("\nUsing stacked ensemble for final predictions.")
        final_idx = preds_stack

    # Create submission file
    final_labels = le.inverse_transform(final_idx)
    submission = pd.DataFrame(
        {img_col: test_cached_files, label_col: final_labels}
    )
    submission.to_csv("submission.csv", index=False)

    # ========================================================================
    # Pipeline Complete
    # ========================================================================
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print("Submission saved to: submission.csv")
    print(f"Total samples: {len(final_labels)}")
    print(f"Total runtime: {elapsed/60:.1f} minutes")
    print("=" * 80)


if __name__ == "__main__":
    main()
