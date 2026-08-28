# Importing libraries,
import onnxruntime
import scipy.io as sio  # Used for loading .mat files
import numpy as np  # Used for array operations
import sklearn.metrics as skm  # Used for metrics
import time  # Used for time statistic
import fcbf  # Used for feature evaluation: FCBF method
import pandas as pd  # Used for array operations
import matplotlib.pyplot as plt  # Used for plots
import onnxruntime as ort  # Used for testing ONNX model
import onnx
import os  # Used for managing files
from skl2onnx import to_onnx  # Used for ONNX framework export
from sklearn.ensemble import RandomForestClassifier  # Used for the RF classification
from sklearn.ensemble import GradientBoostingClassifier  # Used for the GB classification
from sklearn.utils.class_weight import compute_sample_weight  # Used for the calculation of sample weights
from sklearn.metrics import ConfusionMatrixDisplay  # Used for the confusion matrix display

# Definitions
TRAIN_RATIO = 0.8  # Train-test data ratio
WINDOW_SIZE_SW = 2048  # Window size for sliding window
STEP_SIZE_SW = 1024  # Step size for sliding window
FCBF_BIN = 10  # Discretization bin size for FCBF calculation
SU_THRESHOLD = 0.1  # Symmetric Uncertanity threshold for FCBF


# Importing Matlab format data function,
def import_mat_data():
    # Create a dictionary and import the vibration data,
    # .ravel() flattens the (N,1) column vector returned by loadmat into (N,)
    tempDataset = {
        "Healthy_1HP": sio.loadmat('data/Normal_1HP.mat')['X098_DE_time'].ravel(),
        "Healthy_2HP": sio.loadmat('data/Normal_2HP.mat')['X099_DE_time'].ravel(),
        "Healthy_3HP": sio.loadmat('data/Normal_3HP.mat')['X100_DE_time'].ravel(),

        "IR_7mil_1HP": sio.loadmat('data/7mil_1HP/IR007_1.mat')['X110_DE_time'].ravel(),
        "IR_7mil_2HP": sio.loadmat('data/7mil_2HP/IR007_2.mat')['X111_DE_time'].ravel(),
        "IR_7mil_3HP": sio.loadmat('data/7mil_3HP/IR007_3.mat')['X112_DE_time'].ravel(),
        "IR_21mil_1HP": sio.loadmat('data/21mil_1HP/IR021_1.mat')['X214_DE_time'].ravel(),
        "IR_21mil_2HP": sio.loadmat('data/21mil_2HP/IR021_2.mat')['X215_DE_time'].ravel(),
        "IR_21mil_3HP": sio.loadmat('data/21mil_3HP/IR021_3.mat')['X217_DE_time'].ravel(),

        "B_7mil_1HP": sio.loadmat('data/7mil_1HP/B007_1.mat')['X123_DE_time'].ravel(),
        "B_7mil_2HP": sio.loadmat('data/7mil_2HP/B007_2.mat')['X124_DE_time'].ravel(),
        "B_7mil_3HP": sio.loadmat('data/7mil_3HP/B007_3.mat')['X125_DE_time'].ravel(),
        "B_21mil_1HP": sio.loadmat('data/21mil_1HP/B021_1.mat')['X227_DE_time'].ravel(),
        "B_21mil_2HP": sio.loadmat('data/21mil_2HP/B021_2.mat')['X228_DE_time'].ravel(),
        "B_21mil_3HP": sio.loadmat('data/21mil_3HP/B021_3.mat')['X229_DE_time'].ravel(),

        "OR_7mil_1HP": sio.loadmat('data/7mil_1HP/OR007_at_6_1.mat')['X136_DE_time'].ravel(),
        "OR_7mil_2HP": sio.loadmat('data/7mil_2HP/OR007_at_6_2.mat')['X137_DE_time'].ravel(),
        "OR_7mil_3HP": sio.loadmat('data/7mil_3HP/OR007_at_6_3.mat')['X138_DE_time'].ravel(),
        "OR_21mil_1HP": sio.loadmat('data/21mil_1HP/OR021_at_6_1.mat')['X239_DE_time'].ravel(),
        "OR_21mil_2HP": sio.loadmat('data/21mil_2HP/OR021_at_6_2.mat')['X240_DE_time'].ravel(),
        "OR_21mil_3HP": sio.loadmat('data/21mil_3HP/OR021_at_6_3.mat')['X241_DE_time'].ravel(),
    }

    # Return the dictionary,
    return tempDataset


# Extracting the sliding window,
def extract_sliding_window(data_1d, window_size_sw, step_size_sw):
    windows_list = []  # Create a list to store each window,

    # Loop through the given data,
    for start_idx in range(0, len(data_1d) - window_size_sw + 1, step_size_sw):
        end_idx = start_idx + window_size_sw  # Find the end index,
        temp_window = data_1d[start_idx:end_idx]  # Take a slice from the data,
        windows_list.append(temp_window)

    # If there weren't enough samples for even one window,
    if len(windows_list) == 0:
        return np.empty((0, window_size_sw))

    return np.array(windows_list)


# Creating the classification label by looking at the names of imported data,
def label_from_name(name):
    # Label according the name,
    if "Healthy_" in name:
        return 0
    elif "IR_" in name:
        return 1
    elif "B_" in name:
        return 2
    else:
        return 3  # "OR_"


# Creating sliding window and labeling the data,
def create_sw_and_label_and_split(data_dict, window_size, step_size, train_ratio=TRAIN_RATIO):
    # We create our sliding window in 'all_X' and corresponding labels in 'all_Y',
    all_train_X = []
    all_train_Y = []
    all_test_X = []
    all_test_Y = []

    # For each data in the dictionary, we split FIRST, then create sliding windows,
    for name, data_1d in data_dict.items():
        # 'name' is 'IR_7mil_1HP' etc.
        # 'data_1d' is the related 1-D raw signal.

        # 1. Step: split the raw signal by index before windowing,
        split_idx = int(len(data_1d) * train_ratio)
        train_segment = data_1d[:split_idx]
        test_segment = data_1d[split_idx:]

        # 2. Step: window each segment independently
        windows_train = extract_sliding_window(train_segment, window_size, step_size)
        windows_test = extract_sliding_window(test_segment, window_size, step_size)

        # 3. Step: label according to the file name,
        label = label_from_name(name)

        label_train = np.full(len(windows_train), label)
        label_test = np.full(len(windows_test), label)

        # Append sliding windows and corresponding labels,
        all_train_X.append(windows_train)
        all_train_Y.append(label_train)
        all_test_X.append(windows_test)
        all_test_Y.append(label_test)

    # Pool everything across all files into single train/test arrays,
    X_train = np.concatenate(all_train_X, axis=0)
    y_train = np.concatenate(all_train_Y, axis=0)
    X_test = np.concatenate(all_test_X, axis=0)
    y_test = np.concatenate(all_test_Y, axis=0)

    return X_train, y_train, X_test, y_test


# Extracting all time-domain features,
def extract_all_11_features(train_set):
    # Create a list of features for each SW given in the train_set,
    features_temp = []

    # Cover all SWs for train_set,
    for start_idx in range(0, len(train_set), 1):
        # Calculate features,
        feature_max = np.max(train_set[start_idx])
        feature_min = np.min(train_set[start_idx])
        feature_mean = np.mean(train_set[start_idx])
        feature_pp = feature_max - feature_min
        feature_variance = np.var(train_set[start_idx])
        feature_peak = np.max(np.abs(train_set[start_idx]))
        feature_std = np.std(train_set[start_idx])
        feature_rms = np.sqrt(np.mean(np.square(train_set[start_idx])))
        feature_kurtosis = (np.sum(np.power(train_set[start_idx] - feature_mean, 4)) /
                            np.multiply(len(train_set[start_idx]), np.power(feature_std, 4)))
        feature_cf = feature_peak / feature_rms
        feature_skewness = (np.sum(np.power(train_set[start_idx] - feature_mean, 3)) /
                            np.multiply(len(train_set[start_idx]), np.power(feature_std, 3)))

        # Create a list of features,
        feature_window = [feature_max, feature_min, feature_mean, feature_pp, feature_variance,
                          feature_peak, feature_std, feature_rms, feature_kurtosis, feature_cf, feature_skewness]

        # Append the feature list,
        features_temp.append(feature_window)

    return np.array(features_temp)


# Random Forest classification and prediction function,
def random_forest_fit(train_set, train_label, test_set):
    # Init. RF classification model
    cls = RandomForestClassifier(n_estimators=100, random_state=0,
                                 max_depth=10, max_features='sqrt',
                                 class_weight='balanced')

    # Train using feature set and label,
    start_time = time.time()  # Start timer
    cls.fit(train_set, train_label)  # Run the classifier
    end_time = time.time()  # Stop timer
    train_time_ms = (end_time - start_time) * 1000  # Find train time

    # Predict using feature set and label,
    start_time = time.time()  # Start timer
    y_predict_rf = cls.predict(test_set)  # Predict using the test dataset
    end_time = time.time()  # Stop timer
    prediction_time_ms = (end_time - start_time) * 1000  # Find prediction time

    return cls, y_predict_rf, train_time_ms, prediction_time_ms


# Gradient Boosting classification and prediction function,
def gradient_boosting_fit(train_set, train_label, test_set):
    # Init. GB classification model
    cls = GradientBoostingClassifier(n_estimators=50, random_state=0, learning_rate=0.2, max_depth=3,
                                     max_features='sqrt')

    # Handle imbalance in train data
    sample_weights = compute_sample_weight(class_weight='balanced', y=train_label)

    # Train using feature set and label,
    start_time = time.time()  # Start timer
    cls.fit(train_set, train_label, sample_weight=sample_weights)  # Run the classifier
    end_time = time.time()  # Stop timer
    train_time_ms = (end_time - start_time) * 1000  # Find train time

    # Predict using feature set and label,
    start_time = time.time()  # Start timer
    y_predict_gb = cls.predict(test_set)  # Predict using the test dataset
    end_time = time.time()  # Stop timer
    prediction_time_ms = (end_time - start_time) * 1000  # Find prediction time

    return cls, y_predict_gb, train_time_ms, prediction_time_ms


# FCBF calculation for feature evaluation,
def fcbf_calculate(train_set, train_label, feature_names):
    # Create data frame for train features
    train_features_df = pd.DataFrame(train_set, columns=feature_names)

    # Create data frame for train labels
    train_label_df = pd.Series(train_label, name="label")

    # Discretize for entropy calculations
    train_features_df_discretized = train_features_df.apply(
        lambda col: pd.qcut(col, q=FCBF_BIN, labels=False, duplicates="drop"))

    # Calculate FCBF,
    relevant_features, irrelevant_features, correlations = fcbf.fcbf(
        train_features_df_discretized, train_label_df, su_threshold=SU_THRESHOLD, base=2)

    return relevant_features, irrelevant_features, correlations


# Printing the FCBF metric,
def print_fcbf(train_features, train_labels, feature_names):
    # Calculate the FCBF,
    relevant_features, irrelevant_features, correlations = fcbf_calculate(train_features, train_labels, feature_names)

    # Print results,
    print("\n# ---- FCBF Results ---- #")
    print("Selected Features:", relevant_features)
    print("Dropped Features:", irrelevant_features)


# ONNX model export function,
def onnx_model_export(model, train_features, export_path):
    # Target settings for ST Edge AI tool,
    TARGET_OPSET = {"": 15, "ai.onnx.ml": 2}

    # ONNX/Embedded expects float32,
    train_features_f32 = train_features.astype(np.float32)

    # Convert scikit-learn model to ONNX model,
    onnx_model = to_onnx(model, train_features_f32[:1], target_opset=TARGET_OPSET, options={'zipmap': False})

    # Remove the probability output of the model to make compatible with ST Edge AI tool,
    onnx_model.graph.output.pop(1)

    # Check if old file exist, if so delete,
    if os.path.exists(export_path):
        os.remove(export_path)

    # Write to file,
    with open(export_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Verbose,
    print(f"---> Exported model to {export_path}")


# ONNX model verification function,
def onnx_model_verify(import_path, test_features, test_label, sklearn_predictions, model_name):
    # Convert the test features to float32,
    test_features_f32 = test_features.astype(np.float32)

    # Create session object,
    onnx_session = onnxruntime.InferenceSession(import_path, providers=["CPUExecutionProvider"])
    input_name = onnx_session.get_inputs()[0].name
    label_name = onnx_session.get_outputs()[0].name

    # Predict using the imported ONNX model,
    onnx_prediction = onnx_session.run([label_name], {input_name: test_features_f32})[0]

    # ONNX prediction and scikit-learn,
    prediction_mismatches = np.sum(onnx_prediction != sklearn_predictions)
    matches = prediction_mismatches == 0

    # Verbose,
    if matches:
        print(f"[{model_name}] PASSED: ONNX predictions match sklearn "
              f"predictions exactly on the test set.")
    else:
        print(f"[{model_name}] WARNING: ONNX predictions differ from scikit-lean predictions!")


# Export test sliding window data, test labels, and test raw data,
def save_test_data_and_label(test_features, test_label, raw_data):
    print("\n# ---- Exporting CSV for ST Edge AI Tool ---- #")

    # Check if old file exist, if so delete,
    if os.path.exists("test/X_test_features.csv"):
        os.remove("test/X_test_features.csv")

    # Save test features,
    pd.DataFrame(test_features).to_csv("test/X_test_features.csv", index=False, header=False)

    # Check if old file exist, if so delete,
    if os.path.exists("test/y_test_labels.csv"):
        os.remove("test/y_test_labels.csv")

    # Save predicted labels,
    pd.DataFrame(test_label).to_csv("test/y_test_labels.csv", index=False, header=False)

    # Check if old file exist, if so delete,
    if os.path.exists("test/raw_test_data.csv"):
        os.remove("test/raw_test_data.csv")

    # Save raw test data,
    pd.DataFrame(raw_data).to_csv("test/raw_test_data.csv", index=False, header=False)

    # Check if old file exist, if so delete,
    if os.path.exists("test/raw_label.csv"):
        os.remove("test/raw_label.csv")

    print("Files are saved.")


# Print and save RF metrics,
def rf_metrics(model, test_features, test_label, predict_label, train_time, pred_time, feature_names):
    # Calculate the accuracy and confusion matrix,
    print("\n# ---- Random Forest Classification Metrics ---- #")
    print(f"RF train Time: {train_time:.2f} ms")
    print(f"RF prediction Time: {pred_time:.2f} ms")
    rf_accuracy = skm.accuracy_score(test_label, predict_label)
    print(f"RF accuracy: {rf_accuracy * 100:.2f}%")
    rf_conf_matrix = skm.confusion_matrix(test_label, predict_label)

    # Calculate the MDI metric for the features,
    rf_mdi_std = np.std([rf_tree.feature_importances_ for rf_tree in model.estimators_], axis=0)
    rf_importances = model.feature_importances_
    rf_importances_series = pd.Series(rf_importances, index=feature_names)

    # Check if old file exist, if so delete,
    if os.path.exists("plots/rf_feature_importances.svg"):
        os.remove("plots/rf_feature_importances.svg")

    # Create the plot,
    fig, ax = plt.subplots()
    rf_importances_series.plot.bar(yerr=rf_mdi_std, ax=ax)
    ax.set_title("Random Forest feature importances using MDI")
    ax.set_ylabel("Mean decrease in impurity")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    plt.savefig("plots/rf_feature_importances.svg")

    # Check if old file exist, if so delete,
    if os.path.exists("plots/rf_confusion_matrix.svg"):
        os.remove("plots/rf_confusion_matrix.svg")

    # Plot and save RF Confusion Matrix,
    fig_rf_cm, ax_rf_cm = plt.subplots(figsize=(6, 5))
    disp_rf = ConfusionMatrixDisplay(confusion_matrix=rf_conf_matrix, display_labels=[0, 1, 2, 3])
    disp_rf.plot(ax=ax_rf_cm, cmap='Blues')
    ax_rf_cm.set_title("Random Forest Confusion Matrix")
    fig_rf_cm.tight_layout()
    fig_rf_cm.savefig("plots/rf_confusion_matrix.svg")

    # Calculate F1-Score,
    rf_f1_macro = skm.f1_score(test_label, predict_label, average='macro')
    print(f"RF F1-Score: {rf_f1_macro:.4f}")

    # Per-class precision/recall/F1, to see where errors concentrate (e.g. B vs OR confusion),
    rf_class_report = skm.classification_report(test_label, predict_label,
                                                target_names=["Healthy", "IR", "B", "OR"])
    print("RF classification report:\n", rf_class_report)

    # Calculate AUC-ROC,
    rf_predict_proba = model.predict_proba(test_features)  # match your actual test feature array name
    rf_auc_roc = skm.roc_auc_score(test_label, rf_predict_proba, multi_class='ovr', average='macro')
    print(f"RF AUC-ROC: {rf_auc_roc:.4f}")


# Print and save GB metrics,
def gb_metrics(model, test_features, test_label, predict_label, train_time, pred_time, feature_names):
    # Calculate the accuracy and confusion matrix,
    print("\n# ---- Gradient Boosting Classification Metrics ---- #")
    print(f"GB train Time: {train_time:.2f} ms")
    print(f"GB prediction Time: {pred_time:.2f} ms")
    gb_accuracy = skm.accuracy_score(test_label, predict_label)
    print(f"GB accuracy: {gb_accuracy * 100:.2f}%")
    gb_conf_matrix = skm.confusion_matrix(test_label, predict_label)

    # Calculate F1-Score,
    gb_f1_macro = skm.f1_score(test_label, predict_label, average='macro')
    print(f"GB F1-Score: {gb_f1_macro:.4f}")

    # Per-class precision/recall/F1,
    gb_class_report = skm.classification_report(test_label, predict_label,
                                                target_names=["Healthy", "IR", "B", "OR"])
    print("GB classification:\n", gb_class_report)

    # Calculate AUC-ROC,
    gb_predict_proba = model.predict_proba(test_features)
    gb_auc_roc = skm.roc_auc_score(test_label, gb_predict_proba, multi_class='ovr', average='macro')
    print(f"GB AUC-ROC: {gb_auc_roc:.4f}")

    # Calculate the MDI metric for the features,
    gb_importances = model.feature_importances_

    # Flatten the 2D array,
    all_gb_trees = [tree for stage in model.estimators_ for tree in stage]
    gb_mdi_std = np.std([tree.feature_importances_ for tree in all_gb_trees], axis=0)
    gb_importances_series = pd.Series(gb_importances, index=feature_names)

    # Check if old file exist, if so delete,
    if os.path.exists("plots/gb_feature_importances.svg"):
        os.remove("plots/gb_feature_importances.svg")

    # Create plot,
    fig_gb, ax_gb = plt.subplots()
    gb_importances_series.plot.bar(yerr=gb_mdi_std, ax=ax_gb)
    ax_gb.set_title("Gradient Boosting feature importances using MDI")
    ax_gb.set_ylabel("Mean decrease in impurity")
    ax_gb.set_ylim(bottom=0)
    fig_gb.tight_layout()
    fig_gb.savefig("plots/gb_feature_importances.svg")

    # Check if old file exist, if so delete,
    if os.path.exists("plots/gb_confusion_matrix.svg"):
        os.remove("plots/gb_confusion_matrix.svg")

    # Plot and save GB confusion matrix,
    fig_gb_cm, ax_gb_cm = plt.subplots(figsize=(6, 5))
    disp_gb = ConfusionMatrixDisplay(confusion_matrix=gb_conf_matrix, display_labels=[0, 1, 2, 3])
    disp_gb.plot(ax=ax_gb_cm, cmap='Blues')
    ax_gb_cm.set_title("Gradient Boosting Confusion Matrix")
    fig_gb_cm.tight_layout()
    fig_gb_cm.savefig("plots/gb_confusion_matrix.svg")


from sklearn.preprocessing import label_binarize
from itertools import cycle


# Plot and save multiclass ROC-AUC curves (one-vs-rest per class + macro-average),
def plot_roc_auc(model, test_features, test_label, class_names, model_name, save_path):
    n_classes = len(class_names)

    # Binarize the true labels into a one-hot-style matrix, needed since
    # roc_curve is inherently a binary-classification metric — OvR treats
    # each class as "this class" vs "everything else" in turn,
    test_label_bin = label_binarize(test_label, classes=list(range(n_classes)))

    # Get predicted probabilities for every class,
    predict_proba = model.predict_proba(test_features)

    # Compute ROC curve and AUC for each class individually,
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = skm.roc_curve(test_label_bin[:, i], predict_proba[:, i])
        roc_auc[i] = skm.auc(fpr[i], tpr[i])

    # Compute macro-average ROC curve: average the TPRs at a shared set of
    # FPR points across all classes, then take the AUC of that average curve,
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes

    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = skm.auc(fpr["macro"], tpr["macro"])

    # Check if old file exist, if so delete,
    if os.path.exists(save_path):
        os.remove(save_path)

    # Plot,
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = cycle(["tab:blue", "tab:orange", "tab:green", "tab:red"])
    for i, color in zip(range(n_classes), colors):
        ax.plot(fpr[i], tpr[i], color=color, lw=1.5,
                label=f"{class_names[i]} (AUC = {roc_auc[i]:.3f})")

    ax.plot(fpr["macro"], tpr["macro"], color="black", linestyle="--", lw=2,
            label=f"Macro-average (AUC = {roc_auc['macro']:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1)  # chance line,
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path)

    print(f"{model_name} per-class AUC: "
          f"{ {class_names[i]: round(roc_auc[i], 4) for i in range(n_classes)} }")
    print(f"{model_name} macro-average AUC: {roc_auc['macro']:.4f}")

    return roc_auc


# Extracting optimum features: pp, kurtosis, skewness,
def extract_optimum_features(train_set):
    # Create a list of features for each SW given in the train_set,
    features_temp = []

    # Cover all SWs for train_set,
    for start_idx in range(0, len(train_set), 1):
        # Calculate features,
        feature_max = np.max(train_set[start_idx])
        feature_min = np.min(train_set[start_idx])
        feature_mean = np.mean(train_set[start_idx])
        feature_pp = feature_max - feature_min
        feature_std = np.std(train_set[start_idx])
        feature_kurtosis = (np.sum(np.power(train_set[start_idx] - feature_mean, 4)) /
                            np.multiply(len(train_set[start_idx]), np.power(feature_std, 4)))
        feature_skewness = (np.sum(np.power(train_set[start_idx] - feature_mean, 3)) /
                            np.multiply(len(train_set[start_idx]), np.power(feature_std, 3)))

        # Create a list of features,
        feature_window = [feature_pp, feature_kurtosis, feature_skewness]

        # Append the feature list,
        features_temp.append(feature_window)

    return np.array(features_temp)


def main():
    # ---- Data Preparation ---- #
    # Import the raw vibration data from Matlab format,
    raw_dataset = import_mat_data()

    # Split the train-test data and sliding window with labels,
    X_train, y_train, X_test, y_test = create_sw_and_label_and_split(
        raw_dataset, window_size=WINDOW_SIZE_SW, step_size=STEP_SIZE_SW)

    # ---- Feature Extraction ---- #
    X_train_features = extract_optimum_features(X_train)  # Extract train features,
    X_test_features = extract_optimum_features(X_test)  # Extract test features,
    FEATURE_NAMES = ["Peak to Peak", "Kurtosis", "Skewness"]  # The feature name list in order,

    # ---- Random Forest Classification ---- #
    rf_model, y_predict_rf, rf_train_time_ms, rf_prediction_time_ms = random_forest_fit(X_train_features,
                                                                                        y_train, X_test_features)

    # ---- Gradient Boosting Classification ---- #
    gb_model, y_predict_gb, gb_train_time_ms, gb_prediction_time_ms = gradient_boosting_fit(X_train_features,
                                                                                            y_train, X_test_features)

    # ---- ONNX Model Export ---- #
    onnx_model_export(rf_model, X_train_features, export_path="models/rf_model.onnx")  # Export RF model
    onnx_model_export(gb_model, X_train_features, export_path="models/gb_model.onnx")  # Export GB model

    # ---- ONNX Model Verification ---- #
    onnx_model_verify(import_path="models/rf_model.onnx", test_features=X_test_features,
                      test_label=y_test, sklearn_predictions=y_predict_rf,
                      model_name="Random Forest Model")  # Import and verify Random Forest model

    onnx_model_verify(import_path="models/gb_model.onnx", test_features=X_test_features,
                      test_label=y_test, sklearn_predictions=y_predict_gb,
                      model_name="Gradient Boosting Model")  # Import and verify Gradient Boosting model

    # --------------------------------------------------------------------------------------------------------------- #

    # ---- RF Model Metrics ---- #
    rf_metrics(rf_model, X_test_features, y_test, y_predict_rf, rf_train_time_ms, rf_prediction_time_ms, FEATURE_NAMES)
    plot_roc_auc(rf_model, X_test_features, y_test, ["Healthy", "IR", "B", "OR"],
                 "Random Forest", "plots/rf_roc_auc.svg")

    # ---- RF Model Metrics ---- #
    gb_metrics(gb_model, X_test_features, y_test, y_predict_gb, gb_train_time_ms, gb_prediction_time_ms, FEATURE_NAMES)
    plot_roc_auc(gb_model, X_test_features, y_test, ["Healthy", "IR", "B", "OR"],
                 "Gradient Boosting", "plots/gb_roc_auc.svg")
    print("\n")

    # ---- FCBF Metrics ---- #
    print_fcbf(X_train_features, y_train, FEATURE_NAMES)

    # ---- Test Features and Test Labels ---- #
    save_test_data_and_label(X_test_features, y_test, X_test)


if __name__ == "__main__":
    main()
