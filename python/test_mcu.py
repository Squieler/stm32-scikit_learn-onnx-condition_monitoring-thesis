import struct
import serial
import numpy as np
import time
import sklearn.metrics as skm

# Import the raw test data and labels as NumPy arrays,
raw_data = np.loadtxt("test/raw_test_data.csv", delimiter=",")
raw_labels = np.loadtxt("test/y_test_labels.csv", delimiter=",")

# Convert to float32 type,
raw_data_f32 = raw_data.astype(np.float32)

# Lists to store metrics,
all_true_labels = []
all_predictions = []
all_probabilities = []

# Connect to the MCU,
DUT = serial.Serial('COM9', 115200, timeout=1)
time.sleep(1)

# Purge i/o buffers,
DUT.reset_input_buffer()
DUT.reset_output_buffer()

# Scan the whole raw data array from start to end,
for i in range(raw_data_f32.shape[0]):

    # Send Reset/Sync command,
    reset_cmd = bytes.fromhex("FE FE")
    DUT.write(reset_cmd)
    DUT.flush()

    # Read the expected response from MC,
    raw_response = DUT.read(2)
    if raw_response == bytes.fromhex("FD FD"):
        print("---> The DUT is at synchronization. Ready to receive raw test data.\n")
    else:
        print("---> The DUT is not synchronized! Error at ACK message! Quitting...\n")
        quit()

    # Slice the next sliding window (2048 floats) from whole array,
    windowData = raw_data_f32[i].tolist()  # Row i.

    # If end of the file has less than expected data points, print an error message,
    if len(windowData) < 2048:
        print("\n\nError: Unexpected sliding window size occurred. Discarding the current row.\n\n")
        break

    # Verbose,
    print(f"\n--- Sending window number {i} ---")

    # Create a pack,
    packed_bytes = struct.pack('<2048f', *windowData)

    # Split into chunks of 64 bytes,
    chunk_size = 64
    chunks = [packed_bytes[j: j + chunk_size] for j in range(0, len(packed_bytes), chunk_size)]

    # Send the sliding window in chunks,
    for chunk in chunks:
        DUT.write(chunk)
    DUT.flush()

    # Wait for the AI prediction response: 0xAA, 0xAA, prediction, 4 probability floats,
    DUT.timeout = 5
    inference_response = DUT.read(19)

    # Purge i/o buffers,
    DUT.reset_input_buffer()
    DUT.reset_output_buffer()

    # Get the prediction,
    if len(inference_response) == 19:
        if inference_response[0] == 0xAA and inference_response[1] == 0xAA:

            # Extract the label and unpack the floats,
            pred_label = inference_response[2]
            pred_probs = struct.unpack('<4f', inference_response[3:19])

            # Append to lists for metric calculation,
            true_label = int(raw_labels[i])
            all_true_labels.append(true_label)
            all_predictions.append(pred_label)
            all_probabilities.append(pred_probs)

            print(f"SUCCESS! Class: {pred_label} | True: {true_label} | Probability: {[f'{p:.4f}' for p in pred_probs]}")
        else:
            print(f"ERROR: Bad header: {hex(inference_response[0])} + {hex(inference_response[1])}")
    else:
        print(f"TIMEOUT: MCU did not respond. Received {len(inference_response)} bytes.")

    DUT.timeout = 1  # Reset timeout for the next loop's Ack reading

DUT.close()
print("\nEnd of dataset reached. HIL testing complete.")

# ---- Calculate and print Machine Learning metrics ----

print("\n==================================================")
print("             MACHINE LEARNING METRICS")
print("==================================================")

# Convert lists to NumPy arrays for scikit-learn,
y_true = np.array(all_true_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)

if len(y_true) > 0:
    # Calculate accuracy,
    accuracy = skm.accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%\n")

    # Calculate F1-Score,
    f1_macro = skm.f1_score(y_true, y_pred, average='macro')
    print(f"F1-Score (Macro): {f1_macro:.4f}\n")

    # Print classification report,
    class_report = skm.classification_report(y_true, y_pred, target_names=["Healthy", "IR", "B", "OR"],
                                             labels=[0, 1, 2, 3], zero_division=0)
    print("Classification Report:\n", class_report)

    # Calculate AUC-ROC (One-vs-Rest),
    if len(np.unique(y_true)) > 1:
        auc_roc = skm.roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro', labels=[0, 1, 2, 3])
        print(f"AUC-ROC (Macro, OVR): {auc_roc:.4f}")
else:
    print("No valid predictions were collected to calculate metrics.")

print("==================================================")