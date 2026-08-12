import numpy as np


DACC_ALL_CSV_FIELD = "DACC_ALL(detection_accuracy_all)"
DACC_MALI_CSV_FIELD = "DACC_MALI(malicious_detection_accuracy)"
FPR_CSV_FIELD = "FPR(false_positive_rate)"
FNR_CSV_FIELD = "FNR(false_negative_rate)"
AAR_CSV_FIELD = "AAR(average_attack_rounds)"


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def detection_counts(real_label, label_pred):
    real_label = np.asarray(real_label).astype(int).reshape(-1)
    label_pred = np.asarray(label_pred).astype(int).reshape(-1)
    if real_label.shape != label_pred.shape:
        raise ValueError(
            "real_label and label_pred must have the same shape"
        )

    tp = int(np.sum((real_label == 1) & (label_pred == 1)))
    tn = int(np.sum((real_label == 0) & (label_pred == 0)))
    fp = int(np.sum((real_label == 0) & (label_pred == 1)))
    fn = int(np.sum((real_label == 1) & (label_pred == 0)))
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "malicious_count": int(np.sum(real_label == 1)),
        "benign_count": int(np.sum(real_label == 0)),
        "total_count": int(real_label.shape[0]),
    }


def detection_metrics_from_labels(real_label, label_pred):
    counts = detection_counts(real_label, label_pred)
    total = counts["total_count"]
    dacc_all = safe_divide(counts["tp"] + counts["tn"], total)
    dacc_mali = safe_divide(counts["tp"], counts["malicious_count"])
    fpr = safe_divide(counts["fp"], counts["benign_count"])
    fnr = safe_divide(counts["fn"], counts["malicious_count"])
    return dacc_all, dacc_mali, fpr, fnr, counts


def update_average_attack_rounds(
    malicious_client_round_counts,
    participating_clients,
    predicted_labels,
    aggregated_clients,
):
    """Update cumulative undetected aggregation rounds and return AAR."""
    if not malicious_client_round_counts:
        return "non_mali"

    predicted_labels = (
        np.asarray(predicted_labels).astype(int).reshape(-1)
    )
    if len(participating_clients) != predicted_labels.shape[0]:
        raise ValueError(
            "participating_clients and predicted_labels must have "
            "the same length"
        )

    aggregated_client_ids = {
        client.id
        for client in aggregated_clients
    }
    for client, predicted_label in zip(
        participating_clients,
        predicted_labels,
    ):
        client_id = client.id
        if (
            client_id in malicious_client_round_counts
            and predicted_label == 0
            and client_id in aggregated_client_ids
        ):
            malicious_client_round_counts[client_id] += 1

    return (
        sum(malicious_client_round_counts.values())
        / len(malicious_client_round_counts)
    )
