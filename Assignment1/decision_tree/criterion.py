"""
criterion
"""
import math

def get_criterion_function(criterion):
    if criterion == "info_gain":
        return __info_gain
    elif criterion == "info_gain_ratio":
        return __info_gain_ratio
    elif criterion == "gini":
        return __gini_index
    elif criterion == "error_rate":
        return __error_rate


def __label_stat(y, l_y, r_y):
    """Count the number of labels of nodes"""
    left_labels = {}
    right_labels = {}
    all_labels = {}
    for t in y.reshape(-1):
        if t not in all_labels:
            all_labels[t] = 0
        all_labels[t] += 1
    for t in l_y.reshape(-1):
        if t not in left_labels:
            left_labels[t] = 0
        left_labels[t] += 1
    for t in r_y.reshape(-1):
        if t not in right_labels:
            right_labels[t] = 0
        right_labels[t] += 1

    return all_labels, left_labels, right_labels


def __info_gain(y, l_y, r_y):
    """
    Calculate the info gain

    y, l_y, r_y: label array of father node, left child node, right child node
    """
    all_labels, left_labels, right_labels = __label_stat(y, l_y, r_y)
    info_gain = 0.0
    # =============== TODO (students) ===============

    # ===============================================
    if len(y) == 0:
        return 0.0
    def entropy(counts):
        total = sum(counts.values())
        return -sum((n / total) * math.log2(n / total) for n in counts.values()) if total else 0.0
    info_gain = entropy(all_labels) - (len(l_y) * entropy(left_labels) + len(r_y) * entropy(right_labels)) / len(y)
    return info_gain


def __info_gain_ratio(y, l_y, r_y):
    """
    Calculate the info gain ratio

    y, l_y, r_y: label array of father node, left child node, right child node
    """
    info_gain = __info_gain(y, l_y, r_y)
    # =============== TODO (students) ===============

    # ===============================================
    if len(y) == 0:
        return 0.0
    split_info = -sum((n / len(y)) * math.log2(n / len(y)) for n in (len(l_y), len(r_y)) if n)
    info_gain = info_gain / split_info if split_info > 0 else 0.0
    return info_gain


def __gini_index(y, l_y, r_y):
    """
    Calculate the gini index

    y, l_y, r_y: label array of father node, left child node, right child node
    """
    all_labels, left_labels, right_labels = __label_stat(y, l_y, r_y)
    before = 0.0
    after = 0.0

    # =============== TODO (students) ===============

    # ===============================================
    if len(y) == 0:
        return 0.0
    def gini(counts):
        total = sum(counts.values())
        return 1.0 - sum((n / total) ** 2 for n in counts.values()) if total else 0.0
    before = gini(all_labels)
    after = (len(l_y) * gini(left_labels) + len(r_y) * gini(right_labels)) / len(y)
    return before - after


def __error_rate(y, l_y, r_y):
    """Calculate the error rate"""
    all_labels, left_labels, right_labels = __label_stat(y, l_y, r_y)
    before = 0.0
    after = 0.0

    # =============== TODO (students) ===============

    # ===============================================
    if len(y) == 0:
        return 0.0
    def error(counts):
        total = sum(counts.values())
        return 1.0 - max(counts.values()) / total if total else 0.0
    before = error(all_labels)
    after = (len(l_y) * error(left_labels) + len(r_y) * error(right_labels)) / len(y)
    return before - after
