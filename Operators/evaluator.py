# Operators/evaluator.py

def accuracy(y_true, y_pred):
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true) if y_true else 0


def precision(y_true, y_pred, positive_label=1):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yp == yt == positive_label)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yp == positive_label and yt != yp)
    return tp / (tp + fp) if (tp + fp) > 0 else 0


def recall(y_true, y_pred, positive_label=1):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yp == yt == positive_label)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp != yt)
    return tp / (tp + fn) if (tp + fn) > 0 else 0
