# ==========================================
# AI Smart Waste Management - Risk Scoring
# ==========================================

def compute_risk(fill, detection, confidence):
    """
    Computes risk score for a bin

    Parameters:
    fill        : predicted fill level (0-100)
    detection   : 1 if garbage detected, else 0
    confidence  : detection confidence (0-1)

    Returns:
    risk_score (0 to 1+)
    """

    # Normalize fill level
    fill_norm = fill / 100

    # Risk formula
    risk_score = (0.6 * fill_norm) + (0.4 * confidence * detection)

    return risk_score