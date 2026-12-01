"""Illustrative business cost model. Change these to match a real merchant."""
FRAUD_LOSS_INR = 5000        # average loss when a fraudulent payment is approved
LOST_SALE_INR = 800          # average margin lost when a good customer is blocked
STEP_UP_FRICTION_INR = 15    # average cost of challenging a payment (drop-off, SMS, support)


def cost_per_10k(n_total, missed_fraud, false_declines, step_ups):
    total = (missed_fraud * FRAUD_LOSS_INR
             + false_declines * LOST_SALE_INR
             + step_ups * STEP_UP_FRICTION_INR)
    return round(total / n_total * 10_000)
