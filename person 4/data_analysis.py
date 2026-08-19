import pandas as pd

# ==============================
# CONFIGURATION
# ==============================

DATASET = "ecommerce_customer_journey_500.csv"


# ==============================
# LOAD DATASET
# ==============================

try:
    df = pd.read_csv(DATASET)
except FileNotFoundError:
    print(f"ERROR: Could not find {DATASET}")
    print("Make sure the CSV file is inside the TCS folder.")
    exit()


# ==============================
# BASIC DATASET INFORMATION
# ==============================

print("\n" + "=" * 60)
print("CUSTOMER JOURNEY DATASET ANALYSIS")
print("=" * 60)

print(f"\nTotal Customers/Journeys : {len(df)}")
print(f"Total Features           : {len(df.columns)}")

print("\nColumns:")
for column in df.columns:
    print(f"  - {column}")


# ==============================
# PURCHASE ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("PURCHASE ANALYSIS")
print("=" * 60)

purchase_counts = df["purchase_completed"].value_counts()

print("\nPurchase Distribution:")

for status, count in purchase_counts.items():
    percentage = (count / len(df)) * 100
    print(f"{status}: {count} ({percentage:.2f}%)")


# ==============================
# FRICTION ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("FRICTION ANALYSIS")
print("=" * 60)

payment_failures = (df["payment_failures"] > 0).sum()

long_checkout = (df["checkout_duration"] > df["checkout_duration"].median()).sum()

delivery_uncertainty = (df["delivery_days"] > 7).sum()

negative_feedback = df["feedback_text"].notna().sum()

print(f"\nPayment Failure Journeys : {payment_failures}")
print(f"Long Checkout Journeys  : {long_checkout}")
print(f"Long Delivery Journeys  : {delivery_uncertainty}")
print(f"Feedback Journeys       : {negative_feedback}")


# ==============================
# PAYMENT ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("PAYMENT ANALYSIS")
print("=" * 60)

print("\nPayment Status:")
print(df["payment_status"].value_counts())

print("\nPayment Failure Reasons:")

failure_data = df["failure_reason"].dropna()

if len(failure_data) > 0:
    print(failure_data.value_counts())
else:
    print("No payment failures found.")


# ==============================
# PRODUCT CATEGORY ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("PRODUCT CATEGORY ANALYSIS")
print("=" * 60)

print(df["category"].value_counts())


# ==============================
# CHECKOUT ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("CHECKOUT ANALYSIS")
print("=" * 60)

print(f"\nAverage Checkout Duration : "
      f"{df['checkout_duration'].mean():.2f} seconds")

print(f"Minimum Checkout Duration : "
      f"{df['checkout_duration'].min()} seconds")

print(f"Maximum Checkout Duration : "
      f"{df['checkout_duration'].max()} seconds")


# ==============================
# DELIVERY ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("DELIVERY ANALYSIS")
print("=" * 60)

print(f"\nAverage Delivery Time : "
      f"{df['delivery_days'].mean():.2f} days")

print(f"Minimum Delivery Time : "
      f"{df['delivery_days'].min()} days")

print(f"Maximum Delivery Time : "
      f"{df['delivery_days'].max()} days")


# ==============================
# CART ANALYSIS
# ==============================

print("\n" + "=" * 60)
print("CART ANALYSIS")
print("=" * 60)

print(f"\nAverage Cart Value : "
      f"₹{df['cart_value'].mean():.2f}")

print(f"Average Cart Items : "
      f"{df['cart_items'].mean():.2f}")


# ==============================
# MISSING DATA
# ==============================

print("\n" + "=" * 60)
print("MISSING DATA")
print("=" * 60)

missing = df.isnull().sum()

for column, count in missing.items():

    if count > 0:
        percentage = (count / len(df)) * 100
        print(f"{column}: {count} ({percentage:.2f}%)")


# ==============================
# DATASET SUMMARY
# ==============================

print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print(f"""
Total Journeys       : {len(df)}
Total Features       : {len(df.columns)}

Average Cart Value    : ₹{df['cart_value'].mean():.2f}
Average Cart Items    : {df['cart_items'].mean():.2f}
Average Delivery      : {df['delivery_days'].mean():.2f} days
Average Checkout      : {df['checkout_duration'].mean():.2f} seconds

Payment Failures      : {payment_failures}
Long Delivery Cases   : {delivery_uncertainty}
Feedback Cases        : {negative_feedback}
""")

print("=" * 60)
print("ANALYSIS COMPLETED")
print("=" * 60)