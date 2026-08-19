import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Journey AI",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# DATASET
# ============================================================

DATASET = "ecommerce_customer_journey_500.csv"


try:
    df = pd.read_csv(DATASET)

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ============================================================
# DATA CLEANING
# ============================================================

text_columns = [
    "customer_id",
    "session_id",
    "category",
    "event_sequence",
    "feedback_text",
    "failure_reason",
    "purchase_completed"
]

for col in text_columns:

    if col in df.columns:

        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
        )


numeric_columns = [
    "price",
    "discount_percent",
    "rating",
    "delivery_days",
    "cart_value",
    "cart_items",
    "checkout_duration",
    "payment_attempts",
    "payment_failures"
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)


# ============================================================
# TARGET VARIABLE
# ============================================================

df["purchase_target"] = (
    df["purchase_completed"]
    .str.lower()
    .str.strip()
    .map({
        "yes": 1,
        "no": 0
    })
    .fillna(0)
    .astype(int)
)


# ============================================================
# ML FEATURES
# ============================================================

features = [
    "price",
    "discount_percent",
    "rating",
    "delivery_days",
    "cart_value",
    "cart_items",
    "checkout_duration",
    "payment_attempts",
    "payment_failures"
]


X = df[features]

y = df["purchase_target"]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)


model.fit(
    X_train,
    y_train
)


predictions = model.predict(
    X_test
)


model_accuracy = (
    accuracy_score(
        y_test,
        predictions
    ) * 100
)


# ============================================================
# FRICTION DETECTION
# ============================================================

def detect_friction(row):

    frictions = []

    feedback = str(
        row["feedback_text"]
    ).lower()

    events = str(
        row["event_sequence"]
    ).lower()


    # PAYMENT

    if row["payment_failures"] > 0:

        frictions.append({
            "type": "Payment Friction",
            "severity": "HIGH",
            "reason":
                f"{int(row['payment_failures'])} "
                "payment failure(s) detected."
        })


    # DELIVERY

    if row["delivery_days"] >= 10:

        frictions.append({
            "type": "Delivery Friction",
            "severity": "HIGH",
            "reason":
                f"Estimated delivery time is "
                f"{int(row['delivery_days'])} days."
        })

    elif row["delivery_days"] >= 7:

        frictions.append({
            "type": "Delivery Friction",
            "severity": "MEDIUM",
            "reason":
                f"Estimated delivery time is "
                f"{int(row['delivery_days'])} days."
        })


    # CHECKOUT

    if row["checkout_duration"] >= 300:

        frictions.append({
            "type": "Checkout Friction",
            "severity": "HIGH",
            "reason":
                f"Checkout took "
                f"{int(row['checkout_duration'])} seconds."
        })

    elif row["checkout_duration"] >= 180:

        frictions.append({
            "type": "Checkout Friction",
            "severity": "MEDIUM",
            "reason":
                f"Checkout took "
                f"{int(row['checkout_duration'])} seconds."
        })


    # PRODUCT INFORMATION

    information_words = [
        "information",
        "details",
        "description",
        "specification",
        "specifications",
        "know more"
    ]

    if any(
        word in feedback
        for word in information_words
    ):

        frictions.append({
            "type":
                "Product Information Friction",

            "severity":
                "MEDIUM",

            "reason":
                "Customer feedback indicates "
                "uncertainty about product information."
        })


    # DELIVERY FEEDBACK

    delivery_words = [
        "delivery",
        "shipping",
        "deliver",
        "late",
        "arrival",
        "arrive"
    ]

    if any(
        word in feedback
        for word in delivery_words
    ):

        frictions.append({
            "type":
                "Delivery Friction",

            "severity":
                "HIGH",

            "reason":
                "Customer feedback contains "
                "delivery-related concerns."
        })


    # PRICING

    pricing_words = [
        "price",
        "expensive",
        "cost",
        "fee",
        "charge"
    ]

    if any(
        word in feedback
        for word in pricing_words
    ):

        frictions.append({
            "type":
                "Pricing Friction",

            "severity":
                "MEDIUM",

            "reason":
                "Customer feedback indicates "
                "pricing concerns."
        })


    # SUPPORT

    support_words = [
        "support",
        "help",
        "complaint",
        "issue",
        "problem"
    ]

    if any(
        word in feedback
        for word in support_words
    ):

        frictions.append({
            "type":
                "Support Friction",

            "severity":
                "MEDIUM",

            "reason":
                "Customer feedback indicates "
                "a support-related issue."
        })


    # PRODUCT COMPARISON

    if "product_compare" in events:

        frictions.append({
            "type":
                "Decision Friction",

            "severity":
                "MEDIUM",

            "reason":
                "Customer compared products "
                "before completing the journey."
        })


    # REMOVE DUPLICATES

    unique = {}

    for item in frictions:

        key = item["type"]

        if key not in unique:

            unique[key] = item

        elif item["severity"] == "HIGH":

            unique[key] = item


    return list(
        unique.values()
    )


# ============================================================
# RECOVERY ACTION
# ============================================================

def recovery_action(friction):

    actions = {

        "Payment Friction":
            "Offer an alternative payment method, "
            "allow payment retry, and trigger a "
            "checkout recovery notification.",

        "Delivery Friction":
            "Show a clear delivery date and provide "
            "faster delivery options where possible.",

        "Checkout Friction":
            "Simplify the checkout flow and remove "
            "unnecessary checkout steps.",

        "Product Information Friction":
            "Provide clearer product specifications, "
            "reviews, FAQs and comparison information.",

        "Pricing Friction":
            "Show the complete price earlier and "
            "consider a personalized offer.",

        "Support Friction":
            "Escalate the customer to priority support "
            "for faster issue resolution.",

        "Decision Friction":
            "Provide side-by-side comparison and "
            "personalized recommendations."
    }

    return actions.get(
        friction,
        "Provide personalized assistance."
    )


# ============================================================
# RISK CALCULATION
# ============================================================

def calculate_risk(row):

    values = (
        row[features]
        .values
        .reshape(1, -1)
    )

    probability = model.predict_proba(
        values
    )[0]

    classes = list(
        model.classes_
    )

    if 0 in classes:

        index = classes.index(0)

        return float(
            probability[index] * 100
        )

    return 0.0


df["risk_score"] = df.apply(
    calculate_risk,
    axis=1
)


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(score):

    if score >= 70:
        return "HIGH"

    elif score >= 40:
        return "MEDIUM"

    else:
        return "LOW"


df["risk_level"] = df[
    "risk_score"
].apply(
    get_risk_level
)


# ============================================================
# PRIMARY FRICTION
# ============================================================

def get_primary_friction(row):

    friction = detect_friction(
        row
    )

    if friction:

        return friction[0]["type"]

    return "No Major Friction"


df["primary_friction"] = df.apply(
    get_primary_friction,
    axis=1
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "Customer Journey AI"
)


page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Customer Analyzer",
        "Recovery Center",
        "AI Insights",
        "Dataset"
    ]
)


st.sidebar.markdown("---")

st.sidebar.subheader(
    "AI Pipeline"
)

st.sidebar.write(
    "Customer Data"
)

st.sidebar.write("↓")

st.sidebar.write(
    "Friction Detection"
)

st.sidebar.write("↓")

st.sidebar.write(
    "Risk Prediction"
)

st.sidebar.write("↓")

st.sidebar.write(
    "Root Cause"
)

st.sidebar.write("↓")

st.sidebar.write(
    "Recovery Action"
)


# ============================================================
# MAIN TITLE
# ============================================================

st.title(
    "Customer Journey AI"
)

st.caption(
    "AI-Powered Customer Journey Friction "
    "Detection & Recovery Assistant"
)


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    st.header(
        "Executive Overview"
    )


    total = len(df)

    purchases = int(
        df["purchase_target"].sum()
    )

    abandoned = (
        total - purchases
    )

    abandonment_rate = (
        abandoned / total * 100
    )


    # METRICS

    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.metric(
            "Customer Journeys",
            total
        )


    with c2:

        st.metric(
            "Completed Purchases",
            purchases
        )


    with c3:

        st.metric(
            "Abandoned Journeys",
            abandoned
        )


    with c4:

        st.metric(
            "Abandonment Rate",
            f"{abandonment_rate:.1f}%"
        )


    # FRICTION

    st.header(
        "Friction Distribution"
    )


    friction_data = pd.DataFrame({

        "Friction": [
            "Checkout",
            "Delivery",
            "Payment"
        ],

        "Cases": [

            int(
                (
                    df["checkout_duration"]
                    >= 180
                ).sum()
            ),

            int(
                (
                    df["delivery_days"]
                    >= 7
                ).sum()
            ),

            int(
                (
                    df["payment_failures"]
                    > 0
                ).sum()
            )
        ]
    })


    st.bar_chart(
        friction_data.set_index(
            "Friction"
        )
    )


    # BUSINESS INTERPRETATION

    st.header(
        "Business Interpretation"
    )


    st.info(
        f"""
        The dataset contains **{total} customer journeys**.

        **{abandoned} customers ({abandonment_rate:.1f}%)**
        did not complete their purchase.

        The system identifies friction using customer
        behavior, transaction signals, journey events
        and feedback, then recommends a recovery action.
        """
    )


# ============================================================
# CUSTOMER ANALYZER
# ============================================================

elif page == "Customer Analyzer":

    st.header(
        "Customer Journey Analyzer"
    )


    customer_id = st.selectbox(
        "Select Customer",
        df["customer_id"].tolist()
    )


    customer = df[
        df["customer_id"]
        == customer_id
    ].iloc[0]


    outcome = (

        "PURCHASED"

        if customer["purchase_target"] == 1

        else "ABANDONED"
    )


    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.metric(
            "Customer",
            customer_id
        )


    with c2:

        st.metric(
            "Category",
            customer["category"]
        )


    with c3:

        st.metric(
            "Cart Value",
            f"₹{customer['cart_value']:,.0f}"
        )


    with c4:

        st.metric(
            "Outcome",
            outcome
        )


    # CUSTOMER JOURNEY

    st.header(
        "Customer Journey"
    )


    events = (
        customer["event_sequence"]
        .split(">")
    )


    journey_text = " → ".join(
        event
        .replace("_", " ")
        .title()
        for event in events
    )


    st.info(
        journey_text
    )


    # RISK

    st.header(
        "AI Risk Assessment"
    )


    risk = float(
        customer["risk_score"]
    )


    friction = detect_friction(
        customer
    )


    c1, c2 = st.columns(2)


    with c1:

        st.metric(
            "Abandonment Risk",
            f"{risk:.1f}%"
        )


    with c2:

        if friction:

            st.metric(
                "Primary Friction",
                friction[0]["type"]
            )

        else:

            st.metric(
                "Primary Friction",
                "None"
            )


    # ROOT CAUSE

    if friction:

        primary = friction[0]


        st.header(
            "AI Root Cause"
        )


        st.warning(
            f"""
            **Primary Friction:**
            {primary["type"]}

            **Evidence:**
            {primary["reason"]}

            **Customer Outcome:**
            {outcome}

            **Model Risk:**
            {risk:.1f}%
            """
        )


        # RECOVERY

        action = recovery_action(
            primary["type"]
        )


        st.header(
            "Recommended Recovery"
        )


        st.success(
            action
        )


    with st.expander(
        "View Customer Details"
    ):

        st.dataframe(
            pd.DataFrame(
                [customer]
            ),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# RECOVERY CENTER
# ============================================================

elif page == "Recovery Center":

    st.header(
        "AI Recovery Center"
    )


    st.write(
        "Convert customer risk predictions "
        "into actionable recovery decisions."
    )


    # RISK FILTER

    risk_filter = st.selectbox(
        "Risk Segment",
        [
            "HIGH",
            "MEDIUM",
            "LOW",
            "ALL"
        ]
    )


    if risk_filter == "ALL":

        recovery_df = df.copy()

    else:

        recovery_df = df[
            df["risk_level"]
            == risk_filter
        ].copy()


    recovery_df = recovery_df.sort_values(
        "risk_score",
        ascending=False
    )


    # SUMMARY

    high_count = int(
        (
            df["risk_level"]
            == "HIGH"
        ).sum()
    )


    payment_count = int(
        (
            df["primary_friction"]
            == "Payment Friction"
        ).sum()
    )


    delivery_count = int(
        (
            df["primary_friction"]
            == "Delivery Friction"
        ).sum()
    )


    checkout_count = int(
        (
            df["primary_friction"]
            == "Checkout Friction"
        ).sum()
    )


    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.metric(
            "High Risk",
            high_count
        )


    with c2:

        st.metric(
            "Payment Cases",
            payment_count
        )


    with c3:

        st.metric(
            "Delivery Cases",
            delivery_count
        )


    with c4:

        st.metric(
            "Checkout Cases",
            checkout_count
        )


    # PRIORITY QUEUE

    st.header(
        "Recovery Priority Queue"
    )


    if len(recovery_df) > 0:

        display = recovery_df[
            [
                "customer_id",
                "category",
                "risk_score",
                "risk_level",
                "primary_friction",
                "purchase_completed"
            ]
        ].head(15).copy()


        display["risk_score"] = (
            display["risk_score"]
            .round(1)
        )


        display.columns = [
            "Customer",
            "Category",
            "Risk %",
            "Risk",
            "Primary Friction",
            "Purchase"
        ]


        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )


        # CUSTOMER

        st.header(
            "Recovery Decision"
        )


        selected = st.selectbox(
            "Select Customer",
            recovery_df[
                "customer_id"
            ].tolist()
        )


        selected_customer = df[
            df["customer_id"]
            == selected
        ].iloc[0]


        selected_frictions = detect_friction(
            selected_customer
        )


        if selected_frictions:

            primary = selected_frictions[0]


            risk = float(
                selected_customer[
                    "risk_score"
                ]
            )


            # SUMMARY

            c1, c2, c3 = st.columns(3)


            with c1:

                st.metric(
                    "Customer",
                    selected
                )


            with c2:

                st.metric(
                    "Abandonment Risk",
                    f"{risk:.1f}%"
                )


            with c3:

                st.metric(
                    "Primary Friction",
                    primary["type"]
                )


            # DIAGNOSIS

            st.header(
                "AI Diagnosis"
            )


            left, right = st.columns(2)


            with left:

                st.error(
                    f"""
                    **High Priority**

                    Customer: {selected}

                    Risk: {risk:.1f}%

                    Friction:
                    {primary["type"]}
                    """
                )


            with right:

                st.warning(
                    f"""
                    **Evidence**

                    {primary["reason"]}
                    """
                )


            # FEEDBACK

            feedback = (
                selected_customer[
                    "feedback_text"
                ]
            )


            if feedback:

                st.info(
                    f"Customer feedback: {feedback}"
                )


            # =================================================
            # WORKFLOW
            # =================================================

            st.header(
                "Recovery Workflow"
            )


            w1, w2, w3, w4, w5 = st.columns(5)


            with w1:

                st.info(
                    "**1**\n\n"
                    "Detect Friction"
                )


            with w2:

                st.info(
                    "**2**\n\n"
                    "Predict Risk"
                )


            with w3:

                st.info(
                    "**3**\n\n"
                    "Explain Cause"
                )


            with w4:

                st.info(
                    "**4**\n\n"
                    "Recommend Action"
                )


            with w5:

                st.success(
                    "**5**\n\n"
                    "Recover Customer"
                )


            # NEXT BEST ACTION

            action = recovery_action(
                primary["type"]
            )


            st.header(
                "Next Best Action"
            )


            st.success(
                action
            )


            # SIMULATION

            if st.button(
                "Trigger Recovery Simulation",
                type="primary"
            ):

                st.success(
                    f"""
                    Recovery workflow successfully simulated.

                    Customer: {selected}

                    Detected friction:
                    {primary["type"]}

                    Recommended action:
                    {action}
                    """
                )


                st.caption(
                    "Prototype simulation only. "
                    "No real customer communication "
                    "or transaction was performed."
                )


        else:

            st.success(
                "No actionable friction detected "
                "for this customer."
            )


    else:

        st.warning(
            "No customers found for this risk segment."
        )


# ============================================================
# AI INSIGHTS
# ============================================================

elif page == "AI Insights":

    st.header(
        "AI Insights"
    )


    st.write(
        "Model performance, feature importance "
        "and business insights."
    )


    # MODEL PERFORMANCE

    c1, c2 = st.columns(2)


    with c1:

        st.metric(
            "Random Forest Accuracy",
            f"{model_accuracy:.1f}%"
        )


    with c2:

        st.metric(
            "Training Samples",
            len(X_train)
        )


    # FEATURE IMPORTANCE

    st.header(
        "Feature Importance"
    )


    importance = pd.DataFrame({

        "Feature":
            features,

        "Importance":
            model.feature_importances_

    })


    importance = (
        importance
        .sort_values(
            "Importance",
            ascending=False
        )
    )


    st.bar_chart(
        importance.set_index(
            "Feature"
        )
    )


    # FRICTION SIGNALS

    st.header(
        "Friction Signals"
    )


    friction_counts = (
        df[
            df["primary_friction"]
            != "No Major Friction"
        ]["primary_friction"]
        .value_counts()
    )


    st.bar_chart(
        friction_counts
    )


    # BUSINESS VALUE

    st.header(
        "Business Value"
    )


    st.info(
        """
        Traditional analytics tells a business:

        **"The customer abandoned."**

        Customer Journey AI goes further:

        **"The customer is at risk because of a
        specific friction point, here is the evidence,
        and here is the recommended recovery action."**
        """
    )


# ============================================================
# DATASET
# ============================================================

elif page == "Dataset":

    st.header(
        "Dataset Explorer"
    )


    c1, c2, c3 = st.columns(3)


    with c1:

        st.metric(
            "Rows",
            len(df)
        )


    with c2:

        st.metric(
            "Columns",
            len(df.columns)
        )


    with c3:

        st.metric(
            "High Risk",
            int(
                (
                    df["risk_level"]
                    == "HIGH"
                ).sum()
            )
        )


    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


    csv = df.to_csv(
        index=False
    ).encode(
        "utf-8"
    )


    st.download_button(
        "Download Analysis CSV",
        data=csv,
        file_name="customer_journey_analysis.csv",
        mime="text/csv"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Customer Journey AI | "
    "Explainable Friction Detection & "
    "Recovery Assistant | "
    "TCS Hackathon Prototype"
)