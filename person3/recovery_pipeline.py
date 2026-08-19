import argparse
import os
import sys
import pandas as pd

class RecoveryEnginePipeline:
    """
    Recovery Engine Pipeline for e-commerce cart abandonment datasets.
    Takes any dataset (e.g. data.csv, ogdata.csv), ensures root_cause and evidence exist
    (deriving them if missing), and generates 'possible_recovery_method', 'reason',
    and 'recovery_priority' features.
    """
    
    def __init__(self):
        pass

    def synthesize_missing_features(self, row: pd.Series) -> pd.Series:
        """
        Synthesizes root_cause and evidence if missing in the row.
        """
        friction_type = str(row.get('friction_type', 'NONE')).strip().upper()
        
        # 1. Synthesize root_cause if missing
        if 'root_cause' not in row or pd.isnull(row['root_cause']) or str(row['root_cause']).strip() == '':
            if friction_type == 'PAYMENT':
                row['root_cause'] = 'Payment friction'
            elif friction_type == 'DELIVERY':
                row['root_cause'] = 'Delivery time uncertainty'
            elif friction_type == 'PRODUCT_INFORMATION':
                row['root_cause'] = 'Product information uncertainty'
            elif friction_type == 'PRICE':
                row['root_cause'] = 'Price sensitivity'
            elif friction_type == 'CHECKOUT':
                row['root_cause'] = 'Checkout friction'
            else:
                row['root_cause'] = 'No significant friction detected'

        # 2. Synthesize evidence if missing
        if 'evidence' not in row or pd.isnull(row['evidence']) or str(row['evidence']).strip() == '':
            rc = str(row['root_cause']).lower()
            if 'payment' in rc or friction_type == 'PAYMENT':
                pf = row.get('payment_failures', 0)
                pa = row.get('payment_attempts', 0)
                row['evidence'] = f"{pf} payment failure(s); {pa} payment attempt(s); journey indicates payment interruption"
            elif 'delivery' in rc or friction_type == 'DELIVERY':
                dd = row.get('delivery_days', 'N/A')
                row['evidence'] = f"Estimated delivery is {dd} days; customer viewed delivery information before exit"
            elif 'product information' in rc or friction_type == 'PRODUCT_INFORMATION':
                rv = row.get('reviews_viewed', 0)
                sv = row.get('specifications_viewed', 0)
                comp = row.get('comparisons', 0)
                row['evidence'] = f"{rv} review views, {sv} specification views and {comp} comparison actions"
            elif 'price' in rc or friction_type == 'PRICE':
                comp = row.get('comparisons', 0)
                disc = row.get('discount_pct', 0)
                row['evidence'] = f"{comp} comparison actions and {disc}% discount context before exit"
            elif 'checkout' in rc or friction_type == 'CHECKOUT':
                cd = row.get('checkout_duration_sec', 0)
                row['evidence'] = f"Checkout duration {cd}s with exit at checkout"
            else:
                row['evidence'] = "Customer completed purchase successfully or no strong friction signal was detected"

        return row

    def evaluate_row(self, row: pd.Series) -> tuple:
        """
        Evaluate a single row based on root_cause, evidence, risk_score, and friction_type.
        Returns: (possible_recovery_method, reason, recovery_priority)
        """
        root_cause = str(row.get('root_cause', '')).strip().lower()
        friction_type = str(row.get('friction_type', '')).strip().upper()
        evidence = str(row.get('evidence', '')).strip().lower()
        
        # Parse risk_score safely
        try:
            risk_score = float(row.get('risk_score', 0)) if pd.notnull(row.get('risk_score')) else 0.0
        except (ValueError, TypeError):
            risk_score = 0.0
            
        # Parse payment_failures safely
        try:
            payment_failures = float(row.get('payment_failures', 0)) if pd.notnull(row.get('payment_failures')) else 0
        except (ValueError, TypeError):
            payment_failures = 0

        # Determine priority based on risk score
        if risk_score >= 70:
            priority = 'HIGH'
        elif risk_score >= 25:
            priority = 'MEDIUM'
        else:
            priority = 'LOW'

        # 1. No Friction Detected
        if 'no significant friction' in root_cause or friction_type == 'NONE' or 'no friction' in root_cause:
            return (
                'NO_ACTION',
                'No recovery intervention is required.',
                'LOW'
            )

        # 2. Payment Friction
        elif 'payment' in root_cause or friction_type == 'PAYMENT':
            if payment_failures > 1 or '2 payment failure' in evidence or '3 payment failure' in evidence or 'multiple' in evidence:
                return (
                    'ALTERNATIVE_PAYMENT',
                    'Offer an alternative payment method to remove the payment blockage.',
                    priority
                )
            else:
                return (
                    'PAYMENT_RETRY',
                    'Offer an alternative payment method to remove the payment blockage.',
                    priority
                )

        # 3. Delivery / Shipping Uncertainty
        elif 'delivery' in root_cause or 'shipping' in root_cause or friction_type == 'DELIVERY':
            return (
                'FASTER_DELIVERY',
                'Offer faster delivery or an alternative product with an earlier delivery date.',
                priority
            )

        # 4. Product Information Uncertainty
        elif 'product information' in root_cause or 'spec' in root_cause or friction_type == 'PRODUCT_INFORMATION':
            return (
                'PRODUCT_EXPLANATION',
                'Provide a concise AI explanation, comparison, and key product specifications.',
                priority
            )

        # 5. Price Sensitivity / Cost Resistance
        elif 'price' in root_cause or 'cost' in root_cause or friction_type == 'PRICE':
            return (
                'COUPON',
                'Offer a targeted incentive to reduce price resistance and recover the cart.',
                priority
            )

        # 6. Checkout Process Friction
        elif 'checkout' in root_cause or friction_type == 'CHECKOUT':
            return (
                'SIMPLIFIED_CHECKOUT',
                'Reduce checkout complexity and provide a direct continuation path.',
                priority
            )

        # Fallback Rule for Generic / Custom Root Causes
        else:
            if risk_score >= 60:
                return (
                    'VIP_SUPPORT_OUTREACH',
                    f'High risk score ({risk_score:.1f}) detected. Direct customer support outreach recommended.',
                    'HIGH'
                )
            else:
                return (
                    'CART_REMINDER',
                    f'Moderate risk score ({risk_score:.1f}) detected. Send automated personalized cart recovery notification.',
                    priority
                )

    def process(self, input_path: str, output_path: str) -> pd.DataFrame:
        """
        Process the input CSV dataset and write the enriched output CSV file.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input CSV file not found: {input_path}")
            
        print(f"Loading input dataset from '{input_path}'...")
        df = pd.read_csv(input_path)
        
        # Check and synthesize root_cause and evidence if missing
        missing_root_cause = 'root_cause' not in df.columns
        missing_evidence = 'evidence' not in df.columns
        if missing_root_cause or missing_evidence:
            print("Note: Input dataset is missing root_cause or evidence. Synthesizing features from friction_type and user activity...")
            df = df.apply(self.synthesize_missing_features, axis=1)

        # Apply recovery engine recommendations
        print("Evaluating recovery recommendations based on root_cause, evidence, and risk_score...")
        evaluations = df.apply(self.evaluate_row, axis=1)
        
        df['possible_recovery_method'] = [e[0] for e in evaluations]
        df['reason'] = [e[1] for e in evaluations]
        df['recovery_priority'] = [e[2] for e in evaluations]

        # Save output CSV
        df.to_csv(output_path, index=False)
        print(f"Pipeline complete! Enriched dataset saved to '{output_path}' ({len(df)} rows, {df.shape[1]} columns).")
        return df

def main():
    parser = argparse.ArgumentParser(description="Recovery Engine Pipeline for Cart Abandonment Datasets")
    parser.add_argument("-i", "--input", default="ogdata.csv", help="Path to input CSV file (default: ogdata.csv)")
    parser.add_argument("-o", "--output", default="ogdata_recovery_output.csv", help="Path to output CSV file (default: ogdata_recovery_output.csv)")
    args = parser.parse_args()

    pipeline = RecoveryEnginePipeline()
    pipeline.process(args.input, args.output)

if __name__ == '__main__':
    main()
