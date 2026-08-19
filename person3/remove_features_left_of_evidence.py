import pandas as pd

def process_csv(input_path: str, output_path: str):
    # Load dataset
    df = pd.read_csv(input_path)
    
    # Locate 'evidence' column
    if 'evidence' not in df.columns:
        raise ValueError("Column 'evidence' not found in CSV.")
    
    evidence_idx = list(df.columns).index('evidence')
    
    # Keep columns starting from 'evidence' (removing features to the left)
    df_filtered = df.iloc[:, evidence_idx:]
    
    # Save output
    df_filtered.to_csv(output_path, index=False)
    print(f"Successfully created '{output_path}' with {df_filtered.shape[1]} columns and {len(df_filtered)} rows.")

if __name__ == '__main__':
    process_csv('journeyguard_500_ml_gemini_final.csv', 'journeyguard_500_ml_gemini_evidence_only.csv')
