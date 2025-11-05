import os
import subprocess
import sys
from dotenv import load_dotenv

load_dotenv()

def run_command(command, description):
    print(f"\n {description}...")
    print(f"Running: {command}")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f" Failed: {description}")
        sys.exit(1)
    print(f" Completed: {description}")

def main():
    print(" SentimentX - Model Training Pipeline")
    print("=" * 50)
    
    # Step 1: Prepare data (small dataset for quick testing)
    run_command(
        "python src/data_prep.py --max_samples 500",
        "Preparing data (500 samples)"
    )
    
    # Step 2: Train model
    run_command(
        f"python src/train.py --epochs 1 --batch_size 4",  # Smaller batch for less memory
        "Training model"
    )
    
    # Step 3: Evaluate model
    run_command(
        "python src/evaluate.py",
        "Evaluating model"
    )
    
    print("\n All steps completed!")
    print(" You can now run the API with: python run.py")
    print(" Or test with: pytest tests/")

if __name__ == "__main__":
    main()
