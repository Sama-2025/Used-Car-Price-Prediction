import subprocess
import sys
from pathlib import Path

# Get the main project directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Get the source directory
SRC_DIR = ROOT_DIR / 'src'


def run_file(filename, step_name):

    print("\n" + "=" * 60)
    print(f"STARTING: {step_name}")
    print("=" * 60)

    file_path = SRC_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {filename}")

    subprocess.run(
        [sys.executable, str(file_path)],
        cwd=ROOT_DIR,
        check=True
    )

    print(f"\n{step_name} completed successfully!")


def main():

    print("\nUSED CAR PRICE PREDICTION PROJECT")
    print("=" * 60)

    try:

        # Step 1: Exploratory Data Analysis
        run_file(
            "1_explore_data.py",
            "Exploratory Data Analysis"
        )

        # Step 2: Data Cleaning
        run_file(
            "2_clean_and_prep.py",
            "Data Cleaning and Preparation"
        )

        # Step 3: Model Training
        run_file(
            "3_train_evaluate.py",
            "Model Training and Evaluation"
        )

        # Step 4: Prediction
        run_file(
            "4_predict_new_car.py",
            "New Car Price Prediction"
        )

        print("\n" + "=" * 60)
        print("PROJECT COMPLETED SUCCESSFULLY!")
        print("=" * 60)

    except FileNotFoundError as error:
        print(f"\nERROR: {error}")

    except subprocess.CalledProcessError as error:
        print(f"\nERROR: A step failed: {error.cmd}")
        print("Project execution stopped.")


if __name__ == "__main__":
    main()
