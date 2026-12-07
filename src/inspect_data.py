from pathlib import Path
import pandas as pd

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"


def show_info(df):
    print("Number of rows:", len(df))
    print("Columns:", list(df.columns))

    print("\nLabel values:")
    for column in ["label", "Class", "Polarity"]:
        if column in df.columns:
            print(f"\n{column}:")
            print(df[column].value_counts(dropna=False).to_string())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("Duplicate rows:", df.duplicated().sum())


def inspect_file(file_path):
    print("\n" + "=" * 60)
    print(f"File: {file_path.name}")
    print("=" * 60)

    try:
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(file_path)
            show_info(df)
        elif suffix == ".parquet":
            df = pd.read_parquet(file_path)
            show_info(df)
        elif suffix in [".xlsx", ".xls"]:
            excel_file = pd.ExcelFile(file_path)
            for sheet in excel_file.sheet_names:
                print(f"\nSheet: {sheet}")
                df = pd.read_excel(file_path, sheet_name=sheet)
                show_info(df)
        else:
            print("Unsupported file format")
    except Exception as error:
        print(f"Could not read file: {error}")


def main():
    print("Starting dataset inspection...")

    for language in ["English", "Arabic"]:
        folder = DATA_DIR / language
        if not folder.exists():
            print(f"\nFolder not found: {folder}")
            continue

        for file_path in sorted(folder.iterdir()):
            if file_path.is_file():
                inspect_file(file_path)

    print("\nInspection completed!")


if __name__ == "__main__":
    main()
