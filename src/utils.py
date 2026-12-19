
import pandas as pd


# Display dataset information
def display_dataset_info(data, name="Dataset"):

    print(f"\n{name} Information")
    print("-" * 40)
    print("Shape:", data.shape)
    print("Duplicate rows:", data.duplicated().sum())
    print("\nMissing values:")
    print(data.isnull().sum()[data.isnull().sum() > 0])


# Validate required columns
def validate_columns(data, required_columns):

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return True


# Remove duplicate scheme records
def remove_duplicate_schemes(data):

    if "scheme_code" not in data.columns:
        raise ValueError("scheme_code column not found.")

    return data.drop_duplicates(
        subset="scheme_code",
        keep="last"
    ).reset_index(drop=True)


# Format return and risk metrics as percentages
def format_percentage_columns(data, columns):

    formatted_data = data.copy()

    for column in columns:
        if column in formatted_data.columns:
            formatted_data[column] = (
                formatted_data[column].map(
                    lambda value: f"{value:.2%}"
                    if pd.notna(value) else "N/A"
                )
            )

    return formatted_data


# Get dataset memory usage
def get_memory_usage(data):

    return round(
        data.memory_usage(deep=True).sum() / (1024 ** 2),
        2
    )
