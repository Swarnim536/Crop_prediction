from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def preprocess_data(df):
    # Encode categorical columns
    categorical_cols = ['Soil_Type', 'Irrigation_Available']
    for col in categorical_cols:
        df[col] = df[col].astype('category').cat.codes

    # Encode target
    df['Crop_Type'] = df['Crop_Type'].astype('category')
    crop_map = dict(enumerate(df['Crop_Type'].cat.categories))
    df['Crop_Type'] = df['Crop_Type'].cat.codes

    # Select ONLY required features
    X = df[
        [
            'Soil_Type',
            'Farm_Size_Acres',
            'Irrigation_Available',
            'Soil_pH',
            'Temperature',
            'Rainfall',
            'Humidity'
        ]
    ]

    y = df['Crop_Type']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, scaler, X.columns, crop_map
