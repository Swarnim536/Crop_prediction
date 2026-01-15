from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_classical_model(X_train, X_test, y_train, y_test):
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    return model, accuracy
