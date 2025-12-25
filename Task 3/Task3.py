import pandas as pd

df = pd.read_csv("Task 3/Task 3 and 4_Loan_Data.csv")

y = df["default"]

x = df.drop(columns=["default", "customer_id"])

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(max_iter=1000))
])

model.fit(x_train, y_train)

y_test_prob = model.predict_proba(x_test)[:, 1]
y_test_pred = model.predict(x_test)

auc = roc_auc_score(y_test, y_test_prob)
accuracy = accuracy_score(y_test, y_test_pred)

print("Test AUC:", round(auc, 3))
print("Test Accuracy:", round(accuracy, 3))


def expected_loss(
    credit_lines_outstanding,
    loan_amt_outstanding,
    total_debt_outstanding,
    income,
    years_employed,
    fico_score,
    recovery_rate=0.10
):

    
    borrower_data = pd.DataFrame([{
        "credit_lines_outstanding": credit_lines_outstanding,
        "loan_amt_outstanding": loan_amt_outstanding,
        "total_debt_outstanding": total_debt_outstanding,
        "income": income,
        "years_employed": years_employed,
        "fico_score": fico_score
    }])

    pd_default = model.predict_proba(borrower_data)[0][1]

    expected_loss = pd_default * loan_amt_outstanding * (1 - recovery_rate)

    return pd_default, expected_loss


new_borrower = {
    "credit_lines_outstanding": 2,
    "loan_amt_outstanding": 10000,
    "total_debt_outstanding": 18000,
    "income": 55000,
    "years_employed": 4,
    "fico_score": 640
}

pd_estimate, el = expected_loss(
    credit_lines_outstanding=new_borrower["credit_lines_outstanding"],
    loan_amt_outstanding=new_borrower["loan_amt_outstanding"],
    total_debt_outstanding=new_borrower["total_debt_outstanding"],
    income=new_borrower["income"],
    years_employed=new_borrower["years_employed"],
    fico_score=new_borrower["fico_score"]
)


print("Probability of Default:", round(pd_estimate, 3))
print("Expected Loss:", round(el, 2))

