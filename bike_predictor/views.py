from django.shortcuts import render
import pandas as pd
import joblib 

# Load trained model
model = joblib.load("bike_model.pkl")

def home(request):
    return render(request, "home.html")

def predict(request):
    if request.method == "POST":
        brand = request.POST['brand']
        year = int(request.POST['year'])
        engine = int(request.POST['engine'])
        mileage = float(request.POST['mileage'])

        input_data = pd.DataFrame([[brand, year, engine, mileage]],
                                  columns=['brand','year','engine','mileage'])

        prediction = model.predict(input_data)[0]
        prediction = round(prediction, 2)

        return render(request, "result.html", {"price": prediction})
