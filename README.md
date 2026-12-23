# Solanki Calorie Tracker

### Snap. Analyse. Track.

An AI-powered food recognition and nutritional estimation
application that automatically predicts portion weight
and calories from a food photograph.

## Features

- Food recognition using YOLO11
- Automatic portion weight estimation
- Calorie and macronutrient estimation
- Image upload and camera capture
- Nutritional data visualization
- Interactive Streamlit dashboard

## Technologies Used

- Python
- PyTorch
- YOLO11
- EfficientNet-B0
- Artificial Neural Network (ANN)
- Streamlit
- Scikit-learn

## Datasets

- IndianFoodNet
- Nutrition5k
- Indian Nutrient Databank (INDB)

## Architecture

Food Image -> YOLO Food Detection
Food Image -> EfficientNet Feature Extraction
CNN Features -> ANN Weight Estimation
Food Class + Weight -> Nutritional Calculation

## Run Locally

pip install -r requirements.txt

streamlit run app.py

## Limitations

- Currently supports 10 food classes.
- Designed for single-dish photographs.
- Weight and nutritional values are estimates.
- Real-world portion estimation requires further validation.

## Future Improvements

- Expanded food recognition
- Depth-assisted portion estimation
- Multiple food detection and portion allocation
- Daily calorie tracking
- Personalized nutritional recommendations