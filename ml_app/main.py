import argparse
import os
from src.data_processing import load_tourism_data, preprocess_image
from src.image_classification import load_classification_model, predict_image_class
from src.recommendation import get_recommendations

def main():
    parser = argparse.ArgumentParser(description="A command-line application for image classification and tourism recommendation.")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # Subparser for the 'classify' command
    classify_parser = subparsers.add_parser("classify", help="Classify an image of a historical structure.")
    classify_parser.add_argument("image_path", type=str, help="The path to the image to classify.")
    classify_parser.add_argument("--model_path", type=str, default=None, help="Path to the trained model file. (Optional)")

    # Subparser for the 'recommend' command
    recommend_parser = subparsers.add_parser("recommend", help="Get tourism recommendations.")
    recommend_parser.add_argument("place_name", type=str, help="The name of the tourist place.")
    recommend_parser.add_argument("--data_path", type=str, default="data/tourism_data.csv", help="Path to the tourism data CSV file.")

    args = parser.parse_args()

    if args.command == "classify":
        # Ensure the image file exists before proceeding
        if not os.path.exists(args.image_path):
            print(f"Error: The image file '{args.image_path}' was not found.")
            return

        # Load the model (dummy or real)
        model = load_classification_model(args.model_path)

        # Preprocess the image
        image_array = preprocess_image(args.image_path)

        if image_array is not None:
            # Get the prediction
            prediction = predict_image_class(model, image_array)
            print(f"Predicted class for the image is: {prediction}")

    elif args.command == "recommend":
        # Ensure the data file exists
        if not os.path.exists(args.data_path):
            print(f"Error: The data file '{args.data_path}' was not found.")
            print("Please ensure you have created the dummy data or provided the correct path.")
            return

        # Load the tourism data
        tourism_df = load_tourism_data(args.data_path)

        if tourism_df is not None:
            # Get recommendations
            recommendations = get_recommendations(args.place_name, tourism_df)
            print(f"Recommendations for '{args.place_name}':")
            for place in recommendations:
                print(f"- {place}")

if __name__ == "__main__":
    main()
