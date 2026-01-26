install:
	pip install -r requirements.txt

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

train-vision:
	python -m src.pipelines.train_vision

train-recommender:
	python -m src.pipelines.train_recommender

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

serve-model:
	mlflow models serve -m "models:/HeritageClassifier_EfficientNetB0/1" --port 5001 --no-conda

ui:
	cd frontend && npm run dev

test:
	export PYTHONPATH=$PYTHONPATH:$$(pwd) && pytest tests/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
