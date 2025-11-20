install:
	python -m pip install -r requirements.txt

train:
	python -m src.train

evaluate:
	python -m src.evaluate
